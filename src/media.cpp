#include "media.h"
#include "media_budget.h"
#include <algorithm>
#include <cmath>
#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <stdexcept>

namespace fastmuse::http {
namespace {
using Clock = std::chrono::steady_clock;
struct Process {
    pid_t pid = -1;
    int output = -1;
    Clock::time_point deadline;
    ~Process() {
        if (output >= 0)
            close(output);
        if (pid > 0) {
            kill(pid, SIGKILL);
            while (waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {
            }
        }
    }
    bool start(Media &owner, int input, const char **args) {
        int pipefd[2];
        if (lseek(input, 0, SEEK_SET) < 0 || pipe2(pipefd, O_CLOEXEC) < 0)
            return false;
        output = pipefd[0];
        if (dup2(input, owner.inputFd) < 0 || dup2(pipefd[1], owner.outputFd) < 0) {
            close(pipefd[1]);
            return false;
        }
        close(pipefd[1]);
        char *env[] = {nullptr};
        int rc = posix_spawnp(&pid, args[0], &owner.actions, nullptr, const_cast<char **>(args), env);
        // Drop the write endpoint, retaining the descriptor number for reuse.
        if (dup3(owner.fd, owner.outputFd, O_CLOEXEC) < 0)
            return false;
        if (rc)
            pid = -1;
        deadline = Clock::now() + std::chrono::seconds(60);
        return rc == 0;
    }
    size_t read(void *out, size_t cap) {
        size_t done = 0;
        while (done < cap) {
            auto remaining =
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
            pollfd f{output, POLLIN, 0};
            if (remaining <= 0 || poll(&f, 1, remaining) <= 0)
                break;
            auto n = ::read(output, static_cast<char *>(out) + done, cap - done);
            if (n <= 0)
                break;
            done += n;
        }
        return done;
    }
};
bool decode64(int fd, View s) {
    auto comma = s.find(',');
    if (!s.starts_with("data:") || comma == View::npos || !s.substr(0, comma).ends_with(";base64"))
        return false;
    s.remove_prefix(comma + 1);
    if (s.empty() || s.size() > (16u << 20) || ftruncate(fd, 0) || lseek(fd, 0, SEEK_SET) < 0)
        return false;
    unsigned v = 0, bits = 0, n = 0;
    char block[8192];
    constexpr View alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (char c : s) {
        if (c == '=')
            break;
        size_t x = alphabet.find(c);
        if (x == View::npos)
            return false;
        v = (v << 6) | x;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            block[n++] = char(v >> bits);
        }
        if (n == sizeof(block)) {
            if (write(fd, block, n) != n)
                return false;
            n = 0;
        }
    }
    return write(fd, block, n) == n;
}
void grid(int h, int w, int limit, int &rows, int &cols) {
    double a = h / 28., b = w / 28.;
    if (a * b > limit) {
        a = sqrt(double(limit) * h / w);
        b = a * w / h;
    }
    double best = 1e30;
    for (int r : {int(floor(a)), int(ceil(a))})
        for (int c : {int(floor(b)), int(ceil(b))}) {
            if (!r || !c || r * c > limit)
                continue;
            double err = fabs(double(r) / c - double(h) / w);
            if (err < best) {
                rows = r;
                cols = c;
                best = err;
            }
        }
    if (best > 1e20) {
        rows = std::clamp(int(round(a)), 1, limit);
        cols = std::clamp(int(round(b)), 1, limit / rows);
    }
}
constexpr const char *formats = "png_pipe,jpeg_pipe,bmp_pipe,webp_pipe,gif,mov,matroska,webm,avi";

} // namespace
Media::Media(Engine &e, int budget, int perImage) : engine(e), cap(budget),
    imageTokens(std::clamp(perImage, 1, MaxImageTokens)) {
    if (cap) {
        fd = memfd_create("fastmuse-media", MFD_CLOEXEC);
        if (fd < 0)
            throw std::runtime_error("Cannot prepare media input");
        inputFd = fcntl(fd, F_DUPFD_CLOEXEC, 3);
        outputFd = fcntl(fd, F_DUPFD_CLOEXEC, 3);
        if (inputFd < 0 || outputFd < 0 || posix_spawn_file_actions_init(&actions) ||
            posix_spawn_file_actions_adddup2(&actions, inputFd, STDIN_FILENO) ||
            posix_spawn_file_actions_adddup2(&actions, outputFd, STDOUT_FILENO) ||
            posix_spawn_file_actions_addclosefrom_np(&actions, 3))
            throw std::runtime_error("Cannot prepare decoder");
        rgb.reset(new unsigned char[size_t(std::min(cap, 4096)) * 28 * 28 * 6]);
    }
}
Media::~Media() {
    if (fd < 0)
        return;
    close(inputFd);
    close(outputFd);
    close(fd);
    posix_spawn_file_actions_destroy(&actions);
}
bool Media::append(Buffer &p, View source, bool video, bool local) {
    if (!cap || (video && !engine.supportsVideo()) || used >= cap)
        return false;
    const int gridLimit = video ? 144 : imageGridLimit(imageTokens, cap, used);
    if (!gridLimit)
        return false;
    if (!local && !decode64(fd, source))
        return false;
    struct Input {
        int fd;
        bool closeFd;
        ~Input() {
            if (closeFd && fd >= 0)
                close(fd);
        }
    } input{local ? open(source.data(), O_RDONLY | O_CLOEXEC) : fd, local};
    if (input.fd < 0)
        return false;
    const char *probe[] = {access("/usr/bin/ffprobe", X_OK) == 0 ? "/usr/bin/ffprobe" : "ffprobe",
                           "-v",
                           "error",
                           "-protocol_whitelist",
                           "fd",
                           "-format_whitelist",
                           formats,
                           "-select_streams",
                           "v:0",
                           "-show_entries",
                           "stream=width,height,avg_frame_rate,nb_frames",
                           "-of",
                           "csv=p=0",
                           "-i",
                           "fd:",
                           nullptr};
    Process info;
    char result[256]{};
    if (!info.start(*this, input.fd, probe) || !info.read(result, sizeof(result) - 1))
        return false;
    int height = 0, width = 0, num = 0, den = 0, frames = 0;
    int values = sscanf(result, "%d,%d,%d/%d,%d", &width, &height, &num, &den, &frames);
    if (values < 2 || height <= 0 || width <= 0 || width > 32768 || height > 32768)
        return false;
    int rows = 0, cols = 0;
    // Respect both the per-image cap and this request's remaining media budget.
    grid(height, width, gridLimit, rows, cols);
    double fps = num > 0 && den > 0 ? double(num) / den : 24;
    int count = 1;
    if (video) {
        if (frames <= 0 || frames > 10000000)
            return false;
        count = std::min(frames, std::max(2, std::min(96, int(std::min(96., frames * 2 / fps))) / 2 * 2));
    }
    if (used + rows * cols * ((count + 1) / 2) > cap)
        return false;
    char filter[4096], limit[16];
    int length = 0, idx[96]{};
    if (video) {
        length = snprintf(filter, sizeof(filter), "select=");
        for (int i = 0; i < count; i++) {
            idx[i] = count == 1 ? 0 : int(int64_t(frames - 1) * i / (count - 1));
            length += snprintf(filter + length, sizeof(filter) - length, "%seq(n\\,%d)", i ? "+" : "", idx[i]);
        }
        filter[length++] = ',';
    }
    snprintf(filter + length, sizeof(filter) - length, "scale=%d:%d:flags=lanczos", cols * 28, rows * 28);
    snprintf(limit, sizeof(limit), "%d", count);
    const char *args[] = {access("/usr/bin/ffmpeg", X_OK) == 0 ? "/usr/bin/ffmpeg" : "ffmpeg",
                          "-v",
                          "error",
                          "-nostdin",
                          "-protocol_whitelist",
                          "fd",
                          "-format_whitelist",
                          formats,
                          "-threads",
                          "2",
                          "-filter_threads",
                          "2",
                          "-i",
                          "fd:",
                          "-vf",
                          filter,
                          "-fps_mode",
                          "passthrough",
                          "-frames:v",
                          limit,
                          "-pix_fmt",
                          "rgb24",
                          "-f",
                          "rawvideo",
                          "pipe:1",
                          nullptr};
    Process decoder;
    if (!decoder.start(*this, input.fd, args))
        return false;
    size_t bytes = size_t(rows) * cols * 28 * 28 * 3;
    p.add(video ? "<|vid_start|>" : "<|image_start|>");
    mediaid::PairHash pairHashes[mediaid::MaxVideoPairs];
    int pairCount = 0;
    for (int i = 0; i < count; i += 2) {
        if (decoder.read(rgb.get(), bytes) != bytes)
            return false;
        if (i + 1 >= count)
            memcpy(rgb.get() + bytes, rgb.get(), bytes);
        else if (decoder.read(rgb.get() + bytes, bytes) != bytes)
            return false;
        if (pairCount >= mediaid::MaxVideoPairs)
            return false;
        // Pixel/geometry hash feeds both the engine's feature decode and the
        // multimodal prefix identity; order is mixed into the group digest.
        pairHashes[pairCount++] = mediaid::hashMediaPair(rgb.get(), rows * 28, cols * 28, 2);
        engine.image(slot, used, rgb.get(), rows * 28, cols * 28);
        used += rows * cols;
        if (video) {
            if (i)
                p.add("<|vid_frame_separator|>");
            char time[64];
            snprintf(time, sizeof(time), "Time: %.1fs", idx[i] / fps);
            p.add(time);
        }
        for (int j = 0; j < rows * cols; j++)
            p.add(video ? "<|video|>" : "<|patch|>");
    }
    p.add(video ? "<|vid_end|>" : "<|image_end|>");
    auto digest = mediaid::makeGroupDigest(video, rows, cols, count, pairHashes,
                                           video ? idx : nullptr);
    trail.add(digest, used);
    return !p.bad;
}
} // namespace fastmuse::http
