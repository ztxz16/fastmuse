#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <string_view>

namespace fastmuse::http::request_log {
using Clock = std::chrono::steady_clock;

inline void timestamp(char *out, size_t size) {
    std::time_t now = std::time(nullptr);
    std::tm local{};
#ifdef _WIN32
    localtime_s(&local, &now);
#else
    localtime_r(&now, &local);
#endif
    std::strftime(out, size, "%Y-%m-%d %H:%M:%S", &local);
}

inline void id(char *out, size_t size, uint64_t responseId) {
    std::snprintf(out, size, "chatcmpl-%llu", static_cast<unsigned long long>(responseId));
}

inline double seconds(Clock::duration duration) {
    return std::chrono::duration<double>(duration).count();
}

inline double decodeRate(int generated, double decodeSeconds) {
    return generated > 1 && decodeSeconds > 0 ? (generated - 1) / decodeSeconds : 0;
}

inline void admitted(char *out, size_t size, std::string_view id, int prompt, int cached, int limit) {
    char time[32];
    timestamp(time, sizeof(time));
    std::snprintf(out, size, "[fastmuse] request %.*s: %d prompt tokens, %d cached, max output %d [%s]",
                  int(id.size()), id.data(), prompt, cached, limit, time);
}

inline void queued(char *out, size_t size, std::string_view id, int prompt, int cached, double elapsed) {
    std::snprintf(out, size, "[fastmuse] queued: prompt %d tokens, %d cached, %.1f s so far [request %.*s]",
                  prompt, cached, elapsed, int(id.size()), id.data());
}

inline void prefill(char *out, size_t size, std::string_view id, int offset, int prompt, int cached,
                    double elapsed) {
    std::snprintf(out, size,
                  "[fastmuse] reading the prompt: %d of %d tokens, %d cached, %.1f s so far "
                  "[request %.*s]",
                  offset, prompt, cached, elapsed, int(id.size()), id.data());
}

inline void progress(char *out, size_t size, std::string_view id, std::string_view phase, int generated,
                     int limit, double decodeSeconds, double elapsed) {
    double rate = decodeRate(generated, decodeSeconds);
    std::snprintf(out, size,
                  "[fastmuse] %.*s: %d of max %d tokens, %.1f tok/s, %.1f s [request %.*s]",
                  int(phase.size()), phase.data(), generated, limit, rate, elapsed,
                  int(id.size()), id.data());
}

inline void done(char *out, size_t size, std::string_view id, std::string_view finish, bool cancel,
                 int prompt, int cached, int generated, double elapsed, double prepareSeconds,
                 double queueSeconds, double prefillSeconds, double ttftSeconds, double decodeSeconds) {
    char time[32], timing[256]{};
    timestamp(time, sizeof(time));
    size_t used = 0;
    auto metric = [&](const char *name, double value) {
        if (value < 0 || used >= sizeof(timing))
            return;
        int n = std::snprintf(timing + used, sizeof(timing) - used, "%s %.2f s, ", name, value);
        if (n < 0) {
            timing[0] = 0;
            used = 0;
        } else if (size_t(n) >= sizeof(timing) - used) {
            used = sizeof(timing) - 1;
        } else {
            used += size_t(n);
        }
    };
    metric("prepare", prepareSeconds);
    metric("queue", queueSeconds);
    metric("prefill", prefillSeconds);
    metric("ttft", ttftSeconds);
    double rate = decodeRate(generated, decodeSeconds);
    std::snprintf(out, size,
                  "[fastmuse] done: %d tokens in %.1f s (%.1f tok/s) (%.*s, cancel=%s), prompt %d tokens, "
                  "cached %d, %sdecode %.2f s [request %.*s, %s]",
                  generated, elapsed, rate, int(finish.size()), finish.data(),
                  cancel ? "True" : "False", prompt, cached, timing, decodeSeconds,
                  int(id.size()), id.data(), time);
}

inline void error(char *out, size_t size, std::string_view id, int httpStatus, std::string_view code,
                  std::string_view param) {
    char time[32];
    timestamp(time, sizeof(time));
    if (param.empty())
        std::snprintf(out, size, "[fastmuse] error: HTTP %d %.*s [request %.*s, %s]", httpStatus,
                      int(code.size()), code.data(), int(id.size()), id.data(), time);
    else
        std::snprintf(out, size,
                      "[fastmuse] error: HTTP %d %.*s param=%.*s [request %.*s, %s]", httpStatus,
                      int(code.size()), code.data(), int(param.size()), param.data(),
                      int(id.size()), id.data(), time);
}

inline void warm() {
    char line[1024], id[64];
    request_log::id(id, sizeof(id), 0);
    admitted(line, sizeof(line), id, 0, 0, 1);
    queued(line, sizeof(line), id, 1, 0, 0.);
    prefill(line, sizeof(line), id, 0, 1, 0, 0.);
    progress(line, sizeof(line), id, "answering", 0, 1, 0., 0.);
    done(line, sizeof(line), id, "stop", false, 1, 0, 1, 0., 0., 0., 0., 0., 0.);
    error(line, sizeof(line), id, 400, "bad_request", "messages");
}

inline void emit(const char *line) {
    std::fputs(line, stderr);
    std::fputc('\n', stderr);
    std::fflush(stderr);
}
} // namespace fastmuse::http::request_log
