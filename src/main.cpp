#include "fastmuse.h"
#include <fastllm_runtime/paths.h>
#include "launch_policy.h"
#include "cache_config.h"
#include "cpu_vision_config.h"
#include "chat.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <vector>
#include <stdexcept>
#include <algorithm>
using namespace fastmuse;
namespace fastmuse {
int serve(Config, Tokenizer &, int, std::string_view);
}
namespace {
int number(std::string_view text, int lo, int hi) {
    int n = 0;
    auto r = std::from_chars(text.data(), text.data() + text.size(), n);
    if (r.ec != std::errc{} || r.ptr != text.data() + text.size() || n < lo || n > hi)
        throw std::runtime_error("Invalid numeric option");
    return n;
}
int64_t availableHostMiB() {
    int64_t available = fhlaunch::cli::availableHost();
#ifdef __linux__
    // MemAvailable may refer to the host. Honor lower cgroup v2 limits,
    // including a parent slice when running under systemd.
    const std::filesystem::path root("/sys/fs/cgroup");
    auto dir = root;
    std::string line;
    std::ifstream groups("/proc/self/cgroup");
    while (std::getline(groups, line))
        if (line.starts_with("0::/")) {
            dir /= std::filesystem::path(line.substr(3)).lexically_normal().relative_path();
            break;
        }
    for (;;) {
        uint64_t limit, used;
        if (std::ifstream(dir / "memory.max") >> limit && std::ifstream(dir / "memory.current") >> used) {
            const auto freeMiB = (limit - std::min(limit, used)) / cachecfg::BytesPerMiB;
            available = std::min(available, int64_t(freeMiB) - 2048);
        }
        if (dir == root)
            break;
        dir = dir.parent_path();
    }
#endif
    return std::max<int64_t>(0, available);
}

void configureCache(Config &c, bool server, std::optional<bool> prefix, std::optional<uint64_t> ram, bool hub) {
    c.prefix = prefix.value_or(server && !c.cpu);
    c.cacheRamMiB = ram.value_or(0);
    if (c.cacheRamMiB && !c.prefix)
        throw std::runtime_error("--cache-ram requires --prefix");
    if (c.cacheRamMiB && (!server || c.cpu))
        throw std::runtime_error("--cache-ram requires a CUDA server");
    if (c.cacheRamMiB && FASTMUSE_SM == 70)
        throw std::runtime_error("--cache-ram does not support the tiled SM70 KV layout");
    // A Hub-provided size is a ceiling. Recheck live memory at startup.
    const bool automatic = server && !c.cpu && FASTMUSE_SM >= 75 && (!ram || hub);
    if (!c.prefix || (!automatic && !c.cacheRamMiB && !c.media))
        return;
    int64_t available;
    try {
        available = availableHostMiB();
    } catch (const std::runtime_error &) {
        if (!automatic || c.media)
            throw;
        c.cacheRamMiB = 0;
        return;
    }
    const uint64_t features = (uint64_t(c.media) * c.batch + 2ull * std::min(c.media, c.imageTokens)) * H * 2;
    const int64_t mediaMiB = (features + cachecfg::BytesPerMiB - 1) / cachecfg::BytesPerMiB +
                             (c.cpuVision ? cachecfg::cpuVisionMiB(c.media, cpuVisionThreadCount(c),
                                                                   cachecfg::CpuVisionBf16Storage, !c.prefix)
                                          : 0);
    if (automatic) {
        const auto spare = available - mediaMiB - cachecfg::serverMiB(c.batch, c.context, c.threads, true, c.media);
        // Mapped GGUF weights take priority over optional snapshots.
        const auto budget = c.hostEmbedding || c.hostDraft ? 0 : cachecfg::autoCacheMiB(Layout(c), c.fp8Kv, spare);
        c.cacheRamMiB = std::min(ram.value_or(budget), budget);
    }
    if (c.cacheRamMiB + mediaMiB > uint64_t(available))
        throw std::runtime_error("Insufficient host memory for --cache-ram and --media");
}

void usage() {
    puts("fastmuse MODEL [--prompt TEXT | --prompt-file FILE] [--chat [--greedy]] [--tokens N]\n"
         "    [--batch N] [--chunk N]\n"
         "    [--draft MODEL] [--lookahead 1..15|auto|auto:N] [--context N] [--kv-cache-dtype auto|fp8] [--threads N]\n"
         "    [--device N] [--tp SECOND_DEVICE | --cpu]\n"
         "    [--path-stats] [--no-graph] [--full-kv] [--no-eos] [--ids] [--host-embedding] [--host-draft]\n"
         "    [--prefix | --no-prefix] [--cache-ram auto|MiB]  CUDA server defaults: prefix on, host snapshots auto (0 disables)\n"
         "    [--gguf-a8 | --no-gguf-a8]  INT8 activations for eligible GGUF projections (default on)\n"
#ifndef _WIN32
         "    [--mmproj FILE] [--image FILE | --video FILE] [--media N] [--image-tokens N] "
         "    [--cpu-vision] [--cpu-vision-threads N] [--cpu-vision-numa NODE] [--cpu-vision-cpus LIST]\n"
#endif
         "    [--serve PORT] [--model-name ID[,ID...]]\n"
         "fastmuse --hub-help    Show FastLLM Hub CLI options and planning commands");
}
} // namespace
int main(int argc, char **argv) try {
    using Clock = std::chrono::steady_clock;
    if (argc < 2 || std::string_view(argv[1]) == "--help") {
        usage();
        return argc < 2 ? 2 : 0;
    }
    fhlaunch::Args launch;
    if (launch.prepare<fhlaunch::Muse>(argc, argv))
        return 0;
    Config c;
    std::optional<bool> prefix;
    std::optional<uint64_t> cacheRam;
    c.model = argv[1];
    std::string prompt = "Write a Python function for the nth Fibonacci number.\n\ndef fib(n):\n";
    const char *promptFile = nullptr;
    bool hasPrompt = false;
    const char *mediaFile = nullptr;
    bool video = false;
    bool pathStats = false, chat = false, greedy = false, printIds = false, stop = true;
    int steps = 128, port = 0;
    std::string_view modelName = "fastmuse";
    for (int i = 2; i < argc; i++) {
        std::string_view flag = argv[i];
        auto next = [&]() {
            if (++i >= argc)
                throw std::runtime_error("Missing option value");
            return argv[i];
        };
        if (flag == "--image" || flag == "--video") {
            mediaFile = next();
            video = flag == "--video";
            chat = true;
            if (!c.media)
                c.media = video ? 6912 : 4096;
        } else if (flag == "--media")
            c.media = number(next(), 1, MaxMedia);
        else if (flag == "--image-tokens")
            c.imageTokens = number(next(), 1, MaxImageTokens);
        else if (flag == "--serve")
            port = number(next(), 1, 65535);
        else if (flag == "--model-name")
            modelName = next();
        else if (flag == "--prompt-file")
            promptFile = next();
        else if (flag == "--prompt") {
            prompt = next();
            hasPrompt = true;
        } else if (flag == "--prefix" || flag == "--no-prefix")
            prefix = flag == "--prefix";
        else if (flag == "--cache-ram") {
            std::string_view value = next();
            cacheRam = cachecfg::parseCacheRamMiB(value);
            if (!cacheRam && value != "auto")
                throw std::runtime_error("Invalid --cache-ram (expected auto or a non-negative integer MiB)");
        } else if (flag == "--cpu")
            c.cpu = true;
        else if (flag == "--tp")
            c.peer = number(next(), 0, 63);
        else if (flag == "--mmproj")
            c.mmproj = next();
        else if (flag == "--cpu-vision")
            c.cpuVision = true;
        else if (flag == "--cpu-vision-threads")
            c.cpuVisionThreads = number(next(), 1, 128);
        else if (flag == "--cpu-vision-numa")
            c.cpuVisionNuma = number(next(), 0, 7);
        else if (flag == "--cpu-vision-cpus")
            c.cpuVisionCpus = next();
        else if (flag == "--draft")
            c.draft = next();
        else if (flag == "--lookahead") {
            std::string_view value = next();
            constexpr std::string_view prefix = "auto:";
            c.adaptiveDraft = value == "auto" || value.starts_with(prefix);
            if (value == "auto")
                c.lookahead = MaxLookahead;
            else
                c.lookahead = number(c.adaptiveDraft ? value.substr(prefix.size()) : value, 1, MaxLookahead);
        } else if (flag == "--device")
            c.device = number(next(), 0, 63);
        else if (flag == "--batch")
            c.batch = number(next(), 1, MaxBatch);
        else if (flag == "--context")
            c.context = number(next(), 2, MaxContext);
        else if (flag == "--kv-cache-dtype") {
            std::string_view dtype = next();
            if (dtype != "auto" && dtype != "fp8")
                throw std::runtime_error("Expected --kv-cache-dtype auto or fp8");
            c.fp8Kv = dtype == "fp8";
        } else if (flag == "--chunk")
            c.chunk = number(next(), 1, 8192);
        else if (flag == "--threads")
            c.threads = number(next(), 1, 64);
        else if (flag == "--tokens")
            steps = number(next(), 1, MaxContext);
        else if (flag == "--chat")
            chat = true;
        else if (flag == "--greedy")
            greedy = true;
        else if (flag == "--no-eos")
            stop = false;
        else if (flag == "--host-embedding")
            c.hostEmbedding = true;
        else if (flag == "--host-draft")
            c.hostDraft = true;
        else if (flag == "--gguf-a8" || flag == "--no-gguf-a8")
            c.ggufA8 = flag == "--gguf-a8";
        else if (flag == "--no-graph")
            c.graphs = false;
        else if (flag == "--full-kv")
            c.window = false;
        else if (flag == "--path-stats")
            pathStats = true;
        else if (flag == "--ids")
            printIds = true;
        else
            throw std::runtime_error("Unknown option: " + std::string(flag));
    }
#ifdef _WIN32
    if (mediaFile || c.mmproj || c.media)
        throw std::runtime_error("This Windows build supports text inference only");
#endif
    if (greedy && (!chat || port))
        throw std::runtime_error("--greedy requires CLI chat");
    configureCache(c, port != 0, prefix, cacheRam, !launch.storage.empty());
    if (promptFile) {
        if (hasPrompt || port)
            throw std::runtime_error("--prompt-file cannot be combined with --prompt or --serve");
        std::ifstream file(promptFile, std::ios::binary | std::ios::ate);
        if (!file)
            throw std::runtime_error("Cannot open prompt file");
        const std::streamsize size = file.tellg();
        if (size < 0 || size > 64 * 1024 * 1024)
            throw std::runtime_error("Invalid prompt file size (maximum 64 MiB)");
        prompt.resize(size);
        if (!file.seekg(0).read(prompt.data(), size))
            throw std::runtime_error("Cannot read prompt file");
    }
    auto start = Clock::now();
    Tokenizer codec(c.model);
    if (pathStats && port) throw std::runtime_error("--path-stats requires CLI inference");
    if (pathStats) flrt_paths_configure(flrt::paths::Verification | flrt::paths::Projection);
    if (port)
        return serve(c, codec, port, modelName);
    auto codecDone = Clock::now();
    Engine engine(c);
    engine.warm();
    const auto defaults = codec.chatDefaults();
    int features = 0;
    http::Buffer markup;
    if (chat) {
        markup.allocate(2 * prompt.size() + 2 * http::MiB);
        markup.add("<|start|>system<|message|>");
        if (defaults.glimmer15) {
            http::system15(markup);
            markup.add("\n\nReasoning strength: 512.");
            http::recipients15(markup, {});
        } else {
            markup.add("You are a helpful AI assistant.\nKnowledge cutoff: "
                       "2026-01-04.\n\nReasoning strength: none.\n\n# Valid recipients: \"self\", "
                       "\"user\".<|eot|>");
        }
        markup.add("<|start|>user<|message|>");
    }
    if (mediaFile) {
        http::Media media(engine, c.media, c.imageTokens);
        if (!media.append(markup, mediaFile, video, true))
            throw std::runtime_error("Cannot decode media or budget exceeded");
        features = media.used;
    }
    if (chat) {
        http::chatText(markup, prompt);
        markup.add("<|eot|><|start|>assistant to=user<|message|>");
        if (markup.bad)
            throw std::runtime_error("Chat prompt exceeds buffer");
        prompt.assign(markup.view());
    }
    std::vector<int> ids(c.context), out(c.batch * steps);
    ids[0] = 200000;
    int length = codec.encode(prompt, ids.data() + 1, c.context - 1, chat) + 1;
    if (length < 1 || length + steps > c.context)
        throw std::runtime_error("Prompt or completion exceeds context");
    fprintf(stderr, "tokenizer_ms=%.2f input=%d\n",
            std::chrono::duration<double, std::milli>(codecDone - start).count(), length);
    std::vector<int> featureIndex(length, -1);
    if (features) {
        int j = 0;
        if (c.batch > 1)
            throw std::runtime_error("Use --serve for multiple image requests");
        for (int i = 0; i < length; i++)
            if (ids[i] == 200092 || ids[i] == 200091)
                featureIndex[i] = j++;
        if (j != features)
            throw std::runtime_error("Mismatched image placeholders");
    }
    std::vector<Row> packed(c.chunk);
    std::vector<Step> generated(c.batch);
    Row anchors[MaxBatch];
    Sampling samplers[MaxBatch], *params[MaxBatch];
    bool sample = chat && !greedy && defaults.sampling.temperature > 0;
    if (sample) {
        auto seed = uint64_t(Clock::now().time_since_epoch().count());
        for (int i = 0; i < c.batch; ++i) {
            samplers[i] = defaults.sampling;
            samplers[i].state = seed + i + 1;
        }
    }
    int counts[MaxBatch]{};
    fprintf(stderr, "ready_ms=%.2f engine_bytes=%zu\n",
            std::chrono::duration<double, std::milli>(Clock::now() - start).count(), engine.bytes());
    int live = 0, total = 0, rounds = 0, accepted = 0, proposed = 0;
    auto emit = [&](int b, int id) {
        out[b * steps + counts[b]++] = id;
        ++total;
        return counts[b] < steps && (!stop || (id != 200001 && id != 200008));
    };
    if (pathStats) flrt_paths_begin();
    seal();
    auto begin = Clock::now();
    for (int b = 0; b < c.batch;) {
        int n = std::min(c.batch - b, std::max(1, c.chunk / length));
        for (int pos = 0; pos < length; pos += c.chunk) {
            int size = std::min(c.chunk, length - pos);
            for (int i = 0; i < n; i++)
                for (int j = 0; j < size; j++)
                    packed[i * size + j] = {ids[pos + j], b + i, pos + j, featureIndex[pos + j]};
            bool last = pos + size == length;
            if (sample && last)
                for (int i = 0; i < n; ++i)
                    params[i] = &samplers[b + i];
            auto result = engine.forward(packed.data(), n * size, last ? n : 0, nullptr,
                                         sample && last ? params : nullptr);
            if (last)
                for (int i = 0; i < n; i++) {
                    int id = result[i].token;
                    if (emit(b + i, id))
                        anchors[live++] = {id, b + i, length};
                }
        }
        b += n;
    }
    int candidates[MaxLookahead + 1]{}, replays = 0;
    auto first = Clock::now();
    while (live) {
        if (sample)
            for (int i = 0; i < live; ++i)
                params[i] = &samplers[anchors[i].slot];
        int width = engine.step(anchors, live, generated.data(), sample ? params : nullptr);
        if (pathStats && c.adaptiveDraft) {
            candidates[width - 1]++;
            replays += engine.lastGraphReplay();
        }
        int next = 0;
        rounds++;
        for (int i = 0; i < live; i++) {
            Row a = anchors[i];
            auto &g = generated[i];
            if (width > 1) {
                proposed += width - 1;
                accepted += g.count - 1;
            }
            bool active = true;
            for (int j = 0; active && j < g.count; j++) {
                a.id = g.ids[j];
                a.pos++;
                active = emit(a.slot, a.id);
            }
            if (active)
                anchors[next++] = a;
        }
        live = next;
    }
    auto end = Clock::now();
    unseal();
    if (pathStats) flrt_paths_end();
    for (int i = 0; i < counts[0]; i++) {
        int id = out[i];
        if (printIds)
            printf("%d ", id);
        else if (id != 200008 && id != 200001) {
            auto piece = codec.piece(id);
            fwrite(piece.data(), 1, piece.size(), stdout);
        }
    }
    puts("");
    if (pathStats && c.adaptiveDraft) {
        fprintf(stderr, "adaptive_draft replays=%d/%d candidates", replays, rounds);
        for (int i = 0; i <= MaxLookahead; ++i)
            if (candidates[i])
                fprintf(stderr, " %d=%d", i, candidates[i]);
        fputc('\n', stderr);
    }
    fprintf(stderr, "batch=%d tokens=%d rounds=%d accepted=%d/%d ttft_ms=%.2f decode_tps=%.2f e2e_tps=%.2f\n",
            c.batch, total, rounds, accepted, proposed,
            std::chrono::duration<double, std::milli>(first - begin).count(),
            (total - c.batch) / std::max(1e-9, std::chrono::duration<double>(end - first).count()),
            total / std::chrono::duration<double>(end - begin).count());
    return 0;
} catch (const std::exception &ex) {
    fprintf(stderr, "fastmuse: %s\n", ex.what());
    return 1;
}
