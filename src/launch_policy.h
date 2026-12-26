#pragma once
#include "metadata.h"
#define FASTLLM_HUB_RAPIDJSON
#define FASTLLM_HUB_JSON_PARSE fastmuse::meta::parse
#include <fastllm_runtime/hub/launch_v1.h>
#undef FASTLLM_HUB_JSON_PARSE
#undef FASTLLM_HUB_RAPIDJSON
#include "layout.h"
#include <cstdlib>
namespace fhlaunch {
struct Muse : LaunchDefaults {
    static constexpr const char *name = "fastmuse", *method = "dflash2", *port = "--serve";
    static constexpr bool modelId = true;
    static constexpr int sm = FASTMUSE_SM, depth = 7;
    static inline const std::string description =
        R"({"schema":1,"engine":"fastmuse","family":"muse_glimmer","sm":)" + std::to_string(sm) +
        R"(,"kv":["bf16","fp8"],"memory":["strict"],"speculative":["dflash2"],"precision":["fp8"],"parallel":[],"limits":{"concurrency":64,"chunk":8192,"threads":64,"draft_tokens":7,"resident":false,"threshold":false,"experts":false},"protocols":["chat/completions"]})";
    static constexpr const char *help =
        " MODEL --hub [--dry-run] [--port 8000] [--candidate 0|1|2]\n"
        "  --profile auto|chat|agent|api|long --context 8K --concurrency 2 --devices 0\n"
        "  --gpu-memory 48G --host-memory 8G --memory auto|strict --kv auto|bf16|fp8\n"
        "  --precision auto|fp8 --prefix-cache auto|on|off --chunk N --threads N\n"
        "  --speculative auto|off|dflash2 --draft-tokens auto|1..7\n"
        "Omit options for automatic planning. DFlash2 uses FASTLLM_HUB_FASTMUSE_DFLASH_DIR.\n";
    static Weights inspect(const Path &dir) {
        Weights w;
        w.maxContext = fastmuse::meta::validateConfig(dir, false);
        w.scan(dir, "model.safetensors.index.json", false, [](const Json &v, Size available) -> Size {
            return fastmuse::meta::tensorSpan(v, available).size;
        });
        const char *draft = std::getenv("FASTLLM_HUB_FASTMUSE_DFLASH_DIR");
        if (draft && *draft) {
            require(Path(draft).is_absolute() &&
                        std::filesystem::is_regular_file(Path(draft) / "model.safetensors"),
                    "Expected an absolute Muse draft directory with model.safetensors");
            // Launch v1 advertises one context limit. A shorter optional draft
            // must not block target-only plans. Native --draft checks the request.
            if (fastmuse::meta::validateConfig(draft, true) < w.maxContext)
                return w;
            w.draft = mib(std::filesystem::file_size(Path(draft) / "model.safetensors"));
            w.draftDir = draft;
            w.draftLimit = 7;
        }
        return w;
    }
    static void check(const Request &r, const Weights &w) {
        require(r.cards == 1 && r.parallel == "auto", "only one local CUDA device supported by Launch v1");
        require(r.batch <= fastmuse::MaxBatch && r.chunk <= 8192 && r.threads <= 64 && r.width <= 7,
                "excessive engine limits");
        require((r.kv == "auto" || r.kv == "bf16" || r.kv == "fp8") &&
                    (r.precision == "auto" || r.precision == "fp8"),
                "expected FP8 block weights and BF16 or FP8 KV");
        require(r.spec == "off" || r.spec == "auto" || (r.spec == "dflash2" && w.draftLimit > 0),
                "draft not available");
        require(!r.resident && r.memory != "pooled" && r.engram == "auto" && r.threshold == "auto",
                "unsupported memory, prefix or speculative setting");
    }
    static void fit(Plan &p, const Request &r, const Weights &w) {
        if (p.prefix)
            p.args.push_back("--prefix");
        const bool fp8 = r.kv == "fp8";
        p.dtype = fp8 ? "fp8" : "bf16";
        if (fp8)
            p.arg("--kv-cache-dtype", p.dtype);
        p.precision = "fp8";
        p.fixed = w.fixed + 80;
        using namespace fastmuse;
        const Layout layout(p.batch, p.context, p.chunk, p.width);
        int m = layout.rows;
        p.kv = mib(Size(p.batch) * 2 * KV * ((fp8 ? 1 : 2) * GlobalLayers * p.context +
                                             2 * (L - GlobalLayers) * layout.localKv));
        p.workspace = mib(Size(m) * 260000) + 512;
        p.graphs = 512;
        p.host = 1024 + Size(r.threads ? r.threads : 16) * 16;
        // Request buffers above the 1 MiB baseline, formatted prompt and token IDs.
        p.host += mib((httpClients(p.batch) + 1) * (httpInputBytes(p.context) - (1u << 20)) +
                      Size(p.batch + 1) * p.context * sizeof(int));
        p.extra = 512;
        p.arg("--chunk", p.chunk);
        if (r.threads)
            p.arg("--threads", r.threads);
        if (p.width) {
            p.draft = w.draft +
                      mib(Size(DraftLayers) * (Size(p.batch) * layout.draftKv * 4 * DraftKV + Size(m) * 2 * H));
            p.arg("--draft", w.draftDir);
            p.arg("--lookahead", (r.width ? "" : "auto:") + std::to_string(p.width));
        }
    }
};
} // namespace fhlaunch
