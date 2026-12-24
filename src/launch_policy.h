#pragma once
#include "launch_v1.h"
#include "layout.h"
#include <cstdlib>
namespace fhlaunch {
struct Muse {
    static constexpr const char *name = "fastmuse", *method = "dflash2", *port = "--serve";
    static constexpr bool modelId = true;
    static constexpr int sm = FASTMUSE_SM, depth = 7;
    static inline const std::string description =
        R"({"schema":1,"engine":"fastmuse","family":"muse_glimmer","sm":)" + std::to_string(sm) +
        R"(,"kv":["bf16"],"memory":["strict"],"speculative":["dflash2"],"precision":["fp8"],"parallel":[],"limits":{"concurrency":64,"chunk":8192,"threads":64,"draft_tokens":7,"resident":false,"threshold":false,"experts":false},"protocols":["chat/completions"]})";
    static Weights inspect(const Path &dir) {
        Weights w;
        w.maxContext = fastmuse::meta::validateConfig(dir, false);
        w.scan(dir, "model.safetensors.index.json");
        const char *draft = std::getenv("FASTLLM_HUB_FASTMUSE_DFLASH_DIR");
        if (draft && *draft) {
            require(Path(draft).is_absolute() &&
                        std::filesystem::is_regular_file(Path(draft) / "model.safetensors"),
                    "Expected an absolute Muse draft directory with model.safetensors");
            require(fastmuse::meta::validateConfig(draft, true) >= w.maxContext, "Insufficient draft context");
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
        require((r.kv == "auto" || r.kv == "bf16") && (r.precision == "auto" || r.precision == "fp8"),
                "expected FP8 block weights and BF16 KV");
        require(r.spec == "off" || r.spec == "auto" || (r.spec == "dflash2" && w.draftLimit > 0),
                "draft not available");
        require(!r.resident && r.memory != "pooled" && r.engram == "auto" && r.threshold == "auto",
                "unsupported memory, prefix or speculative setting");
    }
    static void fit(Plan &p, const Request &r, const Weights &w) {
        if (p.prefix)
            p.args.push_back("--prefix");
        p.dtype = "bf16";
        p.precision = "fp8";
        p.fixed = w.fixed + 80;
        using namespace fastmuse;
        const Layout layout(p.batch, p.context, p.chunk, p.width);
        int m = layout.rows;
        p.kv = mib(Size(p.batch) * 4 * KV * (GlobalLayers * p.context + (L - GlobalLayers) * layout.localKv));
        p.workspace = mib(Size(m) * 260000) + 512;
        p.graphs = 512;
        p.host = 1024 + Size(r.threads ? r.threads : 16) * 16;
        p.extra = 512;
        p.arg("--chunk", p.chunk);
        if (r.threads)
            p.arg("--threads", r.threads);
        if (p.width) {
            p.draft = w.draft +
                      mib(Size(DraftLayers) * (Size(p.batch) * layout.draftKv * 4 * DraftKV + Size(m) * 2 * H));
            p.arg("--draft", w.draftDir);
            p.arg("--lookahead", p.width);
        }
    }
};
} // namespace fhlaunch
