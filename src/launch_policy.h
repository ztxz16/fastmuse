#pragma once
#include "metadata.h"
#define FASTLLM_HUB_RAPIDJSON
#define FASTLLM_HUB_JSON_PARSE fastmuse::meta::parse
#include <fastllm_runtime/hub/launch_v1.h>
#undef FASTLLM_HUB_JSON_PARSE
#undef FASTLLM_HUB_RAPIDJSON
#include "layout.h"
#include "gguf.h"
#include <cstdlib>
namespace fhlaunch {
struct Muse : LaunchDefaults {
    static constexpr const char *name = "fastmuse", *method = "dflash2", *port = "--serve";
    static constexpr bool modelId = true;
    static constexpr bool ggufActivations = true;
    static constexpr int sm = FASTMUSE_SM, depth = 7;
    static inline const std::string description =
        R"({"schema":1,"engine":"fastmuse","family":"muse_glimmer","sm":)" + std::to_string(sm) +
        R"(,"formats":["fp8","int4","nvfp4","gguf","w8a8"],"kv":["bf16","fp8"],"memory":["strict"],"speculative":["dflash2"],"precision":["fp8","bf16","a8"],"parallel":["tp"],"limits":{"concurrency":64,"chunk":8192,"threads":64,"draft_tokens":7,"resident":false,"threshold":false,"experts":false},"protocols":["chat/completions"]})";
    static constexpr const char *help =
        " MODEL --hub [--dry-run] [--port 8000] [--candidate 0|1|2]\n"
        "  --profile auto|chat|agent|api|long --context 8K --concurrency 2 --devices 0\n"
        "  --gpu-memory 48G --host-memory 8G --memory auto|strict --kv auto|bf16|fp8\n"
        "  --precision auto|fp8|bf16|a8 (bf16/a8: GGUF activations) --prefix-cache auto|on|off --chunk N --threads N\n"
        "  --speculative auto|off|dflash2 --draft-tokens auto|1..7\n"
        "Omit options for automatic planning. DFlash2 uses FASTLLM_HUB_FASTMUSE_DFLASH_DIR.\n";
    static Weights inspect(const Path &dir) {
        using fastmuse::meta::Format;
        namespace gg = fastmuse::gguf;
        Weights w;
        const bool gguf = gg::modelFile(dir);
        Format format = Format::FP8;
        auto inspectFile = [&](const Path &file, bool assistant, Size &size) {
            const auto path = gg::resolve(file, assistant ? "dflash" : "");
            gg::Reader reader(path);
            Size bytes = 0;
            for (const auto &[name, tensor] : reader.tensors) bytes += tensor.bytes;
            require(bytes > 0, "empty GGUF weights");
            size = mib(bytes);
            // Match the tested single-file GSQ-RCO layout, including the assistant
            // when present. Other quantizers also publish files named IQ3_S.
            if (sm == 120 && reader.files.size() == 1) {
                const auto &names = reader.strings;
                const auto type = reader.numbers.find("general.file_type");
                auto matches = [&](const char *name, int format, uintmax_t length) {
                    return names.count("general.name") && names.at("general.name") == name &&
                           type != reader.numbers.end() && type->second == format &&
                           std::filesystem::file_size(path) == length;
                };
                if (!assistant && matches("Muse Glimmer 1.5 30B GSQ-RCO", 26, 13442362880ULL))
                    w.preferredPrecision = "a8";
                if (assistant && !matches("Muse Glimmer 1.5 30B Assistant", 15, 1883988992ULL))
                    w.preferredPrecision.clear();
            } else if (assistant)
                w.preferredPrecision.clear();
            return gg::validateGGUF(reader, assistant, false);
        };
        if (gguf) {
            w.maxContext = inspectFile(dir, false, w.fixed);
            w.quantMethod = "gguf";
        } else {
            w.maxContext = fastmuse::meta::validateConfig(dir, false, &format);
            w.quantMethod = format == Format::FractionalQ4 ? "int4" : format == Format::NVFP4 ? "nvfp4"
                           : format == Format::W8A8 ? "w8a8" : "fp8";
            if (format == Format::NVFP4) {
                // ModelOpt's mixed precision manifest includes shard headers in
                // total_size. Check the index and spans, then budget the files.
                const auto manifest = metadata(dir / "model.safetensors.index.json");
                auto index = fastmuse::meta::shardIndex(manifest);
                Size total = 0;
                while (!index.empty()) {
                    auto file = index.begin()->second;
                    auto path = dir / file;
                    Size size = std::filesystem::file_size(path);
                    std::ifstream in(path, std::ios::binary);
                    uint64_t n = 0;
                    require(size > 8 && size <= (1LL << 42) && bool(in.read(reinterpret_cast<char *>(&n),8))
                            && n <= uint64_t(size - 8), "invalid NVFP4 shard");
                    const auto header = parse(read(in,n));
                    const auto before = index.size();
                    each(header, [&](const string &key, const Json &tensor) {
                        if (key == "__metadata__") return;
                        auto it = index.find(key);
                        require(it != index.end() && it->second == file, "NVFP4 index mismatch");
                        fastmuse::meta::tensorSpan(tensor, size - 8 - n);
                        index.erase(it);
                    });
                    require(index.size() < before, "incomplete NVFP4 shard");
                    total += size;
                }
                require(total == number(get(get(manifest,"metadata"),"total_size"), total),
                        "NVFP4 checkpoint size mismatch");
                w.fixed = mib(total);
            } else {
                w.scan(dir, "model.safetensors.index.json", false, [](const Json &v, Size available) -> Size {
                    return fastmuse::meta::tensorSpan(v, available).size;
                });
            }
        }
        const char *draft = std::getenv("FASTLLM_HUB_FASTMUSE_DFLASH_DIR");
        if (draft && *draft) {
            require(Path(draft).is_absolute() && gg::modelFile(draft) == gguf, "incompatible Muse draft format");
            Size size = 0;
            Format assistant = Format::BF16;
            const int limit = gguf ? inspectFile(draft, true, size)
                                   : fastmuse::meta::validateConfig(draft, true, &assistant);
            require((format == Format::FractionalQ4) == (assistant == Format::FractionalQ4) &&
                    (format == Format::NVFP4) == (assistant == Format::NVFP4), "incompatible Muse draft precision");
            if (limit < w.maxContext) return w;
            w.draft = gguf ? size : mib(std::filesystem::file_size(Path(draft) / "model.safetensors"));
            w.draftDir = draft;
            w.draftLimit = 7;
        }
        return w;
    }
    static void check(const Request &r, const Weights &w) {
        if (w.quantMethod == "w8a8")
            require(sm == 75 && r.cards == 2 && r.parallel != "pp", "W8A8 requires SM75 TP2");
        else
            require(r.cards == 1 && r.parallel == "auto", "expected one CUDA device");
        require(r.kv != "fp8" || (sm >= 75 && w.quantMethod != "int4"), "incompatible FP8 KV");
        require(r.batch <= fastmuse::MaxBatch && r.chunk <= 8192 && r.threads <= 64 && r.width <= 7,
                "excessive engine limits");
        require((r.kv == "auto" || r.kv == "bf16" || r.kv == "fp8") &&
                    (r.precision == "auto" || (r.precision == "fp8" && (w.quantMethod.empty() || w.quantMethod == "fp8")) ||
                     (w.quantMethod == "gguf" && (r.precision == "bf16" || r.precision == "a8"))),
                "incompatible Muse precision or KV");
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
        p.precision = w.quantMethod.empty() || w.quantMethod == "fp8" ? "fp8" : "auto";
        if (w.quantMethod == "gguf") {
            const bool automatic = r.precision == "auto" &&
                                   (sm == 75 || (sm == 120 && w.preferredPrecision == "a8" &&
                                                 !fp8 && p.batch <= 2 && p.context <= 131072));
            p.precision = r.precision == "a8" || automatic ? "a8" : "bf16";
            p.args.push_back(p.precision == "a8" ? "--gguf-a8" : "--no-gguf-a8");
        }
        p.fixed = w.fixed + 80;
        if (w.quantMethod == "w8a8") {
            p.arg("--tp", 1); // Second index in the remapped visible pair.
            p.fixed = (w.fixed + 1) / 2 + 1536;
        }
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
