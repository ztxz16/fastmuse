#include "layout.h"
#include "draft_width.h"
#include "gguf.h"
#include "generation.h"
#include "metadata.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
using namespace fastmuse;

namespace {
template <class F> bool rejects(F f) {
    try {
        f();
    } catch (const std::invalid_argument &) {
        return true;
    }
    return false;
}
bool testDraftLogits() {
    using namespace fastmuse::meta;
    const auto raw = draftLogits(parse(R"({"dflash_config":{}})"));
    const auto legacy = draftLogits(parse(R"({"dflash_config":{
        "output_multiplier":0.19611613513818404,"final_logit_softcapping":20}})"));
    // The second candidate earns a transition bonus of 0.5.
    if (raw(10.f) != 10.f || raw(10.f) <= raw(9.f) + .5f || legacy(10.f) >= legacy(9.f) + .5f ||
        legacy.scale != 0.19611613513818404f || legacy.cap != 20.f || std::abs(legacy(10.f) - 1.9549f) > 1e-6f)
        return false;
    const auto scaled = draftLogits(parse(R"({"output_multiplier":2,"dflash_config":{
        "output_multiplier":3,"final_logit_softcapping":null}})"));
    if (scaled(-2.f) != -6.f || draftLogits(parse(R"({"output_multiplier":2,"dflash_config":{}})"))(3.f) != 6.f)
        return false;
    for (auto s : {R"({"dflash_config":{"output_multiplier":0}})", R"({"dflash_config":[]})",
                   R"({"dflash_config":{"output_multiplier":1e90}})",
                   R"({"dflash_config":{"final_logit_softcapping":-1}})",
                   R"({"dflash_config":{"output_multiplier":"2"}})"})
        if (!rejects([&] { draftLogits(parse(s)); }))
            return false;
    return true;
}

std::filesystem::path tempDir() {
    const auto root = std::filesystem::temp_directory_path();
    std::random_device random;
    for (int i = 0; i < 16; ++i) {
        auto path = root / ("fastmuse-" + std::to_string(random()));
        if (std::filesystem::create_directory(path))
            return path;
    }
    throw std::runtime_error("Cannot create test directory");
}

bool testGenerationConfig() {
    const auto path = tempDir();
    const auto file = path / "generation_config.json";
    std::ofstream(path / "config.json") << R"({"text_config":{"max_position_embeddings":1048576}})";
    auto d = meta::chatDefaults(path);
    bool ok = d.glimmer15 && d.sampling.topK == 64 && d.sampling.temperature == 1 && d.sampling.topP == .95f;
    std::ofstream(file) << R"({"do_sample":true,"temperature":0.6,"top_p":0.8,"top_k":0})";
    auto s = meta::chatDefaults(path).sampling;
    ok &= s.temperature == .6f && s.topP == .8f && s.topK == 0;
    std::ofstream(file) << R"({"do_sample":false,"temperature":1})";
    ok &= meta::chatDefaults(path).sampling.temperature == 0;
    std::ofstream(file) << R"({"top_k":1.5})";
    ok &= rejects([&] { meta::chatDefaults(path); });
    std::filesystem::remove_all(path);
    return ok;
}

bool testDraftConfig() {
    using namespace fastmuse::meta;
    const auto path = tempDir();
    const auto file = path / "config.json";
    auto write = [&](int context, const char *eos) {
        std::ofstream(file) << R"({"max_position_embeddings":)" << context << R"(,"eos_token_id":)" << eos
                            << R"(,"hidden_size":6656,"intermediate_size":19968,"num_hidden_layers":5,
            "vocab_size":202048,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,
            "sliding_window":2048,"rms_norm_eps":1e-5,"bos_token_id":200000,"num_target_layers":52,
            "is_causal":false,"rope_parameters":{"rope_theta":500000},"dflash_config":{
            "mask_token_id":201818,"block_size":16,"conv_group_size":16,"conv_kernel_size":2,
            "selector_rank":256,"selector_top_k":16,"target_layer_ids":[1,13,25,37,49]}})";
    };
    DraftLogits logits{2.f, 20.f};
    write(1048576, "[200001,200008]");
    bool valid = validateConfig(path, true, nullptr, &logits) == 1048576 && logits(3.f) == 3.f;
    write(131072, "200001");
    valid = valid && validateConfig(path, true) == 131072;
    write(1048577, "[200001,200008]");
    valid = valid && rejects([&] { validateConfig(path, true); });
    write(1048576, "[200001,42]");
    valid = valid && rejects([&] { validateConfig(path, true); });
    std::filesystem::remove(file);
    std::filesystem::remove(path);
    return valid;
}

bool testShardIndex() {
    using namespace fastmuse::meta;
    auto index = shardIndex(parse(R"({"weight_map":{
        "x":"a.safetensors","y":"b.safetensors","z":"a.safetensors"}})"));
    if (index.size() != 3 || index.at("y") != "b.safetensors" || index.at("x") != index.at("z"))
        return false;
    for (auto s : {R"({})", R"({"weight_map":{}})", R"({"weight_map":[]})", R"({"weight_map":{"a":1}})",
                   R"({"weight_map":{"a":"x.safetensors","a":"y.safetensors"}})",
                   R"({"weight_map":{"a":"../a.safetensors"}})", R"({"weight_map":{"a":"..\\a.safetensors"}})",
                   R"({"weight_map":{"a":"C:a.safetensors"}})", R"({"weight_map":{"a":"a\u0000.safetensors"}})",
                   R"({"weight_map":{"a":"a.bin"}})", R"({"weight_map":{"a":".safetensors"}})"})
        if (!rejects([&] { shardIndex(parse(s)); }))
            return false;
    return true;
}

bool testMetadata() {
    using namespace fastmuse::meta;
    if (contextLimit(1048576) != MaxContext || contextLimit(Window) != Window ||
        !rejects([] { contextLimit(Window - 1); }) || !rejects([] { contextLimit(8192.5); }) ||
        !rejects([] { contextLimit(4294967296.); }))
        return false;
    auto fp8 = parse(R"({"config_groups":{"FP8_BLOCK":{"weights":{"block_structure":[128,128]},
        "input_activations":{"group_size":128}}}})");
    auto i8 = parse(R"({"format":"int-quantized","config_groups":{"group_0":{
        "weights":{"num_bits":8,"type":"int","symmetric":true,"dynamic":false,"strategy":"channel"},
        "input_activations":{"num_bits":8,"type":"int","symmetric":true,"dynamic":true,"strategy":"token"}}}})");
    if (isW8A8(fp8) || !isW8A8(i8))
        return false;
    auto fq = parse(R"({"quant_method":"fractional_q4","group_size":256,"format":"packed","bits":4})");
    if (modelFormat(fq, false) != Format::FractionalQ4 || modelFormat(fq, true) != Format::FractionalQ4)
        return false;
    fq["group_size"].SetInt(32);
    if (!rejects([&] { modelFormat(fq, false); }) || !rejects([&] { modelFormat(fq, true); }))
        return false;
    fq["group_size"].SetInt(256);
    fq["bits"].SetInt(8);
    if (!rejects([&] { modelFormat(fq, false); }))
        return false;
    auto nv = parse(R"({"quant_method":"modelopt","quant_algo":"MIXED_PRECISION","quantized_layers":{
        "lm_head":{"group_size":16,"quant_algo":"NVFP4"},
        "model.language_model.embed_tokens":{"group_size":16,"quant_algo":"W4A16_NVFP4"}}})");
    auto draft = parse(R"({"quant_method":"modelopt","quant_algo":"W4A16_NVFP4","group_size":16})");
    if (modelFormat(nv, false) != Format::NVFP4 || modelFormat(draft, true) != Format::NVFP4 ||
        !rejects([&] { modelFormat(nv, true); }) || !rejects([&] { modelFormat(i8, true); }))
        return false;
    nv["quantized_layers"]["lm_head"]["group_size"].SetInt(32);
    draft["group_size"].SetInt(32);
    if (!rejects([&] { modelFormat(nv, false); }) || !rejects([&] { modelFormat(draft, true); }))
        return false;
    auto &group = i8["config_groups"]["group_0"];
    group.AddMember("output_activations", Value(), i8.GetAllocator());
    if (!isW8A8(i8))
        return false;
    group["output_activations"].SetObject();
    if (!rejects([&] { isW8A8(i8); }))
        return false;
    group["output_activations"].SetNull();
    group["input_activations"]["dynamic"].SetBool(false);
    if (!rejects([&] { isW8A8(i8); }))
        return false;
    group["input_activations"]["dynamic"].SetBool(true);
    group["weights"]["symmetric"].SetBool(false);
    if (!rejects([&] { isW8A8(i8); }))
        return false;
    auto doc = parse(R"({"data_offsets":[4294967296,4294968319],"multiplier":0.19611613513818404})");
    auto span = tensorSpan(doc, 4294968319);
    if (span.offset != 4294967296 || span.size != 1023 ||
        field(doc, "multiplier").GetDouble() != 0.19611613513818404 ||
        !rejects([&] { field(doc, "missing"); }) || !rejects([&] { tensorSpan(doc, 4294968318); }))
        return false;
    for (auto s : {"{}", "[]", R"({"data_offsets":[-1,2]})", R"({"data_offsets":[1,1]})",
                   R"({"data_offsets":[20,12]})", R"({"data_offsets":[0,4.5]})", R"({"data_offsets":[0]})"})
        if (!rejects([&] { tensorSpan(parse(s), 64); }))
            return false;
    return true;
}

// Exercise the file reader without downloading weights or requiring a GPU.
bool testGGUF() {
    static_assert(Config{}.ggufA8, "GGUF activation quantization must be on by default");
    namespace fs = std::filesystem;
    struct Files {
        fs::path dir;
        fs::path a = dir / "tiny-00001-of-00002.gguf", b = dir / "tiny-00002-of-00002.gguf";
        fs::path single = dir / "mixture-of-experts.gguf", draft = dir / "dflash-tiny.gguf";
        ~Files() {
            fs::remove(a);
            fs::remove(b);
            fs::remove(single);
            fs::remove(draft);
            fs::remove(dir);
        }
    } files{tempDir()};
    auto shard = [&](int part, uint32_t type = 8, uint64_t width = 32, uint64_t offset = 0) {
        std::ofstream out(part ? files.b : files.a, std::ios::binary);
        auto put = [&](auto value) { out.write(reinterpret_cast<const char *>(&value), sizeof(value)); };
        auto text = [&](std::string_view key) {
            put(uint64_t(key.size()));
            out << key;
        };
        out << "GGUF";
        put(3u);
        put(uint64_t(1));
        put(uint64_t(2));
        text("split.count");
        put(2u);
        put(uint16_t(2));
        text("split.no");
        put(2u);
        put(uint16_t(part));
        text(part ? "b" : "a");
        put(part ? 4u : 2u);
        put(width);
        put(uint64_t(16));
        if (part) {
            put(uint64_t(1));
            put(uint64_t(1));
        }
        put(type);
        put(offset);
        while (out && out.tellp() % 32)
            out.put(0);
        out << std::string(16 * std::max<size_t>(34, gguf::rowBytes(gguf::Type(type), int(width))), 'x');
    };
    std::ofstream(files.single).put('x');
    std::ofstream(files.draft).put('x');
    if (!gguf::modelFile(files.dir) || gguf::resolve(files.dir) != files.single ||
        gguf::resolve(files.dir, "dflash") != files.draft)
        return false;
    shard(0);
    shard(1);
    if (!rejects([&] { gguf::resolve(files.dir); }))
        return false;
    fs::remove(files.single);
    {
        gguf::Reader reader(gguf::resolve(files.dir));
        const auto &a = reader.tensor("a", {16, 32}), &b = reader.tensor("b", {16, 32});
        if (a.fd == b.fd || a.type != gguf::Q8_0 || b.bytes != 16 * 34 || b.offset % 32 ||
            !rejects([&] { reader.tensor("a", {32, 16}); }) || !rejects([&] { gguf::Reader wrong(files.b); }))
            return false;
    }
    auto bad = [&] { return rejects([&] { gguf::Reader invalid(files.a); }); };
    fs::resize_file(files.b, fs::file_size(files.b) - 1);
    if (!bad())
        return false;
    shard(1, 8, 31);
    if (!bad())
        return false;
    shard(1, 8, 32, 1);
    if (!bad())
        return false;
    for (auto t : {gguf::Q2_0, gguf::Q4_K, gguf::Q6_K, gguf::IQ1_M, gguf::IQ3_S, gguf::F16, gguf::BF16, gguf::F32}) {
        shard(1, t, 256);
        {
            gguf::Reader mixed(files.a);
            if (mixed.tensor("b", {16, 256}).bytes != 16 * gguf::rowBytes(t, 256))
                return false;
        }
        fs::resize_file(files.b, fs::file_size(files.b) - 1);
        if (!bad())
            return false;
    }
    shard(1, gguf::Q4_K, 128);
    if (!bad())
        return false;
    shard(1, 99);
    return bad();
}
bool testDraftWidths() {
    for (int cap = 1; cap <= 16; ++cap) {
        DraftWidths fixed(cap, false), automatic(cap, true);
        if (fixed.count != 1 + (cap > 1) || automatic.count > DraftWidths::capacity ||
            automatic.rows[automatic.count - 1] != cap)
            return false;
        for (int remaining = 1; remaining <= 16; ++remaining) {
            if (fixed.rows[fixed.fitting(remaining)] != (remaining >= cap ? cap : 1))
                return false;
            int expected = remaining >= cap ? cap : remaining >= 8 ? 8 : remaining >= 4 ? 4 : 1;
            if (automatic.rows[automatic.fitting(remaining)] != expected)
                return false;
        }
    }
    DraftWidths w(16, true);
    DraftWidths busy(8, true, true);
    if (busy.count != 4 || busy.rows[busy.fitting(3)] != 2 || busy.rows[busy.fitting(7)] != 4 ||
        busy.rows[busy.fitting(8)] != 8 || DraftWidths(8, false, true).count != 2)
        return false;
    DraftHistory branch;
    branch.observePath(w, 3, (1u << 1) | (1u << 7) | (1u << 12));
    if (branch.missed[3] != 0.2 || branch.missed[7] != 0.1 || branch.missed[15] != 0.)
        return false;
    DraftHistory slots[2]{};
    auto &history = slots[0];
    DraftHistory::Costs costs{};
    Row anchors[2]{{1, 0, 12}, {1, 1, 23}};
    const DraftWidths::Timings ms{10, 13, 14, 15};
    auto choose = [&](int last = 3, int n = 1) {
        return DraftHistory::choose(w, last, ms, costs, slots, anchors, n);
    };
    auto simulate = [&](bool accept) {
        int i = choose();
        Step result{};
        result.count = accept ? w.rows[i] : 1;
        costs.observe(w, i, &result, 1, ms[i]);
        history.observe(w.rows[i], result);
    };
    if (choose() != 2)
        return false;
    simulate(true);
    if (choose() != 3 || history.positions[7].trials != 0 || choose(1) > 1)
        return false;
    // Warm estimates must yield to the measured cost of the full block.
    Step full{};
    full.count = 16;
    costs.observe(w, 3, &full, 1, 80);
    history.observe(16, full);
    if (choose() != 2)
        return false;
    // Reusing a slot clears its acceptance estimates but keeps measured costs.
    history.reset();
    if (choose() != 2 || costs.time[3].value != 80 || history.pooled.trials)
        return false;
    costs = DraftHistory::Costs{};
    for (int i = 0; i < 12 && choose(); ++i)
        simulate(false);
    if (choose() || history.positions[1].trials)
        return false;
    for (int i = 0; i < DraftHistory::probeInterval; ++i)
        simulate(false);
    if (choose() != 1)
        return false;
    for (int i = 0; i < 16 && choose() != 3; ++i)
        simulate(true);
    if (choose() != 3)
        return false;
    // Another slot can be reused without losing the live request's history.
    slots[1] = history;
    history.reset();
    if (choose() != 2 || choose(3, 2) != 3)
        return false;
    std::swap(anchors[0], anchors[1]);
    return choose() == 3 && choose(0) == 0 && choose(3, 2) == 3;
}
bool testLayout() {
    // The seven-row prefix must not turn into a separate split-K projection.
    // The second long slot can still drop its expired rows.
    constexpr int ends[] = {6, 2227, 4572};
    int calls = 0, first[3]{}, count[3]{};
    auto collect = [&](int offset, int n) {
        first[calls] = offset;
        count[calls++] = n;
    };
    draftSpans(4573, ends, 3, collect);
    if (calls != 2 || first[0] != 0 || count[0] != 2228 || first[1] != 2525 || count[1] != Window)
        return false;
    calls = 0;
    draftSpans(4573, nullptr, 0, collect);
    if (calls != 1 || first[0] != 0 || count[0] != 4573)
        return false;
    constexpr int shortTail[] = {5 * draftTileRows(H * DraftLayers)};
    calls = 0;
    draftSpans(shortTail[0] + 1, shortTail, 1, collect);
    if (calls != 1 || first[0] != 0 || count[0] != shortTail[0] + 1)
        return false;
    if (httpInputBytes(8192) != (1u << 20) || httpInputBytes(MaxContext) != (16u << 20))
        return false;
    for (int context : {2, 17, 2048, 2049, 8192, 131072, MaxContext}) {
        for (int batch = 1; batch <= MaxBatch; batch++) {
            for (int depth : {0, 1, 7, 10, 15}) {
                Layout l(batch, context, 3, depth);
                int peak = 0;
                for (int n = 1; n <= batch; n++) {
                    int width = std::min({context, depth + 1, n <= 8 ? 16 : 8});
                    if (l.width(n) != width)
                        return false;
                    peak = std::max(peak, n * width);
                }
                int cap = std::min(context, Window + l.rows);
                if (l.rows < 3 || l.rows < peak || l.outputs != peak || l.localKv != cap ||
                    l.draftKv != (depth ? cap : 0))
                    return false;
            }
        }
    }
    Layout ring(4, 8192, 256, 7);
    // A rejected draft tail can evict the first tokens before they are committed.
    if (!ring.reusable(2297, 12) || ring.reusable(2298, 12))
        return false;
    if (!ring.reusable(4096, 3847) || ring.reusable(4096, 3846))
        return false;
    Layout full(4, 8192, 256, 0, false);
    return full.localKv == 8192 && full.reusable(4096, 10);
}
} // namespace
int main() {
    if (!testGenerationConfig()) {
        std::fprintf(stderr, "Generation config checks failed\n");
        return 1;
    }
    if (!testDraftLogits()) {
        std::fprintf(stderr, "DFlash2 logit checks failed\n");
        return 1;
    }
    if (!testDraftConfig()) {
        std::fprintf(stderr, "Draft configuration checks failed\n");
        return 1;
    }
    if (!testShardIndex()) {
        std::fprintf(stderr, "Safetensors index checks failed\n");
        return 1;
    }
    if (!testMetadata()) {
        std::fprintf(stderr, "Metadata checks failed\n");
        return 1;
    }
    if (!testGGUF()) {
        std::fprintf(stderr, "GGUF checks failed\n");
        return 1;
    }
    if (!testLayout()) {
        std::fprintf(stderr, "Workspace or prefix checks failed\n");
        return 1;
    }
    if (!testDraftWidths()) {
        std::fprintf(stderr, "Adaptive draft checks failed\n");
        return 1;
    }
    return 0;
}
