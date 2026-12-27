#include "layout.h"
#include "metadata.h"
#include <initializer_list>
#include <limits>

namespace fastmuse::meta {
namespace {
double number(const Value &v) {
    if (!v.IsNumber())
        throw std::invalid_argument("Expected numeric model setting");
    return v.GetDouble();
}
bool matches(const Value &v, std::initializer_list<int> expected) {
    auto values = array(v);
    return values.Size() == expected.size() &&
           std::equal(expected.begin(), expected.end(), values.begin(),
                      [](int a, const Value &b) { return b.IsInt() && a == b.GetInt(); });
}
} // namespace

int contextLimit(double declared) {
    if (!(declared >= Window && declared <= MaxContext) || int(declared) != declared)
        throw std::invalid_argument("Invalid Muse context length");
    return int(declared);
}

std::map<std::string, std::string> shardIndex(const Value &manifest) {
    const auto &weights = field(manifest, "weight_map");
    if (!weights.IsObject() || weights.ObjectEmpty())
        throw std::invalid_argument("Invalid safetensors weight map");
    std::map<std::string, std::string> index;
    for (const auto &entry : weights.GetObject()) {
        const auto name = text(entry.name), file = text(entry.value);
        constexpr std::string_view suffix = ".safetensors";
        if (file.size() <= suffix.size() || !file.ends_with(suffix) ||
            file.find_first_of("/\\:") != file.npos || file.find('\0') != file.npos)
            throw std::invalid_argument("Invalid safetensors shard filename");
        if (name.empty() || name.find('\0') != name.npos || !index.emplace(name, file).second)
            throw std::invalid_argument("Invalid or duplicate tensor in safetensors index");
    }
    return index;
}

bool isW8A8(const Value &quant) {
    auto &groups = field(quant, "config_groups");
    if (groups.IsObject() && groups.MemberCount() == 1 && !groups.HasMember("FP8_BLOCK") &&
        text(field(quant, "format")) == "int-quantized") {
        const auto &group = groups.MemberBegin()->value;
        auto symmetricInt8 = [](const Value &v, std::string_view strategy, bool dynamic) {
            return integer(field(v, "num_bits")) == 8 && text(field(v, "type")) == "int" &&
                   field(v, "symmetric").IsTrue() && text(field(v, "strategy")) == strategy &&
                   (dynamic ? field(v, "dynamic").IsTrue() : field(v, "dynamic").IsFalse());
        };
        if (!symmetricInt8(field(group, "weights"), "channel", false) ||
            !symmetricInt8(field(group, "input_activations"), "token", true))
            throw std::invalid_argument(
                "Expected symmetric per-channel weights and dynamic per-token INT8 inputs");
        if (group.HasMember("output_activations") && !group["output_activations"].IsNull())
            throw std::invalid_argument("W8A8 output quantization is not supported");
        return true;
    }
    auto &block = field(groups, "FP8_BLOCK");
    if (!matches(field(field(block, "weights"), "block_structure"), {128, 128}) ||
        number(field(field(block, "input_activations"), "group_size")) != 128)
        throw std::invalid_argument("Expected Muse Glimmer FP8-block");
    return false;
}

Format modelFormat(const Value &quant, bool draft) {
    if (quant.IsObject() && quant.HasMember("quant_method") &&
        text(quant["quant_method"]) == "fractional_q4") {
        if (integer(field(quant, "bits")) != 4 || integer(field(quant, "group_size")) != 256 ||
            text(field(quant, "format")) != "packed")
            throw std::invalid_argument("Expected packed Muse INT4 weights with 256-element groups");
        return Format::FractionalQ4;
    }
    if (quant.IsObject() && quant.HasMember("quant_method") && text(quant["quant_method"]) == "modelopt") {
        auto algo = text(field(quant, "quant_algo"));
        if (draft) {
            if (algo != "W4A16_NVFP4" || integer(field(quant, "group_size")) != 16)
                throw std::invalid_argument("Unsupported ModelOpt assistant");
        } else {
            const auto &layers = field(quant, "quantized_layers");
            if (algo != "MIXED_PRECISION" || !layers.IsObject())
                throw std::invalid_argument("Expected mixed ModelOpt NVFP4");
            for (auto &item : layers.GetObject()) {
                auto name = text(item.name);
                if (!name.starts_with("model.language_model.") && name != "lm_head")
                    continue;
                auto a = text(field(item.value, "quant_algo"));
                if ((a != "W4A16_NVFP4" && a != "NVFP4") || integer(field(item.value, "group_size")) != 16)
                    throw std::invalid_argument("Expected NVFP4 text weights with 16-element groups");
            }
        }
        return Format::NVFP4;
    }
    if (draft)
        throw std::invalid_argument("Unsupported assistant quantization");
    return isW8A8(quant) ? Format::W8A8 : Format::FP8;
}

DraftLogits draftLogits(const Value &config) {
    const auto &params = field(config, "dflash_config");
    if (!params.IsObject())
        throw std::invalid_argument("Invalid dflash_config");
    auto setting = [&](const char *key, float fallback) {
        const auto &obj = params.HasMember(key) ? params : config;
        if (!obj.HasMember(key) || obj[key].IsNull())
            return fallback;
        const double value = number(obj[key]);
        if (value < 0 || value > std::numeric_limits<float>::max() || (value > 0 && float(value) == 0))
            throw std::invalid_argument("Invalid DFlash2 logit parameter");
        return float(value);
    };
    DraftLogits logits{setting("output_multiplier", 1.f), setting("final_logit_softcapping", 0.f)};
    if (logits.scale == 0.f)
        throw std::invalid_argument("Invalid DFlash2 logit transform");
    return logits;
}

// Tensor shapes alone cannot distinguish different attention patterns,
// rotary conventions or draft feature layers with the same hidden size.
int validateConfig(const std::filesystem::path &dir, bool draft, Format *format, DraftLogits *logits) {
    auto root = load(dir / "config.json");
    const Value &cfg = draft ? static_cast<const Value &>(root) : field(root, "text_config");
    auto get = [&](const char *key) -> const Value & { return field(cfg, key); };
    auto &eos = get("eos_token_id");
    bool validEos = eos.IsInt() ? eos.GetInt() == 200001 : draft && eos.IsArray() && matches(eos, {200001, 200008});
    int context = contextLimit(integer(get("max_position_embeddings")));
    if (integer(get("hidden_size")) != H || integer(get("intermediate_size")) != F ||
        integer(get("num_hidden_layers")) != (draft ? DraftLayers : L) || integer(get("vocab_size")) != Vocab ||
        integer(get("num_attention_heads")) != Q / D ||
        integer(get("num_key_value_heads")) != (draft ? DraftKV : KV) / D || integer(get("head_dim")) != D ||
        integer(get("sliding_window")) != Window || number(get("rms_norm_eps")) != 1.e-5 ||
        integer(get("bos_token_id")) != 200000 || !validEos)
        throw std::invalid_argument("Unsupported Muse model dimensions or context");

    auto weights = draft && !root.HasMember("quantization_config")
                       ? Format::BF16
                       : modelFormat(field(root, "quantization_config"), draft);
    if (format)
        *format = weights;
    else if (weights != (draft ? Format::BF16 : Format::FP8))
        throw std::invalid_argument("This backend requires FP8-block and a BF16 assistant");
    if (draft) {
        auto &c = get("dflash_config");
        if (integer(get("num_target_layers")) != L || !get("is_causal").IsFalse() ||
            number(field(get("rope_parameters"), "rope_theta")) != 500000 ||
            number(field(c, "mask_token_id")) != Mask || number(field(c, "block_size")) != 16 ||
            number(field(c, "conv_group_size")) != 16 || number(field(c, "conv_kernel_size")) != 2 ||
            number(field(c, "selector_rank")) != Rank || number(field(c, "selector_top_k")) != 16 ||
            !matches(field(c, "target_layer_ids"), {1, 13, 25, 37, 49}))
            throw std::invalid_argument("Unsupported Muse DFlash2 configuration");
        const auto scores = draftLogits(cfg);
        if (logits)
            *logits = scores;
        return context;
    }
    if (text(field(root, "model_type")) != "muse_glimmer" || number(get("qk_scale_factor")) != 3.87 ||
        number(get("post_norm_eps")) != 1.e-8 || number(get("final_logit_softcapping")) != 20 ||
        number(get("output_multiplier")) != 0.19611613513818404)
        throw std::invalid_argument("Unsupported Muse Glimmer normalization or logit settings");
    auto types = array(get("layer_types")), theta = array(get("layer_rope_theta"));
    if (types.Size() != L || theta.Size() != L)
        throw std::invalid_argument("Incomplete Muse attention layout");
    for (int i = 0; i < L; i++) {
        bool local = localLayer(i);
        if (text(types[i]) != (local ? "sliding_attention" : "full_attention") ||
            number(theta[i]) != (local ? 500000 : 0))
            throw std::invalid_argument("Unsupported attention layout");
    }
    return context;
}
} // namespace fastmuse::meta
