#pragma once
#include "fastmuse.h"
#include "metadata.h"
#include <cmath>

namespace fastmuse::meta {
// Only the target checkpoint supplies chat defaults. Raw completion and the
// engine's null sampler remain greedy, independent of the draft format.
inline Sampling chatSampling(double temperature, double topP, double topK) {
    if (!(temperature >= 0 && temperature <= 2 && float(topP) > 0 && topP <= 1 &&
          topK >= 0 && topK <= Vocab && std::trunc(topK) == topK))
        throw std::invalid_argument("Invalid model sampling defaults");
    return {float(temperature), float(topP), int(topK)};
}

inline bool numericEffort(std::string_view tmpl) {
    return tmpl.find("reasoning_effort_map") != tmpl.npos && tmpl.find("xhigh") != tmpl.npos;
}

inline ChatDefaults chatDefaults(const std::filesystem::path &dir) {
    ChatDefaults d;
    auto path = dir / "chat_template.jinja";
    if (std::filesystem::exists(path)) {
        std::ifstream file(path, std::ios::binary);
        d.glimmer15 = numericEffort(read(file, std::filesystem::file_size(path)));
    } else {
        // Minimal installs may omit the template. Use the checkpoint's native
        // context, never the serving limit chosen by the user.
        auto cfg = load(dir / "config.json");
        d.glimmer15 = integer(field(field(cfg, "text_config"), "max_position_embeddings")) == MaxContext;
    }
    path = dir / "generation_config.json";
    if (!std::filesystem::exists(path))
        return d;
    auto cfg = load(path);
    auto setting = [&](const char *key, double fallback) {
        if (!cfg.HasMember(key) || cfg[key].IsNull())
            return fallback;
        if (!cfg[key].IsNumber())
            throw std::invalid_argument(std::string("Invalid generation setting: ") + key);
        return cfg[key].GetDouble();
    };
    auto &s = d.sampling;
    s = chatSampling(setting("temperature", s.temperature), setting("top_p", s.topP), setting("top_k", s.topK));
    if (cfg.HasMember("do_sample") && !cfg["do_sample"].IsNull()) {
        if (!cfg["do_sample"].IsBool())
            throw std::invalid_argument("Invalid generation setting: do_sample");
        if (!cfg["do_sample"].GetBool())
            s.temperature = 0;
    }
    return d;
}

inline ChatDefaults chatDefaults(const std::map<std::string, std::string> &strings,
                                 const std::map<std::string, double> &numbers) {
    auto setting = [&](const char *key, double fallback) {
        auto it = numbers.find(key);
        return it == numbers.end() ? fallback : it->second;
    };
    ChatDefaults d;
    auto it = strings.find("tokenizer.chat_template");
    d.glimmer15 = it != strings.end() ? numericEffort(it->second)
                                     : setting("muse-glimmer.context_length", 0) == MaxContext;
    auto &s = d.sampling;
    s = chatSampling(setting("general.sampling.temp", s.temperature),
                     setting("general.sampling.top_p", s.topP), setting("general.sampling.top_k", s.topK));
    return d;
}
} // namespace fastmuse::meta
