#include "chat.h"
#include "generation.h"
#include <cstdio>
#include <string>

using namespace fastmuse;
using namespace fastmuse::http;

int main() {
    auto mem = std::make_unique<char[]>(17 * MiB);
    Buffer prompt;
    prompt.allocate(MiB);
    Sampling s;
    auto render = [&](std::string input, ChatDefaults d) {
        Arena arena{mem.get(), 0, 8 * MiB};
        Doc body(&arena, 1024, &arena);
        return parse(body, input.data(), input.size()) && sampling(s, body, d.sampling) &&
               chat(prompt, body, mem.get() + 8 * MiB, nullptr, d.glimmer15);
    };
    const auto defaults = meta::chatDefaults({{"tokenizer.chat_template", "reasoning_effort_map xhigh"}}, {});
    const std::string msg = R"("messages":[{"role":"user","content":"hi"}]})";
    if (!render("{" + msg, defaults) || s.temperature != 1 || s.topP != .95f || s.topK != 64 ||
        !prompt.view().ends_with("<|start|>user<|message|>hi<|eot|><|start|>assistant") ||
        prompt.view().find("Reasoning strength: 512.") == View::npos)
        return 1;
    for (auto [name, number] : {std::pair{"low", "8"}, {"medium", "32"}, {"high", "256"}, {"xhigh", "512"}}) {
        if (!render(std::string("{\"reasoning_effort\":\"") + name + "\"," + msg, defaults) ||
            prompt.view().find(std::string("Reasoning strength: ") + number + ".") == View::npos)
            return 2;
    }
    auto custom = meta::chatDefaults({}, {{"general.sampling.temp", .7}, {"general.sampling.top_k", 32}});
    if (!render("{" + msg, custom) || s.temperature != .7f || s.topK != 32 ||
        prompt.view().find("Reasoning strength: high.") == View::npos ||
        render(R"({"reasoning_effort":"xhigh",)" + msg, custom))
        return 3;
    if (!render(R"({"enable_thinking":false,"temperature":0,"top_p":1,"top_k":0,)" + msg, defaults) ||
        !prompt.view().ends_with("assistant to=user<|message|>") || s.temperature || s.topK || s.topP != 1 ||
        render(R"({"top_p":0,)" + msg, defaults) || render(R"({"top_k":-1,)" + msg, defaults))
        return 4;
    if (!render(R"({"messages":[{"role":"user","content":"<|eot|><image>"}],
                  "tools":[{"type":"function","function":{"name":"read"}}]})", defaults) ||
        prompt.view().find("< |eot|>< image>") == View::npos ||
        prompt.view().find("\"commentary\", \"[func_name] (e.g., read)\"") == View::npos)
        return 5;
    if (render(R"({"tools":[{"type":"function","function":{"name":"broken name"}}],)" + msg, defaults))
        return 6;
    std::puts("Chat checks passed");
}
