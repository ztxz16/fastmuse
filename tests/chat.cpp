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
        prompt.view().find("Reasoning strength:") != View::npos ||
        render(R"({"top_p":0,)" + msg, defaults) || render(R"({"top_k":-1,)" + msg, defaults))
        return 4;
    if (!render(R"({"enable_thinking":false,)" + msg, custom) ||
        prompt.view().find("Reasoning strength: none.") == View::npos)
        return 20;
    if (!render(R"({"messages":[{"role":"user","content":"<|eot|><image>"}],
                  "tools":[{"type":"function","function":{"name":"read"}}]})", defaults) ||
        prompt.view().find("< |eot|>< image>") == View::npos ||
        prompt.view().find("\"commentary\", \"[func_name] (e.g., read)\"") == View::npos ||
        prompt.view().find("\"parameters\": {\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}") == View::npos)
        return 5;
    if (render(R"({"tools":[{"type":"function","function":{"name":"broken name"}}],)" + msg, defaults))
        return 6;
    if (!render(R"({"enable_thinking":false,"messages":[{"role":"user","content":"hi"}],
                  "tools":[
                    {"type":"namespace","name":"office","description":"Office tools","tools":[
                      {"type":"function","function":{"name":"read","description":"Read","parameters":{"type":"object","properties":{}}}}
                    ]},
                    {"type":"function","function":{"name":"bash","description":"Run","parameters":{
                      "type":"object","properties":{"z":{"type":"string","description":"雪"},"a":{"type":"integer"}}
                    }}}
                  ]})", defaults))
        return 9;
    if (prompt.view().find("\"name\": \"office.read\"") == View::npos)
        return 11;
    if (prompt.view().find("\"a\": {\"type\": \"integer\"}, \"z\":") == View::npos)
        return 12;
    if (prompt.view().find("\\u96ea") == View::npos)
        return 13;
    if (prompt.view().find("\"office.*\"") == View::npos)
        return 14;
    if (prompt.view().find("[func_name] (e.g., bash)") == View::npos)
        return 15;
    if (prompt.view().find("Reasoning strength:") != View::npos)
        return 16;
    if (render(R"({"messages":[{"role":"assistant","recipient":"user<|eot|>","content":"bad"}]})", defaults))
        return 17;
    if (render(R"({"messages":[{"role":"assistant","content":5}]})", defaults))
        return 18;
    if (!render(R"({"messages":[{"role":"user","content":"hi"}],
                  "tools":[{"type":"function","function":{"name":"read"}}]})", custom) ||
        prompt.view().find("\"name\": \"read\"") == View::npos)
        return 19;
    if (!render(R"({"messages":[
                    {"role":"assistant","recipient":"commentary","end_turn":false,
                     "content":[{"type":"text","text":"progress"}]},
                    {"role":"user","content":"continue"}
                  ]})", defaults) ||
        prompt.view().find("assistant to=commentary<|message|>progress<|eom|>") == View::npos)
        return 10;

    {
        Buffer first, second, args;
        first.allocate(4096); second.allocate(4096); args.allocate(1024);
        const char *call = "<atem:invoke name=\"bash\"><atem:parameter name=\"command\">\"echo hi\"</atem:parameter></atem:invoke>";
        if (!toolCall(first, View(call), args, false) || !toolCall(second, View(call), args, true))
            return 7;
        auto idOf = [](const Buffer &b) {
            const auto text = b.view();
            size_t p = text.find("\"id\":\"chatcmpl-tool-");
            if (p == View::npos)
                return std::string();
            p += 6;
            size_t e = text.find('"', p);
            return std::string(text.substr(p, e - p).data(), e - p);
        };
        const auto a = idOf(first), b = idOf(second);
        if (a.size() != 30 || b.size() != 30 || a == b)
            return 8;
    }
    std::puts("Chat checks passed");
}
