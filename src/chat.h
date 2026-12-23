#pragma once
#include "media.h"

namespace fastmuse::http {
inline bool content(Buffer &p, const Json &value, Media *media = nullptr) {
    if (value.IsString()) {
        p.add(str(value));
        return true;
    }
    if (!value.IsArray())
        return false;
    for (const auto &item : value.GetArray()) {
        auto type = get(item, "type");
        if (media && (type == "image_url" || type == "video_url")) {
            bool video = type == "video_url";
            const auto &src = field(item, video ? "video_url" : "image_url");
            if (!media->append(p, src.IsString() ? str(src) : get(src, "url"), video))
                return false;
            continue;
        }
        if (get(item, "type") != "text" || !field(item, "text").IsString())
            return false;
        p.add(get(item, "text"));
    }
    return true;
}
inline bool chat(Buffer &p, const Json &body, char *scratch, Media *media) {
    const auto &messages = field(body, "messages"), &tools = field(body, "tools");
    if (!messages.IsArray() || messages.Empty() || (!tools.IsNull() && !tools.IsArray()))
        return false;
    bool hasTools = tools.IsArray() && !tools.Empty();
    View strength = get(body, "reasoning_effort");
    if (strength.empty())
        strength = "high";
    if (!flag(body, "enable_thinking", true))
        strength = "none";
    if (strength != "high" && strength != "medium" && strength != "low" && strength != "none")
        return false;
    View groups[64];
    int count = 0;
    p.clear();
    p.add("<|start|>system<|message|>");
    int first = 0;
    if (get(messages[0], "role") == "system") {
        if (!content(p, field(messages[0], "content")))
            return false;
        first = 1;
    } else
        p.add("You are a helpful AI assistant.\nKnowledge cutoff: 2026-01-04.");
    if (p.view().find("Reasoning strength:") == View::npos) {
        p.add("\n\nReasoning strength: ");
        p.add(strength);
        p.add(".");
    }
    if (hasTools) {
        p.add("\n\nIn this environment you have access to a set of tools you can use to answer the user's "
              "question.\n\n"
              "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
              "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n"
              "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n"
              "</atem:invoke>\n</atem:function_calls>\n\n// Tool metadata\n");
        for (auto &t : tools.GetArray()) {
            auto name = get(field(t, "function"), "name");
            if (name.empty() || name.find_first_of(" \"<>\n\r\t") != View::npos)
                return false;
            auto ns = name.substr(0, name.find('.'));
            int i = 0;
            for (; i < count; i++)
                if (groups[i] == ns)
                    break;
            if (i == count) {
                if (count == 64)
                    return false;
                groups[count++] = ns;
                p.add("{\"name\": ");
                p.quoted(ns);
                p.add(", \"description\": \"\"}\n");
            }
        }
        p.add("// Function schemas");
        for (auto &t : tools.GetArray()) {
            const auto &f = field(t, "function");
            p.add("\n{\"name\": ");
            p.quoted(get(f, "name"));
            p.add(", \"description\": ");
            p.quoted(get(f, "description"));
            p.add(", \"parameters\": ");
            json(p, field(f, "parameters"));
            p.add("}");
        }
    }
    p.add("\n\n# Valid recipients: \"self\"");
    for (int i = 0; i < count; i++) {
        p.add(", \"");
        p.add(groups[i]);
        p.add(".*\"");
    }
    p.add(", \"user\".<|eot|>");
    for (unsigned i = first; i < messages.Size(); i++) {
        auto &msg = messages[i];
        auto role = get(msg, "role");
        if (role == "user") {
            p.add("<|start|>user<|message|>");
            if (!content(p, field(msg, "content"), media))
                return false;
            p.add("<|eot|>");
        } else if (role == "assistant") {
            if (auto reasoning = get(msg, "reasoning_content"); !reasoning.empty()) {
                p.add("<|start|>assistant to=self<|message|>");
                p.add(reasoning);
                p.add("<|eom|>");
            }
            auto &calls = field(msg, "tool_calls");
            if (calls.IsArray() && !calls.Empty()) {
                int idx = 0;
                for (auto &call : calls.GetArray()) {
                    auto &f = field(call, "function");
                    auto name = get(f, "name");
                    if (name.empty())
                        return false;
                    p.add("<|start|>assistant to=");
                    p.add(name);
                    p.add("<|message|><atem:function_calls>\n<atem:invoke name=\"");
                    p.add(name);
                    p.add("\">\n");
                    Arena mem{scratch, 0, 8 * MiB};
                    Doc parsed(&mem, 1024, &mem);
                    const Json *args = &field(f, "arguments");
                    if (args->IsString()) {
                        auto s = str(*args);
                        if (s.size() >= MiB)
                            return false;
                        memcpy(scratch + 8 * MiB, s.data(), s.size());
                        scratch[8 * MiB + s.size()] = 0;
                        if (!parse(parsed, scratch + 8 * MiB, s.size()))
                            return false;
                        args = &parsed;
                    }
                    if (!args->IsObject())
                        return false;
                    for (auto it = args->MemberBegin(); it != args->MemberEnd(); ++it) {
                        p.add("<atem:parameter name=\"");
                        p.add(str(it->name));
                        p.add("\">");
                        if (it->value.IsString())
                            p.add(str(it->value));
                        else
                            json(p, it->value);
                        p.add("</atem:parameter>\n");
                    }
                    p.add("</atem:invoke>\n</atem:function_calls>");
                    p.add(++idx == int(calls.Size()) ? "<|eot|>" : "<|eom|>");
                }
            } else {
                p.add("<|start|>assistant to=user<|message|>");
                if (!content(p, field(msg, "content")))
                    return false;
                p.add("<|eot|>");
            }
        } else if (role == "tool") {
            auto name = get(msg, "name");
            if (name.empty())
                for (unsigned k = 0; k < i; k++) {
                    auto &calls = field(messages[k], "tool_calls");
                    if (calls.IsArray())
                        for (auto &call : calls.GetArray())
                            if (get(call, "id") == get(msg, "tool_call_id"))
                                name = get(field(call, "function"), "name");
                }
            if (name.empty())
                return false;
            p.add("<|start|>tool ");
            p.add(name);
            p.add("<|message|><tool_output name=\"");
            p.add(name);
            p.add("\">\n");
            if (!content(p, field(msg, "content")))
                return false;
            p.add("\n</tool_output><|eot|>");
        } else
            return false;
    }
    p.add("<|start|>assistant");
    if (strength == "none" && !hasTools)
        p.add(" to=user<|message|>");
    return !p.bad;
}
inline bool toolCall(Buffer &dest, View text, Buffer &args, bool stream) {
    constexpr View invoke = "<atem:invoke name=\"", param = "<atem:parameter name=\"";
    size_t at = 0;
    int count = 0;
    while ((at = text.find(invoke, at)) != View::npos) {
        at += invoke.size();
        size_t end = text.find("\">", at);
        if (end == View::npos)
            break;
        auto name = text.substr(at, end - at);
        at = end + 2;
        end = text.find("</atem:invoke>", at);
        if (end == View::npos)
            break;
        auto fields = text.substr(at, end - at);
        args.clear();
        args.add("{");
        int n = 0;
        while (true) {
            size_t i = fields.find(param);
            if (i == View::npos)
                break;
            fields.remove_prefix(i + param.size());
            auto keyEnd = fields.find("\">");
            if (keyEnd == View::npos)
                return false;
            auto key = fields.substr(0, keyEnd);
            fields.remove_prefix(keyEnd + 2);
            auto valueEnd = fields.find("</atem:parameter>");
            if (valueEnd == View::npos)
                return false;
            View value = fields.substr(0, valueEnd);
            if (n++)
                args.add(",");
            args.quoted(key);
            args.add(":");
            if (value == "true" || value == "false" || value == "null")
                args.add(value);
            else {
                double f = 0;
                auto r = std::from_chars(value.data(), value.data() + value.size(), f);
                if (r.ec == std::errc{} && r.ptr == value.data() + value.size() &&
                    value.find_first_not_of("-0123456789.") == View::npos)
                    args.add(value);
                else
                    args.quoted(value);
            }
            fields.remove_prefix(valueEnd + 17);
        }
        args.add("}");
        if (count)
            dest.add(",");
        dest.add("{");
        if (stream) {
            dest.add("\"index\":");
            dest.num(count);
            dest.add(",");
        }
        dest.add("\"id\":\"call_");
        dest.num(count++);
        dest.add("\",\"type\":\"function\",\"function\":{\"name\":");
        dest.quoted(name);
        dest.add(",\"arguments\":");
        dest.quoted(args.view());
        dest.add("}}");
        at = end;
    }
    return count > 0 && !args.bad && !dest.bad;
}
} // namespace fastmuse::http
