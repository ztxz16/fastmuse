#pragma once
#include "media.h"
#include "chat15_tools.h"
#include <atomic>
#include <chrono>
#include <cstdint>

namespace fastmuse::http {
inline bool sampling(Sampling &out, const Json &body, const Sampling &defaults) {
    out.temperature = real(body, "temperature", defaults.temperature);
    out.topP = real(body, "top_p", defaults.topP);
    out.topK = integer(body, "top_k", defaults.topK);
    return out.temperature >= 0 && out.temperature <= 2 && out.topP > 0 && out.topP <= 1 &&
           out.topK >= 0 && out.topK <= Vocab;
}
// Mirror the Glimmer text template without interpreting Jinja in the request path.
inline void chatText(Buffer &p, View s) {
    size_t start = 0;
    for (size_t i = s.find('<'); i != View::npos; i = s.find('<', i + 1)) {
        View tail = s.substr(i);
        if (tail.starts_with("<|") || tail.starts_with("<image>") || tail.starts_with("<video>")) {
            p.add(s.substr(start, i + 1 - start));
            p.add(" ");
            start = i + 1;
        }
    }
    p.add(s.substr(start));
}
inline bool validToolName(View name) {
    return !name.empty() && name.find_first_of(" \"<>\n\r\t") == View::npos;
}
inline View strengthValue(View effort, bool v15) {
    if (effort.empty())
        effort = v15 ? "xhigh" : "high";
    if (effort == "none")
        return effort;
    if (effort == "low")
        return v15 ? "8" : effort;
    if (effort == "medium")
        return v15 ? "32" : effort;
    if (effort == "high")
        return v15 ? "256" : effort;
    return v15 && effort == "xhigh" ? "512" : View{};
}
inline void system15(Buffer &p) {
    p.add("You are an open source large language model trained by Meta Superintelligence Labs"
          "\n\nKnowledge cutoff: 2026-02-28.");
    // UTC date without invoking the libc timezone/locale initialization after seal().
    using namespace std::chrono;
    year_month_day date(floor<days>(system_clock::now()));
    p.add("\n\nCurrent date: ");
    p.num(int(date.year()));
    p.add(unsigned(date.month()) < 10 ? "-0" : "-");
    p.num(unsigned(date.month()));
    p.add(unsigned(date.day()) < 10 ? "-0" : "-");
    p.num(unsigned(date.day()));
    p.add(".");
}
inline void recipients15(Buffer &p, View tool) {
    p.add("\n\nUse the appropriate recipient for each message:\n\n"
          "- \"self\": private reasoning and tool planning.\n"
          "- \"commentary\": user-visible intermediate updates while the assistant will continue working, "
          "including messages sent to the user before or between tool calls.\n");
    if (!tool.empty())
        p.add("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    p.add("- \"user\": messages that end the assistant turn, such as a completed response or clarification "
          "question that waits for the user's reply; do not use for pre-tool updates or partial responses."
          "\n\n# Valid recipients: \"self\", \"commentary\"");
    if (!tool.empty()) {
        p.add(", \"[func_name] (e.g., ");
        p.add(tool);
        p.add(")\"");
    }
    p.add(", \"user\".<|eot|>");
}
inline bool content(Buffer &p, const Json &value, Media *media = nullptr) {
    if (value.IsString()) {
        chatText(p, str(value));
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
        if ((type != "text" && type != "input_text" && type != "output_text") || !field(item, "text").IsString())
            return false;
        chatText(p, get(item, "text"));
    }
    return true;
}
inline bool chat(Buffer &p, const Json &body, char *scratch, Media *media, bool v15) {
    const auto &messages = field(body, "messages"), &tools = field(body, "tools");
    if (!messages.IsArray() || messages.Empty() || (!tools.IsNull() && !tools.IsArray()))
        return false;
    bool hasTools = tools.IsArray() && !tools.Empty();
    const auto &opts = field(body, "chat_template_kwargs");
    const auto &effort = field(body, "reasoning_effort").IsNull() ? field(opts, "reasoning_effort")
                                                                  : field(body, "reasoning_effort");
    if (!effort.IsNull() && !effort.IsString())
        return false;
    bool thinking = flag(body, "enable_thinking", flag(opts, "enable_thinking", true));
    View strength = strengthValue(thinking ? str(effort) : "none", v15);
    if (strength.empty())
        return false;
    // "none" selects direct answering without changing the Glimmer 1.5 template.
    View groups[64];
    int count = 0;
    p.clear();
    p.add("<|start|>system<|message|>");
    int first = 0;
    if (v15)
        system15(p);
    if (get(messages[0], "role") == "system" || get(messages[0], "role") == "developer") {
        if (v15)
            p.add("\n\n");
        if (!content(p, field(messages[0], "content")))
            return false;
        first = 1;
    } else if (!v15)
        p.add("You are a helpful AI assistant.\nKnowledge cutoff: 2026-01-04.");
    const bool hasStrength = p.view().find("Reasoning strength:") != View::npos;
    auto addStrength = [&]() {
        if (!hasStrength && !(v15 && strength == "none")) {
            p.add("\n\nReasoning strength: ");
            p.add(strength);
            p.add(".");
        }
    };
    if (!v15)
        addStrength();
    if (hasTools && v15) {
        p.add("\n\n");
        if (!g15::renderToolDefs(p, tools))
            return false;
    }
    if (hasTools && !v15) {
        p.add("\n\nIn this environment you have access to a set of tools you can use to answer the user's "
              "question.\n\n"
              "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
              "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n"
              "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n"
              "</atem:invoke>\n</atem:function_calls>\n\n");
        if (v15)
            p.add("String and scalar parameters should be specified as is, while lists and objects should "
                  "use JSON format. Note that spaces for string values are not stripped. The output is not "
                  "expected to be valid XML and is parsed with regular expressions.\n"
                  "Here are the functions available in JSONSchema format:\n");
        p.add("// Tool metadata\n");
        if (v15)
            p.add("{\"name\": \"\", \"description\": \"\"}\n");
        for (auto &t : tools.GetArray()) {
            auto name = get(field(t, "function"), "name");
            if (!validToolName(name))
                return false;
            if (v15)
                continue;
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
            const auto &params = field(f, "parameters");
            if (v15 && (params.IsNull() || (params.IsObject() && params.ObjectEmpty())))
                p.add("{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}");
            else {
                json(p, params);
                if (v15 && params.IsObject() && !params.HasMember("additionalProperties") && !p.bad) {
                    --p.n;
                    p.add(", \"additionalProperties\": false}");
                }
            }
            p.add("}");
        }
        // Glimmer 1.5's ATEM few-shot examples are part of the tool prompt.
        if (v15)
            p.add(R"atem(

Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name="example_tool_name_1.example_function_name_1">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name="example_tool_name_2.example_function_name_2">
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
<atem:parameter name="example_parameter_3">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.)atem");
    }
    if (v15) {
        addStrength();
        p.add("\n\n");
        if (!g15::renderRecipients(p, tools, hasTools))
            return false;
        p.add("<|eot|>");
    } else {
        p.add("\n\n# Valid recipients: \"self\"");
        for (int i = 0; i < count; i++) {
            p.add(", \"");
            p.add(groups[i]);
            p.add(".*\"");
        }
        p.add(", \"user\".<|eot|>");
    }
    for (unsigned i = first; i < messages.Size(); i++) {
        auto &msg = messages[i];
        auto role = get(msg, "role");
        if (role == "user" || role == "system" || role == "developer") {
            p.add("<|start|>");
            p.add(role);
            p.add("<|message|>");
            if (!content(p, field(msg, "content"), media))
                return false;
            p.add("<|eot|>");
        } else if (role == "assistant") {
            auto reasoning = get(msg, "reasoning_content");
            if (reasoning.empty())
                reasoning = get(msg, "reasoning");
            if (!reasoning.empty()) {
                p.add("<|start|>assistant to=self<|message|>");
                chatText(p, reasoning);
                p.add("<|eom|>");
            }
            auto &calls = field(msg, "tool_calls");
            auto &bodyField = field(msg, "content");
            bool hasBody = bodyField.IsString() ? !get(msg, "content").empty()
                                                : bodyField.IsArray() && bodyField.Size() > 0;
            if (!bodyField.IsNull() && !bodyField.IsString() && !bodyField.IsArray())
                return false;
            if (calls.IsArray() && !calls.Empty()) {
                if (v15 && hasBody) {
                    p.add("<|start|>assistant to=commentary<|message|>");
                    if (!content(p, bodyField, nullptr))
                        return false;
                    p.add("<|eom|>");
                }
                int idx = 0;
                for (auto &call : calls.GetArray()) {
                    auto &f = field(call, "function");
                    auto name = get(f, "name");
                    if (!validToolName(name))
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
                            chatText(p, str(it->value));
                        else if (v15)
                            g15::jsonJinjaSorted(p, it->value);
                        else
                            json(p, it->value);
                        p.add("</atem:parameter>\n");
                    }
                    p.add("</atem:invoke>\n</atem:function_calls>");
                    bool last = ++idx == int(calls.Size());
                    bool more = i + 1 < messages.Size() && get(messages[i + 1], "role") == "assistant";
                    p.add(last && !(v15 && more) ? "<|eot|>" : "<|eom|>");
                }
            } else {
                if (v15 && !reasoning.empty() && bodyField.IsNull())
                    continue;
                if (v15) {
                    View recipient = get(msg, "recipient");
                    if (recipient.empty())
                        recipient = "user";
                    if (!validToolName(recipient))
                        return false;
                    bool endTurn = recipient != "self" && recipient != "commentary";
                    if (field(msg, "end_turn").IsBool())
                        endTurn = field(msg, "end_turn").GetBool();
                    p.add("<|start|>assistant to=");
                    p.add(recipient);
                    p.add("<|message|>");
                    if (hasBody && !content(p, bodyField, nullptr))
                        return false;
                    p.add(endTurn ? "<|eot|>" : "<|eom|>");
                } else {
                    p.add("<|start|>assistant to=user<|message|>");
                    if (!content(p, bodyField))
                        return false;
                    p.add("<|eot|>");
                }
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
            if (!validToolName(name))
                return false;
            p.add("<|start|>tool ");
            p.add(name);
            p.add("<|message|><tool_output name=\"");
            p.add(name);
            p.add("\">\n");
            if (!content(p, field(msg, "content"), v15 ? media : nullptr))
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

// Slots and tool indices are reused. Give each response and tool invocation
// a process-wide sequence number, seeded once so restarts use a new range.
inline uint64_t nextResponseId() {
    static std::atomic<uint64_t> id{uint64_t(std::chrono::system_clock::now().time_since_epoch().count())};
    return id.fetch_add(1, std::memory_order_relaxed);
}
inline void appendToolCallId(Buffer &dest) {
    static constexpr char hex[] = "0123456789abcdef";
    uint64_t id = nextResponseId();
    char text[] = "chatcmpl-tool-0000000000000000";
    for (int i = 0; i < 16; ++i, id >>= 4)
        text[sizeof(text) - 2 - i] = hex[id & 15];
    dest.quoted(text);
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
        dest.add("\"id\":");
        appendToolCallId(dest);
        dest.add(",\"type\":\"function\",\"function\":{\"name\":");
        dest.quoted(name);
        dest.add(",\"arguments\":");
        dest.quoted(args.view());
        dest.add("}}");
        count++;
        at = end;
    }
    return count > 0 && !args.bad && !dest.bad;
}
} // namespace fastmuse::http
