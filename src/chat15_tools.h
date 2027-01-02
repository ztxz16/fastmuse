#pragma once
#include "media.h"

namespace fastmuse::http::g15 {
inline bool validToolName(View name) {
    return !name.empty() && name.find_first_of(" \"<>\n\r\t") == View::npos;
}
inline bool isNamespaceTool(const Json &t) {
    return get(t, "type") == "namespace";
}
inline const Json &toolFunction(const Json &t) {
    return field(t, "function");
}
inline View joinDotted(char *dst, size_t cap, View a, View b) {
    size_t len = a.size() + 1 + b.size();
    if (len >= cap)
        return {};
    std::memcpy(dst, a.data(), a.size());
    dst[a.size()] = '.';
    std::memcpy(dst + a.size() + 1, b.data(), b.size());
    dst[len] = 0;
    return View(dst, len);
}
inline void quotedJinjaJson(Buffer &out, View s) {
    constexpr char hex[] = "0123456789abcdef";
    auto u4 = [&](uint32_t v) {
        char b[6] = {'\\', 'u', hex[(v >> 12) & 0xf], hex[(v >> 8) & 0xf], hex[(v >> 4) & 0xf], hex[v & 0xf]};
        out.add({b, 6});
    };
    out.add("\"");
    for (size_t i = 0; i < s.size();) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == '"')
            out.add("\\\""), ++i;
        else if (c == '\\')
            out.add("\\\\"), ++i;
        else if (c == '\b')
            out.add("\\b"), ++i;
        else if (c == '\f')
            out.add("\\f"), ++i;
        else if (c == '\n')
            out.add("\\n"), ++i;
        else if (c == '\r')
            out.add("\\r"), ++i;
        else if (c == '\t')
            out.add("\\t"), ++i;
        else if (c < 0x20) {
            u4(c);
            ++i;
        } else if (c == '<') {
            u4(0x3c);
            ++i;
        } else if (c == '>') {
            u4(0x3e);
            ++i;
        } else if (c == '&') {
            u4(0x26);
            ++i;
        } else if (c == '\'') {
            u4(0x27);
            ++i;
        } else if (c < 0x80) {
            out.add({s.data() + i, 1});
            ++i;
        } else {
            uint32_t cp = 0;
            size_t len = 1;
            if ((c & 0xe0) == 0xc0)
                cp = c & 0x1f, len = 2;
            else if ((c & 0xf0) == 0xe0)
                cp = c & 0x0f, len = 3;
            else if ((c & 0xf8) == 0xf0)
                cp = c & 0x07, len = 4;
            else {
                ++i;
                continue;
            }
            if (i + len > s.size()) {
                ++i;
                continue;
            }
            bool ok = true;
            for (size_t k = 1; k < len; ++k) {
                unsigned char cc = static_cast<unsigned char>(s[i + k]);
                if ((cc & 0xc0) != 0x80)
                    ok = false;
                cp = (cp << 6) | (cc & 0x3f);
            }
            if (!ok) {
                ++i;
                continue;
            }
            i += len;
            if (cp <= 0xffff)
                u4(cp);
            else {
                cp -= 0x10000;
                u4(0xd800 + (cp >> 10));
                u4(0xdc00 + (cp & 0x3ff));
            }
        }
    }
    out.add("\"");
}
inline bool viewLess(View a, View b) {
    size_t m = a.size() < b.size() ? a.size() : b.size();
    int c = std::memcmp(a.data(), b.data(), m);
    return c < 0 || (c == 0 && a.size() < b.size());
}
struct JsonPair {
    View k;
    const Json *v;
};
inline void jsonJinjaSorted(Buffer &out, const Json &j);
inline void jsonJinjaMembers(Buffer &out, const Json &j) {
    size_t n = j.MemberCount();
    if (!n)
        return;
    JsonPair *arr = static_cast<JsonPair *>(__builtin_alloca(n * sizeof(JsonPair)));
    size_t idx = 0;
    for (auto it = j.MemberBegin(); it != j.MemberEnd(); ++it, ++idx) {
        arr[idx].k = str(it->name);
        arr[idx].v = &it->value;
    }
    for (size_t i = 1; i < n; ++i) {
        JsonPair cur = arr[i];
        size_t k = i;
        while (k > 0 && viewLess(cur.k, arr[k - 1].k)) {
            arr[k] = arr[k - 1];
            --k;
        }
        arr[k] = cur;
    }
    for (size_t i = 0; i < n; ++i) {
        if (i)
            out.add(", ");
        quotedJinjaJson(out, arr[i].k);
        out.add(": ");
        jsonJinjaSorted(out, *arr[i].v);
    }
}
inline void jsonJinjaSorted(Buffer &out, const Json &j) {
    if (j.IsString()) {
        quotedJinjaJson(out, str(j));
    } else if (j.IsObject()) {
        out.add("{");
        jsonJinjaMembers(out, j);
        out.add("}");
    } else if (j.IsArray()) {
        out.add("[");
        for (auto i = j.Begin(); i != j.End(); ++i) {
            if (i != j.Begin())
                out.add(", ");
            jsonJinjaSorted(out, *i);
        }
        out.add("]");
    } else {
        json(out, j);
    }
}
inline void paramSchema(Buffer &p, const Json &params) {
    if (params.IsNull() || (params.IsObject() && params.MemberCount() == 0)) {
        p.add("{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}");
        return;
    }
    if (!params.IsObject()) {
        jsonJinjaSorted(p, params);
        return;
    }
    if (params.FindMember("additionalProperties") != params.MemberEnd()) {
        jsonJinjaSorted(p, params);
        return;
    }
    p.add("{");
    jsonJinjaMembers(p, params);
    p.add(", \"additionalProperties\": false}");
}
inline void fnLine(Buffer &p, View name, const Json &fn) {
    p.add("\n{\"name\": ");
    quotedJinjaJson(p, name);
    p.add(", \"description\": ");
    quotedJinjaJson(p, get(fn, "description"));
    p.add(", \"parameters\": ");
    paramSchema(p, field(fn, "parameters"));
    p.add("}");
}
inline bool renderToolDefs(Buffer &p, const Json &tools) {
    p.add("In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
          "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
          "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n"
          "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n"
          "</atem:invoke>\n</atem:function_calls>\n\n"
          "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
          "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed "
          "with regular expressions.\n"
          "Here are the functions available in JSONSchema format:\n"
          "// Tool metadata");
    bool hasLoose = false;
    for (const auto &t : tools.GetArray()) {
        if (isNamespaceTool(t)) {
            auto nsName = get(t, "name");
            if (!validToolName(nsName))
                return false;
            p.add("\n{\"name\": ");
            quotedJinjaJson(p, nsName);
            p.add(", \"description\": ");
            quotedJinjaJson(p, get(t, "description"));
            p.add("}");
        } else {
            auto &fn = toolFunction(t);
            if (!validToolName(get(fn, "name")))
                return false;
            if (!hasLoose) {
                p.add("\n{\"name\": \"\", \"description\": \"\"}");
                hasLoose = true;
            }
        }
    }
    p.add("\n// Function schemas");
    char fullBuf[512];
    for (const auto &t : tools.GetArray()) {
        if (isNamespaceTool(t)) {
            const auto &ms = field(t, "tools");
            if (!ms.IsArray())
                return false;
            for (const auto &m : ms.GetArray()) {
                const auto &fn = field(m, "function").IsObject() ? field(m, "function") : m;
                auto mn = get(fn, "name");
                auto full = joinDotted(fullBuf, sizeof(fullBuf), get(t, "name"), mn);
                if (!validToolName(mn) || full.empty())
                    return false;
                fnLine(p, full, fn);
            }
        } else {
            const auto &fn = toolFunction(t);
            fnLine(p, get(fn, "name"), fn);
        }
    }
    p.add("\n\n"
          "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n"
          "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
          "to=example_tool_name_1.example_function_name_1\n\n"
          "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
          "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
          "</atem:invoke>\n</atem:function_calls>\n\n"
          "to=example_tool_name_2.example_function_name_2\n\n"
          "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
          "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n"
          "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
          "</atem:invoke>\n</atem:function_calls>\n\n"
          "Tool Use Constraints:\n"
          "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
    return !p.bad;
}
inline bool renderRecipients(Buffer &p, const Json &tools, bool hasTools) {
    p.add("Use the appropriate recipient for each message:\n\n"
          "- \"self\": private reasoning and tool planning.\n"
          "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");

    char keys[64][256];
    int order[64];
    int nkeys = 0;
    bool hasLoose = false;
    View firstLoose;
    if (hasTools) {
        for (const auto &t : tools.GetArray()) {
            if (isNamespaceTool(t)) {
                auto nsName = get(t, "name");
                if (!validToolName(nsName) || nkeys >= 64)
                    return false;
                char fullBuf[512];
                auto dotted = joinDotted(fullBuf, sizeof(fullBuf), nsName, "*");
                if (dotted.empty())
                    return false;
                bool seen = false;
                for (int i = 0; i < nkeys; ++i)
                    if (std::strcmp(keys[i], dotted.data()) == 0) {
                        seen = true;
                        break;
                    }
                if (!seen) {
                    if (dotted.size() >= sizeof(keys[0]))
                        return false;
                    std::memcpy(keys[nkeys], dotted.data(), dotted.size() + 1);
                    ++nkeys;
                }
            } else {
                if (!hasLoose) {
                    firstLoose = get(toolFunction(t), "name");
                    hasLoose = true;
                }
            }
        }
        if (hasLoose) {
            if (firstLoose.size() + 24 >= sizeof(keys[0]) || nkeys >= 64)
                return false;
            int len = std::snprintf(keys[nkeys], sizeof(keys[0]), "[func_name] (e.g., %.*s)", int(firstLoose.size()), firstLoose.data());
            if (len < 0 || size_t(len) >= sizeof(keys[0]))
                return false;
            ++nkeys;
        }
        for (int i = 0; i < nkeys; ++i)
            order[i] = i;
        for (int i = 1; i < nkeys; ++i) {
            int cur = order[i], j = i - 1;
            while (j >= 0 && std::strcmp(keys[order[j]], keys[cur]) > 0) {
                order[j + 1] = order[j];
                --j;
            }
            order[j + 1] = cur;
        }
        p.add("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    p.add("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: \"self\", \"commentary\"");
    for (int i = 0; i < nkeys; ++i) {
        p.add(", \"");
        p.add(keys[order[i]]);
        p.add("\"");
    }
    p.add(", \"user\".");
    return !p.bad;
}
} // namespace fastmuse::http::g15
