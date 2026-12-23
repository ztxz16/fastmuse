#pragma once
#include <rapidjson/document.h>
#include <charconv>
#include <string_view>
#include <cstring>
#include <memory>

namespace fastmuse::http {
using View = std::string_view;
constexpr size_t MiB = 1u << 20;
struct Buffer {
    std::unique_ptr<char[]> p;
    size_t cap = 0, n = 0;
    bool bad = false;
    void allocate(size_t size) {
        p.reset(new char[size + 1]);
        cap = size;
        clear();
    }
    void clear() {
        n = 0;
        bad = false;
        p[0] = 0;
    }
    View view() const { return {p.get(), n}; }
    void add(View s) {
        if (bad || s.size() > cap - n) {
            bad = true;
            return;
        }
        if (!s.empty())
            memcpy(p.get() + n, s.data(), s.size());
        n += s.size();
        p[n] = 0;
    }
    void num(int64_t i) {
        char b[32];
        auto r = std::to_chars(b, b + 32, i);
        add({b, size_t(r.ptr - b)});
    }
    void quoted(View s) {
        add("\"");
        const char hex[] = "0123456789abcdef";
        for (unsigned char c : s) {
            if (c < 32) {
                char u[6] = {'\\', 'u', '0', '0', hex[c >> 4], hex[c & 15]};
                add({u, 6});
            } else {
                if (c == '\\' || c == '"')
                    add("\\");
                add({(const char *)&c, 1});
            }
        }
        add("\"");
    }
};
struct Arena {
    static constexpr bool kNeedFree = false;
    char *base = nullptr;
    size_t used = 0, cap = 0;
    void *Malloc(size_t n) {
        size_t size = (n + 15) & ~size_t(15);
        if (size > cap - used)
            std::abort(); // parse bounds checked before entering RapidJSON
        auto p = base + used;
        used += size;
        return p;
    }
    void *Realloc(void *old, size_t n, size_t wanted) {
        if (!wanted)
            return nullptr;
        if (n >= wanted)
            return old;
        auto p = Malloc(wanted);
        if (old)
            std::memcpy(p, old, n);
        return p;
    }
    static void Free(void *) {}
};
using Doc = rapidjson::GenericDocument<rapidjson::UTF8<>, Arena, Arena>;
using Json = rapidjson::GenericValue<rapidjson::UTF8<>, Arena>;
const Json empty;
// Cap structural complexity independently of string length. Parsing is
// in-place. Image bytes and prompt text never have to fit on a JSON stack.
inline bool bounded(View s) {
    bool inside = false, escape = false;
    int level = 0, items = 0;
    for (char c : s) {
        if (!c)
            return false;
        if (inside) {
            if (escape)
                escape = false;
            else if (c == '\\')
                escape = true;
            else if (c == '"')
                inside = false;
        } else if (c == '"')
            inside = true;
        else if (c == '{' || c == '[') {
            if (++level > 64)
                return false;
            ++items;
        } else if (c == '}' || c == ']') {
            if (--level < 0)
                return false;
        } else if (c == ',' || c == ':')
            ++items;
    }
    return level == 0 && items < 24000 && !inside;
}
inline bool parse(Doc &d, char *src, size_t len) {
    if (!bounded({src, len}))
        return false;
    d.ParseInsitu<rapidjson::kParseValidateEncodingFlag>(src);
    return !d.HasParseError();
}
inline const Json &field(const Json &j, const char *key) {
    if (!j.IsObject())
        return empty;
    auto at = j.FindMember(key);
    return at == j.MemberEnd() ? empty : at->value;
}
inline View str(const Json &j) {
    return j.IsString() ? View(j.GetString(), j.GetStringLength()) : View{};
}
inline View get(const Json &j, const char *k) {
    return str(field(j, k));
}
inline bool flag(const Json &j, const char *k, bool def = false) {
    auto &v = field(j, k);
    return v.IsBool() ? v.GetBool() : def;
}
inline int integer(const Json &j, const char *k, int def) {
    auto &v = field(j, k);
    return v.IsNull() ? def : v.IsInt() ? v.GetInt() : -1;
}
inline float real(const Json &j, const char *k, float def) {
    auto &v = field(j, k);
    return v.IsNull() ? def : v.IsNumber() ? float(v.GetDouble()) : -1.f;
}
inline void json(Buffer &out, const Json &j) {
    if (j.IsString())
        out.quoted(str(j));
    else if (j.IsObject()) {
        out.add("{");
        for (auto i = j.MemberBegin(); i != j.MemberEnd(); ++i) {
            if (i != j.MemberBegin())
                out.add(", ");
            out.quoted(str(i->name));
            out.add(": ");
            json(out, i->value);
        }
        out.add("}");
    } else if (j.IsArray()) {
        out.add("[");
        for (auto i = j.Begin(); i != j.End(); ++i) {
            if (i != j.Begin())
                out.add(", ");
            json(out, *i);
        }
        out.add("]");
    } else if (j.IsBool())
        out.add(j.GetBool() ? "true" : "false");
    else if (j.IsInt64())
        out.num(j.GetInt64());
    else if (j.IsNumber()) {
        char tmp[64];
        auto r = std::to_chars(tmp, tmp + 64, j.GetDouble());
        out.add({tmp, size_t(r.ptr - tmp)});
    } else
        out.add("null");
}
} // namespace fastmuse::http
