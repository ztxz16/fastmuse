#pragma once
#include "draft_logits.h"
#include <rapidjson/document.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>

namespace fastmuse::meta {
// Model files and launch requests are read before warmup. HTTP uses the same
// parser with a fixed arena and separate request limits in request.h.
using Value = rapidjson::Value;
constexpr size_t MaxBytes = 64u << 20;

inline rapidjson::Document parse(std::string_view s) {
    rapidjson::Document doc;
    // Checkpoint constants such as output_multiplier are validated as doubles.
    doc.Parse<rapidjson::kParseFullPrecisionFlag | rapidjson::kParseValidateEncodingFlag |
              rapidjson::kParseIterativeFlag>(s.data(), s.size());
    if (doc.HasParseError() || !doc.IsObject() || s.find('\0') != s.npos)
        throw std::invalid_argument("Invalid JSON metadata");
    return doc;
}

inline std::string read(std::istream &in, size_t size) {
    if (!size || size > MaxBytes)
        throw std::invalid_argument("Invalid metadata size");
    std::string buf(size, '\0');
    if (!in.read(buf.data(), size))
        throw std::invalid_argument("Truncated metadata");
    return buf;
}

inline rapidjson::Document load(const std::filesystem::path &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::invalid_argument("Cannot open " + path.string());
    return parse(read(in, std::filesystem::file_size(path)));
}

inline const Value &field(const Value &obj, const char *key) {
    if (obj.IsObject()) {
        auto it = obj.FindMember(key);
        if (it != obj.MemberEnd())
            return it->value;
    }
    throw std::invalid_argument(std::string("Missing metadata field ") + key);
}

inline Value::ConstArray array(const Value &v) {
    if (!v.IsArray())
        throw std::invalid_argument("Expected metadata array");
    return v.GetArray();
}

inline std::string_view text(const Value &v) {
    if (!v.IsString())
        throw std::invalid_argument("Expected metadata string");
    return {v.GetString(), v.GetStringLength()};
}

inline int integer(const Value &v) {
    if (!v.IsInt())
        throw std::invalid_argument("Expected metadata integer");
    return v.GetInt();
}

// Offsets in a safetensors header are relative to the end of that header.
struct Span {
    size_t offset, size;
};
inline Span tensorSpan(const Value &v, size_t available) {
    const auto a = array(field(v, "data_offsets"));
    if (a.Size() != 2 || !a[0].IsUint64() || !a[1].IsUint64() || a[0].GetUint64() >= a[1].GetUint64() ||
        a[1].GetUint64() > available)
        throw std::invalid_argument("Invalid tensor offsets");
    return {a[0].GetUint64(), a[1].GetUint64() - a[0].GetUint64()};
}

enum class Format { BF16, FP8, W8A8, NVFP4, FractionalQ4 };
Format modelFormat(const Value &quant, bool draft);
int contextLimit(double declared);
std::map<std::string, std::string> shardIndex(const Value &manifest);
bool isW8A8(const Value &quant);
DraftLogits draftLogits(const Value &config);

// Validate the same checkpoint contract for direct loads and FastLLM Hub plans.
int validateConfig(const std::filesystem::path &dir, bool draft, Format *format = nullptr,
                   DraftLogits *logits = nullptr);
} // namespace fastmuse::meta
