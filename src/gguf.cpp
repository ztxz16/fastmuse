#include "gguf.h"
#include "layout.h"
#include "metadata.h"
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fastllm_runtime/file.h>
#include <set>
#include <stdexcept>

namespace fastmuse::gguf {
namespace {
void check(bool ok, const char *msg) {
    if (!ok)
        throw std::invalid_argument(msg);
}
constexpr size_t HeaderLimit = 64u << 20;
struct Cursor {
    int fd;
    size_t bytes, pos = 0, start = 0, end = 0;
    char buffer[65536];
    void take(void *dst, size_t n) {
        check(n <= std::min(bytes, HeaderLimit) - pos, "Truncated or oversized GGUF header");
        if (!dst) {
            pos += n;
            return;
        }
        auto *p = static_cast<char *>(dst);
        while (n) {
            if (pos >= end) {
                std::ptrdiff_t got;
                do {
                    got = flrt::io::readAt(fd, buffer, std::min(sizeof(buffer), bytes - pos), pos);
                } while (got < 0 && errno == EINTR);
                check(got > 0, "Cannot read GGUF header");
                start = pos;
                end = start + got;
            }
            size_t count = std::min(n, end - pos);
            memcpy(p, buffer + (pos - start), count);
            pos += count;
            p += count;
            n -= count;
        }
    }
    template <class T> T get() {
        T value;
        take(&value, sizeof(T));
        return value;
    }
    std::string text(size_t max = 1 << 20) {
        auto n = get<uint64_t>();
        check(n <= max, "Invalid GGUF string length");
        std::string s(n, 0);
        take(s.data(), n);
        return s;
    }
    double number(uint32_t type) {
        switch (type) {
        case 0:
            return get<uint8_t>();
        case 1:
            return get<int8_t>();
        case 2:
            return get<uint16_t>();
        case 3:
            return get<int16_t>();
        case 4:
            return get<uint32_t>();
        case 5:
            return get<int32_t>();
        case 6:
            return get<float>();
        case 7: {
            auto b = get<uint8_t>();
            check(b <= 1, "Invalid GGUF bool");
            return b;
        }
        case 10:
            return get<uint64_t>();
        case 11:
            return get<int64_t>();
        case 12:
            return get<double>();
        default:
            throw std::invalid_argument("Invalid GGUF scalar type");
        }
    }
};
std::string shard(const fs::path &file, int index, int total) {
    char suffix[40];
    snprintf(suffix, sizeof(suffix), "-%05d-of-%05d.gguf", index, total);
    auto s = file.string();
    check(s.size() >= strlen(suffix), "Invalid GGUF shard path");
    return s.substr(0, s.size() - strlen(suffix)) + suffix;
}
// Only a numeric suffix denotes a shard. Model names can contain "-of-".
bool continuation(std::string_view name) {
    constexpr std::string_view suffix = "-00001-of-00000.gguf";
    if (name.size() < suffix.size())
        return false;
    auto tail = name.substr(name.size() - suffix.size());
    auto digits = [](std::string_view s) { return s.find_first_not_of("0123456789") == s.npos; };
    return tail[0] == '-' && tail.substr(6, 4) == "-of-" && digits(tail.substr(1, 5)) &&
           digits(tail.substr(10, 5)) && tail.substr(1, 5) != "00001";
}
} // namespace
File::File(const fs::path &path) {
    fd = flrt::io::openRead(path.string());
    if (fd < 0)
        throw std::runtime_error("Cannot open " + path.string());
}
File::~File() {
    flrt::io::closeRead(fd);
}
int validateGGUF(const Reader &r, bool draft, bool verifyNorms) {
    const auto &strings = r.strings;
    const auto &numbers = r.numbers;
    const auto &arrays = r.arrays;
    std::string arch = draft ? "dflash" : "muse-glimmer";
    check(strings.at("general.architecture") == arch, "Wrong GGUF architecture");
    auto get = [&](std::string key) { return numbers.at(arch + "." + key); };
    int context = meta::contextLimit(get("context_length"));
    check(get("embedding_length") == H && get("block_count") == (draft ? DraftLayers : L) &&
                get("feed_forward_length") == F && get("attention.head_count") == Q / D &&
                get("attention.head_count_kv") == (draft ? DraftKV : KV) / D &&
                get("attention.key_length") == D && get("attention.value_length") == D &&
                get("attention.sliding_window") == Window && get("rope.freq_base") == 500000 &&
                get("attention.layer_norm_rms_epsilon") == 1e-5f &&
                numbers.at("tokenizer.ggml.bos_token_id") == 200000 &&
                numbers.at("tokenizer.ggml.eos_token_id") == 200001,
            "Unsupported GGUF model configuration");
    auto &pattern = arrays.at(arch + ".attention.sliding_window_pattern");
    check(pattern.size() == (draft ? DraftLayers : L), "Wrong GGUF sliding window count");
    for (int i = 0; i < int(pattern.size()); ++i)
        check(pattern[i] == (draft || localLayer(i)), "Wrong sliding window pattern");
    if (draft) {
        check(get("block_size") == 16 && numbers.at("tokenizer.ggml.mask_token_id") == Mask &&
                    arrays.at("dflash.target_layers") == std::vector<int64_t>{2, 14, 26, 38, 50},
                "Expected Muse Glimmer assistant GGUF");
        if (numbers.count("dflash.conv_kernel_size") || numbers.count("dflash.selector_rank") ||
            r.tensors.count("selector_hidden.weight") || r.tensors.count("blk.0.attn_conv_base"))
            check(get("conv_kernel_size") == 2 && get("conv_group_size") == 16 &&
                        get("selector_rank") == Rank && get("selector_top_k") == 16,
                    "Unsupported DFlash2 convolution or selector");
    } else {
        check(get("final_logit_softcapping") == 20 && get("logit_scale") == 0.19611613513818404f,
                "Unsupported GGUF logits");
        if (!verifyNorms) return context;
        // Muse folds the four norm offsets, and stores the fixed Q/K factors as vectors.
        for (int i = 0; i < L; ++i)
            for (bool q : {false, true}) {
                auto &t = r.tensor(
                    "blk." + std::to_string(i) + (q ? ".attn_q_norm.weight" : ".attn_k_norm.weight"), {D});
                float a[D];
                check(t.type == gguf::F32 && flrt::io::readExact(t.fd, a, sizeof(a), t.offset) &&
                            std::all_of(a, a + D, [q](float v) { return v == (q ? 3.87f : 1.f); }),
                        "Unsupported GGUF Q/K norm");
            }
    }
    return context;
}

bool modelFile(const fs::path &path) {
    if (!fs::is_directory(path))
        return path.extension() == ".gguf";
    if (fs::exists(path / "config.json") || fs::exists(path / "tokenizer.json"))
        return false;
    for (auto &e : fs::directory_iterator(path))
        if (e.path().extension() == ".gguf" && e.is_regular_file())
            return true;
    return false;
}
fs::path resolve(const fs::path &p, std::string_view prefix) {
    if (!fs::is_directory(p))
        return p;
    fs::path match;
    for (auto &e : fs::directory_iterator(p)) {
        auto f = e.path();
        auto name = f.filename().string();
        if (f.extension() != ".gguf" || !e.is_regular_file() || continuation(name))
            continue;
        if (prefix.empty() ? (name.starts_with("mmproj") || name.starts_with("dflash"))
                           : !name.starts_with(prefix))
            continue;
        check(match.empty(), "Multiple GGUF files, specify the exact filename");
        match = f;
    }
    check(!match.empty(), "No matching GGUF file");
    return match;
}
Reader::Reader(const fs::path &p, bool vocabulary) {
    read(p, vocabulary, 0);
    if (numbers.count("split.count")) {
        double count = numbers.at("split.count");
        check(count >= 1 && count <= 1024 && count == int(count), "Invalid GGUF shard count");
        if (count > 1) {
            check(shard(p, 1, int(count)) == p.string(), "Expected first GGUF shard");
            if (!vocabulary)
                for (int i = 1; i < int(count); i++)
                    read(shard(p, i + 1, int(count)), false, i);
        }
    }
    if (!vocabulary && numbers.count("split.tensors.count"))
        check(double(tensors.size()) == numbers.at("split.tensors.count"), "Incomplete GGUF tensor list");
}
void Reader::read(const fs::path &path, bool vocabulary, int part) {
    int fd = files.emplace_back(std::make_unique<File>(path))->fd;
    const auto bytes = flrt::io::fileBytes(fd);
    check(bytes >= 24 && fs::is_regular_file(path), "Invalid GGUF file");
    Cursor c{fd, size_t(bytes)};
    check(c.get<uint32_t>() == 0x46554747, "Expected GGUF");
    auto version = c.get<uint32_t>();
    check(version == 2 || version == 3, "Expected GGUF v2 or v3");
    auto nt = c.get<uint64_t>(), nk = c.get<uint64_t>();
    check(nt <= 65536 && nk <= 65536 && tensors.size() + nt <= 65536, "Invalid GGUF counts");
    size_t alignment = 32;
    int index = -1, total = 0;
    std::set<std::string> keys;
    for (uint64_t i = 0; i < nk; i++) {
        auto key = c.text(1024);
        check(!key.empty() && keys.insert(key).second, "Duplicate or empty GGUF metadata key");
        auto type = c.get<uint32_t>();
        if (type == 8) {
            auto val = c.text(8u << 20);
            if (!part)
                strings.emplace(key, std::move(val));
        } else if (type == 9) {
            auto item = c.get<uint32_t>();
            auto length = c.get<uint64_t>();
            check(length <= 4194304 && item <= 12 && item != 9, "Invalid GGUF array");
            if (item == 8) {
                auto *dest = key == "tokenizer.ggml.tokens"   ? &tokens
                             : key == "tokenizer.ggml.merges" ? &merges
                                                              : nullptr;
                if (vocabulary && dest) {
                    check(length <= 1000000 && dest->empty(), "Invalid GGUF vocabulary");
                    dest->reserve(length);
                    for (uint64_t j = 0; j < length; j++)
                        dest->push_back(c.text());
                } else {
                    for (uint64_t j = 0; j < length; j++)
                        c.take(nullptr, c.get<uint64_t>());
                }
            } else if (!part && length <= 1024 && item != 6 && item != 12 && item != 10 && item != 11) {
                // Retain small integer and boolean metadata arrays without decoding large token tables.
                auto &a = arrays[key];
                for (uint64_t j = 0; j < length; j++) {
                    double v = c.number(item);
                    check(v >= INT32_MIN && v <= UINT32_MAX, "Invalid GGUF integer");
                    a.push_back(int64_t(v));
                }
            } else {
                constexpr int size[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
                c.take(nullptr, size[item] * length);
            }
        } else {
            double v = c.number(type);
            if (!part)
                numbers.emplace(key, v);
            if (key == "general.alignment") {
                check(v >= 1 && v <= 65536 && int(v) == v && !(int(v) & (int(v) - 1)),
                      "Invalid GGUF alignment");
                alignment = size_t(v);
            }
            if (key == "split.no" || key == "split.count") {
                check(v >= 0 && v <= 1024 && int(v) == v, "Invalid GGUF split");
                (key == "split.no" ? index : total) = int(v);
            }
        }
    }
    if (part || total > 1 || index >= 0)
        check(index == part && total > 0 && total == numbers.at("split.count"), "Mismatched GGUF shards");
    std::vector<Tensor *> sorted;
    for (uint64_t i = 0; i < nt; i++) {
        auto name = c.text(1024);
        auto dims = c.get<uint32_t>();
        check(dims > 0 && dims <= 4 && !name.empty(), "Invalid GGUF tensor");
        std::vector<int> shape(dims);
        size_t elements = 1;
        for (int j = int(dims) - 1; j >= 0; j--) {
            uint64_t d = c.get<uint64_t>();
            check(d > 0 && d <= INT32_MAX && elements <= (1ull << 40) / d, "Invalid GGUF shape");
            elements *= d;
            shape[j] = int(d);
        }
        // Some writers pad GGML tensors to four dimensions. Only remove
        // outer singleton axes, preserving the innermost quantization width.
        while (shape.size() > 1 && shape.front() == 1)
            shape.erase(shape.begin());
        auto type = Type(c.get<uint32_t>());
        size_t stride = rowBytes(type, shape.back());
        if (!stride)
            throw std::invalid_argument("Unsupported or misaligned GGUF type " + std::to_string(type) +
                                        " for " + name);
        size_t bytes = elements / shape.back() * stride;
        auto off = c.get<uint64_t>();
        check(off % alignment == 0, "Misaligned GGUF tensor");
        auto [it, added] = tensors.emplace(name, Tensor{fd, off, bytes, type, std::move(shape)});
        check(added, "Duplicate GGUF tensor name");
        sorted.push_back(&it->second);
    }
    std::sort(sorted.begin(), sorted.end(), [](auto a, auto b) { return a->offset < b->offset; });
    size_t base = (c.pos + alignment - 1) & ~(alignment - 1), end = 0;
    check(base <= c.bytes, "Truncated GGUF header");
    for (auto *t : sorted) {
        check(t->offset >= end && t->offset <= c.bytes - base && t->bytes <= c.bytes - base - t->offset,
              "Overlapping or truncated GGUF tensor");
        end = t->offset + t->bytes;
        t->offset += base;
    }
}
const Tensor &Reader::tensor(const std::string &name, std::vector<int> shape) const {
    auto it = tensors.find(name);
    if (it == tensors.end() || shape != it->second.shape)
        throw std::invalid_argument("Missing or incompatible GGUF tensor: " + name);
    return it->second;
}
} // namespace fastmuse::gguf
