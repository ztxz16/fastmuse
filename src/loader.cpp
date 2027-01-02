#include <fastllm_runtime/placement.h>
#include "core.h"
#include "metadata.h"
#include "gguf.h"
#include <algorithm>
#include <fastllm_runtime/file.h>
#include <cstring>
#include <map>
#include <deque>
#ifdef GetObject
#undef GetObject // Windows GDI macro conflicts with rapidjson::Value::GetObject.
#endif

namespace fastmuse {
namespace {
constexpr size_t WindowBytes = 8u << 20;
struct File {
    int fd = -1;
    size_t bytes = 0, header = 0;
    ~File() {
        if (fd >= 0)
            flrt::io::closeRead(fd);
    }
};
using flrt::io::readExact;
void validateVisionGGUF(const gguf::Reader &r) {
    const auto &strings = r.strings;
    const auto &numbers = r.numbers;
    require(strings.at("general.architecture") == "clip" &&
                (strings.at("clip.vision.projector_type") == "muse-glimmer" ||
                 strings.at("clip.vision.projector_type") == "muse-glimmer-1.5") &&
                numbers.at("clip.vision.block_count") == VisionDepth &&
                numbers.at("clip.vision.patch_size") == 14 &&
                numbers.at("clip.vision.attention.head_count") == 16 &&
                numbers.at("clip.vision.embedding_length") == VisionWidth &&
                numbers.at("clip.vision.feed_forward_length") == VisionMLP &&
                numbers.at("clip.vision.projection_dim") == H &&
                numbers.at("clip.vision.spatial_merge_size") == 2,
            "Wrong GGUF vision projector");
}
struct Tensor {
    File *file;
    size_t offset, size;
    std::string dtype;
    std::vector<int> shape;
};
struct Job {
    int fd;
    size_t offset, bytes;
    char *dst;
    bool expand, bias;
    int rank;
    int cols = 0, rope = 0;
    gguf::Type type = gguf::BF16;
    GGLayout layout = GGLayout::None;
    int outCols = 0;
    int scaleFd = -1;
    size_t scaleOffset = 0;
    int offsetFd = -1;
    size_t zeroOffset = 0;
    bool draftFq = false;
};
struct Import {
    using Part = std::pair<std::string, int>;
    std::map<std::string, Tensor> entries;
    std::vector<Job> jobs;
    Allocation &arena;
    Allocation *peer;
    bool w8a8 = false, hostDraft = false;
    GGWeights &gg;
    Device &primary;
    Device *other;
    std::deque<File> shards;
    const GGFiles &files;
    Import(Allocation &a, Allocation &b, Device &d, const GGFiles &f)
        : arena(a), peer(d.peer ? &b : nullptr), gg(d.gg), primary(d), other(d.peer), files(f) {}
    void open(File &f, const std::string &path) {
        f.fd = flrt::io::openRead(path);
        const auto size = f.fd < 0 ? -1 : flrt::io::fileBytes(f.fd);
        if (size < 0) throw std::runtime_error("Cannot open " + path);
        f.bytes = size;
        uint64_t length = 0;
        require(readExact(f.fd, &length, 8, 0) && length > 0 && length <= meta::MaxBytes && length + 8 <= f.bytes,
                "Invalid safetensors header");
        f.header = length + 8;
        std::string header(length, 0);
        require(readExact(f.fd, header.data(), length, 8), "Truncated header");
        auto data = meta::parse(header);
        for (const auto &entry : data.GetObject()) {
            auto name = meta::text(entry.name);
            if (name == "__metadata__")
                continue;
            auto &j = entry.value;
            auto span = meta::tensorSpan(j, f.bytes - f.header);
            Tensor t{
                &f, f.header + span.offset, span.size, std::string(meta::text(meta::field(j, "dtype"))), {}};
            for (const auto &dim : meta::array(meta::field(j, "shape")))
                t.shape.push_back(meta::integer(dim));
            require(entries.emplace(std::string(name), std::move(t)).second, "Duplicate tensor");
        }
    }
    void openModel(const std::filesystem::path &dir) {
        const auto manifest = dir / "model.safetensors.index.json";
        if (!std::filesystem::exists(manifest)) {
            if (std::filesystem::exists(dir / "model.safetensors"))
                open(shards.emplace_back(), (dir / "model.safetensors").string());
            else
                for (const char *name : {"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"})
                    open(shards.emplace_back(), (dir / name).string());
            return;
        }
        const auto index = meta::shardIndex(meta::load(manifest));
        const size_t before = entries.size();
        std::map<std::string, File *> opened;
        for (const auto &[tensor, name] : index) {
            auto [it, added] = opened.try_emplace(name);
            if (added) {
                require(opened.size() <= 4096, "Too many safetensors shards");
                it->second = &shards.emplace_back();
                open(*it->second, (dir / name).string());
            }
            auto entry = entries.find(tensor);
            if (entry == entries.end() || entry->second.file != it->second)
                throw std::invalid_argument("Tensor does not match safetensors index: " + tensor);
        }
        require(entries.size() - before == index.size(), "Incomplete safetensors index");
    }
    void readHostFloat(const std::string &name, const std::vector<int> &shape, float *dst) {
        auto it = entries.find(name);
        size_t elements = 1;
        for (int d : shape)
            elements *= size_t(d);
        if (it == entries.end() || it->second.dtype != "BF16" || it->second.shape != shape ||
            it->second.size != elements * sizeof(uint16_t))
            throw std::runtime_error("Missing or incompatible CPU vision tensor: " + name);
        const auto &t = it->second;
        std::vector<uint16_t> raw(t.size / 2);
        if (!readExact(t.file->fd, raw.data(), t.size, t.offset))
            throw std::runtime_error("Truncated CPU vision tensor: " + name);
        for (size_t i = 0; i < raw.size(); ++i)
            dst[i] = std::bit_cast<float>(uint32_t(raw[i]) << 16);
    }
    void readHostBf(const std::string &name, const std::vector<int> &shape, B *dst) {
        auto it = entries.find(name);
        size_t elements = 1;
        for (int d : shape)
            elements *= size_t(d);
        if (it == entries.end() || it->second.dtype != "BF16" || it->second.shape != shape ||
            it->second.size != elements * sizeof(uint16_t))
            throw std::runtime_error("Missing or incompatible CPU vision tensor: " + name);
        const auto &t = it->second;
        if (!readExact(t.file->fd, dst, t.size, t.offset))
            throw std::runtime_error("Truncated CPU vision tensor: " + name);
    }
    const Tensor &tensor(const std::string &name, const char *type, int n, int k, size_t size) {
        auto it = entries.find(name);
        if (it == entries.end() || it->second.dtype != type || it->second.size != size ||
            it->second.shape != std::vector<int>{n, k})
            throw std::invalid_argument("Invalid packed tensor: " + name);
        return it->second;
    }
    // Head TP splits each constituent (Q, K, V, gate) independently. Column
    // TP concatenates the two outputs, so cut the whole fused matrix once.
    int shardBegin(int rank, int ranks, int n, int offset, int rows) const {
        return primary.sent ? rank * (rows / ranks) : std::clamp(rank * (n / ranks) - offset, 0, rows);
    }
    Matrix fqMatrix(int k, const std::vector<Part> &parts, bool split, bool draft = false) {
        int n = 0;
        for (const auto &part : parts)
            n += part.second;
        const int ranks = peer && split ? 2 : 1;
        Matrix result{nullptr, nullptr, n, k};
        require(k > 0 && k % 256 == 0, "Invalid INT4 projection width");
        const size_t groups = k / 256;
        const size_t step = WindowBytes / (groups * sizeof(FqTile)) * 16;
        require(step > 0, "INT4 tile exceeds upload window");
        for (int rank = 0; rank < ranks; ++rank) {
            auto &owner = rank ? *peer : arena;
            const size_t pitch = draft && FASTMUSE_SM < 80 ? k * sizeof(B) : groups * sizeof(FqTile) / 16;
            auto *dst = owner.take<uint8_t>(pitch * (n / ranks));
            (rank ? result.other : result.w) = dst;
#if FASTMUSE_SM >= 80
            if (dst && draft)
                (rank ? *other : primary).fqDraftWeights.insert(dst);
#endif
            int row = 0, offset = 0;
            for (const auto &[name, rows] : parts) {
                require(rows % (16 * ranks) == 0, "Invalid INT4 shard alignment");
                const size_t elements = size_t(rows) * k;
                auto &q = tensor(name + ".weight_packed", "U8", rows, k / 2, elements / 2);
                auto &s = tensor(name + ".weight_scale", "F16", rows, k / 256, elements / 128);
                auto &z = tensor(name + ".weight_offset", "F16", rows, k / 256, elements / 128);
                int first = shardBegin(rank, ranks, n, offset, rows);
                size_t local = shardBegin(rank + 1, ranks, n, offset, rows) - first;
                offset += rows;
                if (dst) {
                    for (size_t i = 0; i < local; i += step) {
                        size_t start = (first + i) * k;
                        Job j{q.file->fd, q.offset + start / 2, std::min(step, local - i) * k / 2,
                              reinterpret_cast<char *>(dst + (row + i) * pitch), false, false, rank, k};
                        j.scaleFd = s.file->fd;
                        j.scaleOffset = s.offset + start / 128;
                        j.offsetFd = z.file->fd;
                        j.zeroOffset = z.offset + start / 128;
                        j.draftFq = draft;
                        jobs.push_back(j);
                    }
                }
                row += local;
            }
        }
        return result;
    }
    float nvScale(const std::string &key) {
        auto it = entries.find(key + "_scale_2");
        if (it == entries.end())
            throw std::invalid_argument("Missing NVFP4 scale: " + key + "_scale_2");
        const auto &global = it->second;
        float factor;
        require(global.dtype == "F32" && global.size == 4 &&
                    (global.shape.empty() || global.shape == std::vector<int>{1}) &&
                    readExact(global.file->fd, &factor, 4, global.offset) && factor > 0.f &&
                    std::isfinite(factor),
                "Invalid NVFP4 weight_scale_2");
        return factor;
    }
    Matrix nvMatrix(int k, const std::vector<Part> &parts, bool split,
                    [[maybe_unused]] bool remote = false) {
        int n = 0;
        for (auto &[name, rows] : parts)
            n += rows;
        int ranks = peer && split ? 2 : 1;
        Matrix result{nullptr, nullptr, n, k};
        float scale = 0.f;
        for (int rank = 0; rank < ranks; ++rank) {
            bool right = rank != 0;
#if FASTMUSE_SM == 70
            // Keep both planes in checkpoint order until the in-place Volta layout pass.
            auto &owner = (right || remote) ? *peer : arena;
            size_t elements = size_t(n / ranks) * k;
            auto *dst = owner.takeNVFP4(elements / 2, ranks == 2);
            auto *sf = owner.takeNVFP4(elements / 16, ranks == 2);
            (right ? result.other : result.w) = dst;
            (right ? result.otherS4 : result.s4) = sf;
#else
            size_t groups = k / 32;
            size_t tiles = size_t(n / ranks / 16) * groups;
            auto *dst = (right ? *peer : arena).take<NvTile>(tiles);
            (rank ? result.other : result.w) = reinterpret_cast<uint8_t *>(dst);
#endif
            int row = 0, offset = 0;
            for (auto &[name, rows] : parts) {
                require(rows % (16 * ranks) == 0 && k % 32 == 0, "Invalid NVFP4 shard alignment");
                auto key = name + ".weight";
                auto &codes = tensor(key, "U8", rows, k / 2, size_t(rows) * k / 2);
                auto &scales = tensor(key + "_scale", "F8_E4M3", rows, k / 16, size_t(rows) * k / 16);
                auto factor = nvScale(key);
                require(!scale || factor == scale, "Inconsistent fused NVFP4 weight_scale_2");
                scale = factor;
                int first = shardBegin(rank, ranks, n, offset, rows);
                int local = shardBegin(rank + 1, ranks, n, offset, rows) - first;
                offset += rows;
                if (dst) {
#if FASTMUSE_SM == 70
                    auto plane = [&](const Tensor &t, uint8_t *base, int stride) {
                        size_t bytes = size_t(local) * stride;
                        auto *out = reinterpret_cast<char *>(base + size_t(row) * stride);
                        for (size_t i = 0; i < bytes; i += WindowBytes)
                            jobs.push_back({t.file->fd, t.offset + size_t(first) * stride + i,
                                            std::min(WindowBytes, bytes - i), out + i, false, false,
                                            right || remote});
                    };
                    plane(codes, dst, k / 2);
                    plane(scales, sf, k / 16);
#else
                    int step = int(WindowBytes / (groups * sizeof(NvTile))) * 16;
                    require(step > 0, "NVFP4 tile exceeds upload window");
                    for (int i = 0; i < local; i += step) {
                        size_t start = size_t(first + i) * k;
                        size_t bytes = size_t(std::min(step, local - i)) * k / 2;
                        Job j{codes.file->fd, codes.offset + start / 2,
                              bytes,          reinterpret_cast<char *>(dst + ((row + i) / 16) * groups),
                              false,          false,
                              right,          k};
                        j.scaleFd = scales.file->fd;
                        j.scaleOffset = scales.offset + start / 16;
                        jobs.push_back(j);
                    }
#endif
                }
                row += local;
            }
#if FASTMUSE_SM == 70
            result.scale2 = scale;
#else
            if (dst)
                (right ? *other : primary).nvScales.emplace(dst, scale);
#endif
        }
        return result;
    }
    void nvDraftLayer(DraftLayer &l, const std::string &prefix) {
        auto a = prefix + "self_attn.", f = prefix + "mlp.";
        const bool split = primary.sent != nullptr;
#if FASTMUSE_SM == 70
        l.qkv4 = nvMatrix(H, {{a + "q_proj", Q}, {a + "k_proj", DraftKV}, {a + "v_proj", DraftKV}}, split)
                     .volta();
        l.o4 = nvMatrix(Q, {{a + "o_proj", H}}, split).volta();
        l.gateup4 = nvMatrix(H, {{f + "gate_proj", F}, {f + "up_proj", F}}, split).volta();
        l.down4 = nvMatrix(F, {{f + "down_proj", H}}, split).volta();
#else
        auto assign = [](Matrix w, B *&left, B *&right) {
            left = reinterpret_cast<B *>(w.w);
            right = reinterpret_cast<B *>(w.other);
        };
        assign(nvMatrix(H, {{a + "q_proj", Q}, {a + "k_proj", DraftKV}, {a + "v_proj", DraftKV}}, split),
               l.qkv, l.otherQkv);
        auto kv = [](Device &rank, B *p, int q) {
            auto *v = reinterpret_cast<NvTile *>(p) + size_t(q / 16) * (H / 32);
            rank.nvScales.emplace(v, rank.nvScales.at(p));
            return reinterpret_cast<B *>(v);
        };
        if (l.qkv) {
            l.packedKv = kv(primary, l.qkv, l.otherQkv ? Q / 2 : Q);
            if (l.otherQkv)
                l.packedPeerKv = kv(*other, l.otherQkv, Q / 2);
        }
        assign(nvMatrix(Q, {{a + "o_proj", H}}, split), l.o, l.otherO);
        assign(nvMatrix(H, {{f + "gate_proj", F}, {f + "up_proj", F}}, split), l.gateup, l.otherGate);
        assign(nvMatrix(F, {{f + "down_proj", H}}, split), l.down, l.otherDown);
#endif
    }
    void add(const std::string &name, std::vector<int> shape, void *ptr, bool quantized = false,
             bool expand = false, bool bias = false, void *other = nullptr, size_t split = 0,
             bool peerFirst = false) {
        auto it = entries.find(name);
        size_t size = quantized ? 1 : 2;
        for (int d : shape)
            size *= d;
        if (it == entries.end() || it->second.shape != shape || it->second.size != size ||
            it->second.dtype != (quantized ? (w8a8 ? "I8" : "F8_E4M3") : "BF16"))
            throw std::runtime_error("Missing or incompatible tensor: " + name);
        const auto &e = it->second;
        if (!ptr && !other)
            return;
        size_t boundary = other ? split : e.size;
        const size_t chunk = expand ? WindowBytes / 2 : WindowBytes;
        for (size_t off = 0; off < e.size;) {
            bool rank = off >= boundary;
            size_t run = std::min(chunk, (rank ? e.size : boundary) - off);
            char *dst =
                static_cast<char *>(rank ? other : ptr) + (expand ? 2 : 1) * (rank ? off - boundary : off);
            jobs.push_back({e.file->fd, e.offset + off, run, dst, expand, bias, rank != peerFirst});
            off += run;
        }
    }
    B *bf(const std::string &name, int n, int k) {
        auto p = arena.take<B>(size_t(n) * k);
        add(name, {n, k}, p);
        return p;
    }
    float *norm(const std::string &key, bool bias = true) {
        float *p = arena.take<float>(H);
        add(key + ".weight", {H}, p, false, true, bias);
        return p;
    }
    Matrix matrix(const std::string &prefix, int k, std::initializer_list<std::pair<const char *, int>> parts,
                  bool paired = false) {
        int n = 0;
        for (auto &part : parts)
            n += part.second;
        if (primary.nvTarget || primary.fqTarget) {
            std::vector<Part> keys;
            for (const auto &[name, rows] : parts)
                keys.emplace_back(prefix + name + "_proj", rows);
            return primary.fqTarget ? fqMatrix(k, keys, true) : nvMatrix(k, keys, true);
        }
        // Column parallel output tiles are contiguous in checkpoint order.
        // A rank owns entire 128-row scale blocks, even when a fused matrix
        // boundary cuts through one of the original projection tensors.
        int local = peer ? n / 2 : n;
        require(local % 128 == 0, "Misaligned TP shard");
        const auto scales = [this, k](int rows) -> size_t {
            return w8a8 ? rows : size_t(rows / 128) * (k / 128);
        };
        auto *w = arena.take<uint8_t>(size_t(local) * k);
        auto *s = arena.take<float>(scales(local));
        auto *right = peer ? peer->take<uint8_t>(size_t(local) * k) : nullptr;
        auto *scale = peer ? peer->take<float>(scales(local)) : nullptr;
        int offset = 0;
        for (auto [key, width] : parts) {
            auto name = prefix + key + "_proj.weight";
            // For fused column-parallel stages, keep the matching halves of
            // every constituent tensor on the same device.
            int left = paired ? width / 2 : std::clamp(local - offset, 0, width);
            int start = paired ? offset : std::max(0, offset - local);
            add(name, {width, k}, w ? w + size_t(std::min(offset, local)) * k : nullptr, true, false, false,
                right ? right + size_t(start) * k : nullptr, size_t(left) * k);
            std::vector<int> shape = w8a8 ? std::vector<int>{width, 1} : std::vector<int>{width / 128, k / 128};
            add(name + "_scale", shape, s ? s + scales(std::min(offset, local)) : nullptr, false, true, false,
                scale ? scale + scales(start) : nullptr, scales(left) * 2);
            offset += paired ? left : width;
        }
        return {w, s, n, k, right, scale};
    }
    B *shard(const std::string &name, int n, int k, B *&other) {
        size_t half = size_t(n / 2) * k;
        auto *left = arena.take<B>(half);
        other = peer->take<B>(half);
        add(name, {n, k}, left, false, false, false, other, half * sizeof(B));
        return left;
    }
    void plan(Model &m, bool direct, [[maybe_unused]] bool hasDraft) {
        const std::string root = "model.language_model.";
        if (primary.fqTarget) {
            m.embed = reinterpret_cast<B *>(fqMatrix(H, {{root + "embed_tokens", Vocab}}, false).w);
            auto head = fqMatrix(H, {{"lm_head", Vocab}}, direct);
            m.head = reinterpret_cast<B *>(head.w);
            m.otherHead = reinterpret_cast<B *>(head.other);
        } else if (primary.nvTarget) {
#if FASTMUSE_SM == 70
            m.embed4 = nvMatrix(H, {{root + "embed_tokens", Vocab}}, false, direct && hasDraft).volta();
            m.head4 = nvMatrix(H, {{"lm_head", Vocab}}, direct).volta();
#else
            m.embed = reinterpret_cast<B *>(nvMatrix(H, {{root + "embed_tokens", Vocab}}, false).w);
            auto head = nvMatrix(H, {{"lm_head", Vocab}}, direct);
            m.head = reinterpret_cast<B *>(head.w);
            m.otherHead = reinterpret_cast<B *>(head.other);
#endif
        } else {
#ifdef FASTMUSE_SM75
            if (direct) {
#if FASTMUSE_SM == 70
                // Store the embedding on the other GPU when the main GPU also owns the draft.
                if (hasDraft) {
                    m.embed = peer->take<B>(size_t(Vocab) * H);
                    if (m.embed)
                        add(root + "embed_tokens.weight", {Vocab, H}, m.embed, false, false, false, m.embed, 0);
                } else {
                    m.embed = bf(root + "embed_tokens.weight", Vocab, H);
                }
#else
                // Both ranks can read the owning row over P2P. Keep a single copy of each row.
                m.embed = shard(root + "embed_tokens.weight", Vocab, H, m.otherEmbed);
#endif
                m.head = shard("lm_head.weight", Vocab, H, m.otherHead);
            } else
#endif
            {
                m.embed = bf(root + "embed_tokens.weight", Vocab, H);
                m.head =
                    direct ? shard("lm_head.weight", Vocab, H, m.otherHead) : bf("lm_head.weight", Vocab, H);
            }
        }
        const bool paired = direct;
        m.norm = norm(root + "norm", false);
        for (int i = 0; i < L; i++) {
            auto p = root + "layers." + std::to_string(i) + ".";
            auto &l = m.layer[i];
            l.pre = norm(p + "input_layernorm");
            l.post = norm(p + "post_attention_layernorm");
            l.ff = norm(p + "pre_feedforward_layernorm");
            l.out = norm(p + "post_feedforward_layernorm");
            l.qkv = matrix(p + "self_attn.", H, {{"q", Q}, {"k", KV}, {"v", KV}, {"gate", Q}}, paired);
            l.o = matrix(p + "self_attn.", Q, {{"o", H}});
            l.gateup = matrix(p + "mlp.", H, {{"gate", F}, {"up", F}}, paired);
            l.down = matrix(p + "mlp.", F, {{"down", H}});
        }
    }
    // The official checkpoints mix two formats in each vision block.
    // Store the original codes and scales once, even on a TP pair.
    VisionProjection visionProjection(const std::string &name, int n, int k) {
        auto raw = [&](const std::string &suffix, const char *type, int columns, int bytes = 1) {
            auto &t = tensor(name + suffix, type, n, columns, size_t(n) * columns * bytes);
            auto *dst = arena.take<char>(t.size);
            if (dst)
                for (size_t off = 0; off < t.size; off += WindowBytes)
                    jobs.push_back({t.file->fd, t.offset + off, std::min(WindowBytes, t.size - off),
                                    dst + off, false, false, 0});
            return reinterpret_cast<uint8_t *>(dst);
        };
        using P = VisionProjection;
        if (primary.fqTarget) {
            auto *scale = raw("_scale", "F16", k / 32, 2);
            if (entries.count(name + "_packed"))
                return {P::Affine4, raw("_packed", "U8", k / 2), scale, raw("_min", "F16", k / 32, 2), 1.f};
            return {P::Symmetric8, raw("", "I8", k), scale, nullptr, 1.f};
        }
        if (entries.count(name + "_scale_inv"))
            return {P::MXFP8, raw("", "F8_E4M3", k), raw("_scale_inv", "U8", k / 32), nullptr, 1.f};
        return {P::NVFP4, raw("", "U8", k / 2), raw("_scale", "F8_E4M3", k / 16), nullptr, nvScale(name)};
    }
    void visionWeights(Vision &v) {
        constexpr int W = VisionWidth;
        const bool packed = primary.fqTarget || primary.nvTarget;
        require(!v.tp || (other && peer && !packed), "Vision TP requires two ranks and BF16 weights");
        Vision *remote = v.tp ? &other->vision : nullptr;
        // Only normalization vectors are replicated. Everything else is loaded
        // once into the final rank's storage, including the complete adapter.
        auto vec = [&](const std::string &name, bool second = false) {
            auto *p = (second ? *peer : arena).take<B>(W);
            add(name, {W}, second ? nullptr : p, false, false, false, second ? p : nullptr);
            return p;
        };
        auto adapter = [&](const std::string &name, int n, int k) {
            if (!remote)
                return bf(name, n, k);
            auto *p = peer->take<B>(size_t(n) * k);
            add(name, {n, k}, nullptr, false, false, false, p);
            return p;
        };
        const std::string root = "model.vision_tower.";
        v.embedding = bf(root + "patch_embedder.patch_embedding.weight", W, Patch);
        v.pos = bf(root + "patch_embedder.position_embedding_table.weight", 1024, W);
        v.pre = vec(root + "ln_pre.weight");
        v.preBias = vec(root + "ln_pre.bias");
        auto &out = remote ? *remote : v;
        out.post = vec(root + "ln_post.weight", v.tp);
        out.postBias = vec(root + "ln_post.bias", v.tp);
        out.fc1 = adapter("model.vision_adapter.fc1.weight", 4096, 4 * W);
        out.fc2 = adapter("model.vision_adapter.fc2.weight", 4096, 4096);
        out.project = adapter("model.vision_projection.weight", H, 4096);
        for (int i = 0; i < VisionDepth; i++) {
            auto prefix = root + "layers." + std::to_string(i) + ".";
            auto &l = v.layer[i];
            auto *r = remote ? &remote->layer[i] : nullptr;
            for (int j = 0; j < 2; j++) {
                auto key = prefix + (j ? "norm2." : "norm1.");
                l.norm[j] = vec(key + "weight");
                l.shift[j] = vec(key + "bias");
                if (r) {
                    r->norm[j] = vec(key + "weight", true);
                    r->shift[j] = vec(key + "bias", true);
                }
            }
            // Split Q, K and V separately by head. All projections keep full
            // dot products on one rank, preserving the single-GPU K order.
            auto project = [&](const std::string &key, int j, int n, int k, int left, int part = 0) {
                const int rows = r ? left : n;
                const int copies = j ? 1 : 3;
                if (!part) {
                    l.weight[j] = packed ? nullptr : arena.take<B>(size_t(copies) * rows * k);
                    l.bias[j] = arena.take<B>(copies * rows);
                    if (r) {
                        r->weight[j] = peer->take<B>(size_t(copies) * (n - rows) * k);
                        r->bias[j] = peer->take<B>(copies * (n - rows));
                    }
                }
                auto at = [part](B *p, int stride) { return p ? p + part * stride : nullptr; };
                if (packed)
                    l.packed[j ? j + 2 : part] = visionProjection(key + ".weight", n, k);
                else
                    add(key + ".weight", {n, k}, at(l.weight[j], rows * k), false, false, false,
                        r ? at(r->weight[j], (n - rows) * k) : nullptr, size_t(rows) * k * sizeof(B));
                add(key + ".bias", {n}, at(l.bias[j], rows), false, false, false,
                    r ? at(r->bias[j], n - rows) : nullptr, size_t(rows) * sizeof(B));
            };
            project(prefix + "attn.q_proj", 0, W, W, W / 2);
            project(prefix + "attn.k_proj", 0, W, W, W / 2, 1);
            project(prefix + "attn.v_proj", 0, W, W, W / 2, 2);
            project(prefix + "attn.proj", 1, W, W, VisionOutMain);
            project(prefix + "mlp.fc1", 2, VisionMLP, W, VisionMlpMain);
            project(prefix + "mlp.fc2", 3, W, VisionMLP, VisionOutMain);
        }
    }
    void draftWeights(Draft &d, bool direct) {
        auto vec = [&](const std::string &name, int n = H) {
            auto *v = arena.take<B>(n);
            add(name + ".weight", {n}, v);
            return v;
        };
        auto projection = [&](const std::string &key, int n, int k, B *&other) {
            return direct ? shard(key, n, k, other) : bf(key, n, k);
        };
        auto fq = [&](int k, const std::vector<Part> &parts, B *&left, B *&right) {
            auto w = fqMatrix(k, parts, direct, true);
            left = reinterpret_cast<B *>(w.w);
            right = reinterpret_cast<B *>(w.other);
        };
        if (primary.fqDraft)
            fq(DraftLayers * H, {{"fc", H}}, d.fc, d.otherFc);
        else if (primary.nvDraft) {
            auto fc = nvMatrix(DraftLayers * H, {{"fc", H}}, direct);
#if FASTMUSE_SM == 70
            d.fc4 = fc.volta();
#else
            d.fc = reinterpret_cast<B *>(fc.w);
            d.otherFc = reinterpret_cast<B *>(fc.other);
#endif
        } else
            d.fc = projection("fc.weight", H, DraftLayers * H, d.otherFc);
        d.hiddenNorm = vec("hidden_norm");
        d.norm = vec("norm");
        d.selector = bf("candidate_selector.hidden_projection.weight", Rank, H);
        d.pred = bf("candidate_selector.predecessor_codebook", Vocab, Rank);
        d.succ = bf("candidate_selector.successor_codebook", Vocab, Rank);
        for (int i = 0; i < DraftLayers; i++) {
            auto p = "layers." + std::to_string(i) + ".";
            auto &l = d.layers[i];
            l.pre = vec(p + "input_layernorm");
            l.post = vec(p + "post_attention_layernorm");
            for (int j = 0; j < 2; j++) {
                auto key = p + (j ? "mlp_conv." : "attention_conv.");
#ifdef FASTMUSE_SM75
                l.kernel[j] = projection(key + "kernel_projection.weight", Dynamic, H, l.otherKernel[j]);
#else
                l.kernel[j] = bf(key + "kernel_projection.weight", Dynamic, H);
#endif
                l.base[j] = arena.take<B>(4 * H);
                add(key + "base_kernel", {2, 2, H}, l.base[j]);
            }
            auto att = p + "self_attn.";
            l.qnorm = vec(att + "q_norm", D);
            l.knorm = vec(att + "k_norm", D);
            if (primary.fqDraft) {
                fq(H, {{att + "q_proj", Q}, {att + "k_proj", DraftKV}, {att + "v_proj", DraftKV}}, l.qkv,
                   l.otherQkv);
#if FASTMUSE_SM >= 80
                if (l.qkv) {
                    auto kv = [](Device &r, B *w, int n) {
                        auto *ptr = reinterpret_cast<FqTile *>(w) + n / 16 * (H / 256);
                        r.fqDraftWeights.insert(ptr);
                        return reinterpret_cast<B *>(ptr);
                    };
                    l.packedKv = kv(primary, l.qkv, direct ? Q / 2 : Q);
                    if (direct)
                        l.packedPeerKv = kv(*other, l.otherQkv, Q / 2);
                }
#endif
                fq(Q, {{att + "o_proj", H}}, l.o, l.otherO);
                fq(H, {{p + "mlp.gate_proj", F}, {p + "mlp.up_proj", F}}, l.gateup, l.otherGate);
                fq(F, {{p + "mlp.down_proj", H}}, l.down, l.otherDown);
                continue;
            }
            if (primary.nvDraft) {
                nvDraftLayer(l, p);
                continue;
            }
            if (direct) {
                l.qkv = arena.take<B>(size_t(DraftQKV / 2) * H);
                l.otherQkv = peer->take<B>(size_t(DraftQKV / 2) * H);
                add(att + "q_proj.weight", {Q, H}, l.qkv, false, false, false, l.otherQkv,
                    size_t(Q / 2) * H * sizeof(B));
                add(att + "k_proj.weight", {DraftKV, H}, l.qkv ? l.kv() : nullptr, false, false, false,
                    l.otherQkv ? l.otherKv() : nullptr, size_t(DraftKV / 2) * H * sizeof(B));
                add(att + "v_proj.weight", {DraftKV, H}, l.qkv ? l.kv() + size_t(DraftKV / 2) * H : nullptr,
                    false, false, false, l.otherQkv ? l.otherKv() + size_t(DraftKV / 2) * H : nullptr,
                    size_t(DraftKV / 2) * H * sizeof(B));
            } else {
                l.qkv = arena.take<B>(size_t(DraftQKV) * H);
                add(att + "q_proj.weight", {Q, H}, l.qkv);
                add(att + "k_proj.weight", {DraftKV, H}, l.qkv ? l.kv() : nullptr);
                add(att + "v_proj.weight", {DraftKV, H}, l.qkv ? l.kv() + size_t(DraftKV) * H : nullptr);
            }
            l.o = projection(att + "o_proj.weight", H, Q, l.otherO);
            if (direct) {
                l.gateup = arena.take<B>(size_t(F) * H);
                l.otherGate = peer->take<B>(size_t(F) * H);
                add(p + "mlp.gate_proj.weight", {F, H}, l.gateup, false, false, false, l.otherGate,
                    size_t(F / 2) * H * sizeof(B));
                add(p + "mlp.up_proj.weight", {F, H}, l.gateup ? l.gateup + size_t(F / 2) * H : nullptr, false,
                    false, false, l.otherGate ? l.otherGate + size_t(F / 2) * H : nullptr,
                    size_t(F / 2) * H * sizeof(B));
                l.down = shard(p + "mlp.down_proj.weight", H, F, l.otherDown);
                continue;
            }
            l.gateup = arena.take<B>(2 * F * H);
            add(p + "mlp.gate_proj.weight", {F, H}, l.gateup);
            add(p + "mlp.up_proj.weight", {F, H}, l.gateup ? l.gateup + F * H : nullptr);
            l.down = bf(p + "mlp.down_proj.weight", H, F);
        }
    }
    // Every layout reads the same source rows. Native matrices preserve whole
    // blocks, while floating point vectors are converted to BF16 in the window.
    void importRows(const gguf::Tensor &t, int row, int rows, int cols, void *dest, int rank, int rope = 0,
                    GGLayout layout = GGLayout::None, int outCols = 0, int colOffset = 0) {
        const bool tiled = layout == GGLayout::Q8Tiles;
        const size_t stride = gguf::rowBytes(t.type, cols);
        const bool tiles = tiled || layout == GGLayout::MmaTiles;
        const int group = rope ? rope : tiles ? 16 : 1;
        const size_t capacity = tiles || (layout == GGLayout::Native && !rope) ? WindowBytes : WindowBytes / 2;
        require(stride && row % group == 0 && rows % group == 0 && stride * group <= capacity,
                "Unsupported GGUF tensor alignment");
        if (tiled)
            require(t.type == gguf::Q8_0 && cols % 128 == 0 && group % 16 == 0, "Incompatible GGUF Q8 tile");
        if (!dest)
            return;
        const int step = int(capacity / (group * stride)) * group;
        for (int i = 0; i < rows; i += step) {
            const size_t pos = layout == GGLayout::None
                                   ? (size_t(i) * (outCols ? outCols : cols) + colOffset) * sizeof(B)
                                   : i * stride;
            jobs.push_back({t.fd, t.offset + size_t(i + row) * stride, std::min(step, rows - i) * stride,
                            static_cast<char *>(dest) + pos, false, false, rank, cols, rope, t.type, layout,
                            outCols});
        }
    }
    void loadVector(const gguf::Reader &reader, const std::string &name, int n, B *dest, int rope = 0) {
        auto &t = reader.tensor(name, {n});
        require(gguf::format(t.type).block == 1, "Expected unquantized GGUF vector");
        importRows(t, 0, n, 1, dest, 0, rope);
    }
    B *vector(const gguf::Reader &reader, const std::string &name, int n) {
        auto *dest = arena.take<B>(n);
        loadVector(reader, name, n, dest);
        return dest;
    }
    float *ggNorm(const std::string &name) {
        auto &t = files.target->tensor(name + ".weight", {H});
        require(t.type == gguf::F32, "Expected GGUF F32 norm");
        auto *v = arena.take<float>(H);
        if (v)
            jobs.push_back({t.fd, t.offset, t.bytes, reinterpret_cast<char *>(v), false, false, 0});
        return v;
    }
    // Keep an identical, contiguous layout in both passes, including concatenated projections.
    uint8_t *mapTensor(const gguf::Tensor &t, const uint8_t **host = nullptr) {
        const size_t pos = arena.mappedBytes;
        arena.mappedBytes += Allocation::aligned(t.bytes);
        if (!arena.ptr)
            return nullptr;
        auto *data = static_cast<uint8_t *>(arena.mappedHost) + pos;
        for (size_t i = 0; i < t.bytes; i += WindowBytes)
            require(readExact(t.fd, data + i, std::min(WindowBytes, t.bytes - i), t.offset + i),
                    "Cannot read mapped GGUF tensor");
        if (host)
            *host = data;
        return static_cast<uint8_t *>(arena.mappedDevice) + pos;
    }
    Matrix ggMatrix(const gguf::Reader &reader, int k, std::initializer_list<Part> parts, bool split = true) {
        const bool target = &reader == files.target.get(), vision = &reader == files.projector.get();
        const auto layout = target ? gg.target : vision ? gg.projector : gg.draft;
        require(layout != GGLayout::None, "Missing GGUF matrix layout");
        const bool tiled = layout == GGLayout::Q8Tiles;
        // Direct TP splits Q/K/V and gate/up individually. The fallback
        // partitions the concatenation and keeps the assistant on rank zero.
        split = split && peer && (target || tiled || (primary.sent && !vision));
        int n = 0;
        for (auto &part : parts)
            n += part.second;
        const int local = split ? n / 2 : n;
        // Keep the draft's QKV and GateUp spans contiguous for projection lookup.
        const bool mapped = hostDraft && &reader == files.assistant.get();
        Matrix m{nullptr, nullptr, n, k};
        for (int rank = 0; rank <= int(split); ++rank) {
            auto &alloc = rank ? *peer : arena;
            auto &base = rank ? m.other : m.w;
            if (tiled)
                base = alloc.take<uint8_t>(local * gguf::rowBytes(gguf::Q8_0, k));
            int offset = 0;
            for (auto &[name, width] : parts) {
                const auto &t = reader.tensor(name + ".weight", {width, k});
                const size_t stride = gguf::rowBytes(t.type, k);
                int first, rows;
                uint8_t *dst;
                auto storage = layout;
                if (tiled) {
                    rows = split ? width / 2 : width;
                    first = rank * rows;
                    dst = base ? base + offset * stride : nullptr;
                    offset += rows;
                } else {
                    if (split && primary.sent) {
                        rows = width / 2;
                        first = rank * rows;
                    } else {
                        first = std::max(0, rank * local - offset);
                        rows = std::min(width, (rank + 1) * local - offset) - first;
                    }
                    offset += width;
                    if (rows <= 0)
                        continue;
                    const uint8_t *host = nullptr;
                    dst = mapped ? mapTensor(t, &host) : alloc.take<uint8_t>(rows * stride);
                    if (!base)
                        base = dst;
                    // SM75 can read a single tiled weight layout for both activation
                    // types. Other A8 kernels and mapped reads use file order.
                    if (!vision && !mapped && (FASTMUSE_SM == 75 || !gg.a8) && rows % 16 == 0 &&
                        GGPart::canTile(t.type, k))
                        storage = GGLayout::MmaTiles;
                    if (dst)
                        (rank ? other->gg : gg)
                            .parts.emplace(dst, GGPart{t.type, rows, k, storage == GGLayout::MmaTiles, host});
                    if (mapped)
                        continue;
                }
                int rope = 0;
                if (name.ends_with(".attn_q") || name.ends_with(".attn_k"))
                    rope = target ? D : vision ? 96 : 0;
                importRows(t, first, rows, k, dst, rank, rope, storage);
            }
        }
        return m;
    }
    void planGG(Model &m, bool hasDraft, bool hostEmbedding) {
        auto &e = files.target->tensor("token_embd.weight", {Vocab, H});
        // Embeddings always use the original block order, even with tiled projections.
        gg.embedding = e.type;
        if (!hostEmbedding) {
            const bool remote = hasDraft && gg.target == GGLayout::Q8Tiles;
            auto &where = remote ? *peer : arena;
            m.embed = reinterpret_cast<B *>(where.take<uint8_t>(e.bytes));
            importRows(e, 0, Vocab, H, m.embed, remote, 0, GGLayout::Native);
        } else {
            m.embed = reinterpret_cast<B *>(mapTensor(e));
        }
        auto head = ggMatrix(*files.target, H, {{"output", Vocab}}, primary.sent != nullptr);
        m.head = reinterpret_cast<B *>(head.w);
        m.otherHead = reinterpret_cast<B *>(head.other);
        m.norm = ggNorm("output_norm");
        for (int i = 0; i < L; i++) {
            auto p = "blk." + std::to_string(i) + ".";
            auto &l = m.layer[i];
            l.pre = ggNorm(p + "attn_norm");
            l.post = ggNorm(p + "post_attention_norm");
            l.ff = ggNorm(p + "ffn_norm");
            l.out = ggNorm(p + "post_ffw_norm");
            l.qkv = ggMatrix(*files.target, H,
                             {{p + "attn_q", Q}, {p + "attn_k", KV}, {p + "attn_v", KV}, {p + "attn_gate", Q}});
            l.o = ggMatrix(*files.target, Q, {{p + "attn_output", H}});
            l.gateup = ggMatrix(*files.target, H, {{p + "ffn_gate", F}, {p + "ffn_up", F}});
            l.down = ggMatrix(*files.target, F, {{p + "ffn_down", H}});
        }
    }
    void planAssistant(Draft &w) {
        auto assign = [](Matrix m, B *&a, B *&b) {
            a = reinterpret_cast<B *>(m.w);
            b = reinterpret_cast<B *>(m.other);
        };
        auto &r = *files.assistant;
        const bool dflash2 = r.numbers.count("dflash.conv_kernel_size");
        if (dflash2) {
            w.selector = reinterpret_cast<B *>(ggMatrix(r, H, {{"selector_hidden", Rank}}, false).w);
            // The selector gathers just 16 rows per position. Retain quantized codebooks
            // in file order and decode those rows directly in selectDraft.
            auto table = [&](const char *name) {
                const auto &t = r.tensor(name, {Vocab, Rank});
                require(t.type == gguf::Q4_0 || t.type == gguf::Q8_0 || t.type == gguf::BF16,
                        "Unsupported candidate codebook");
                auto *data = arena.take<uint8_t>(t.bytes);
                importRows(t, 0, Vocab, Rank, data, 0, 0, GGLayout::Native);
                return reinterpret_cast<B *>(data);
            };
            w.pred = table("selector_predecessor.weight");
            w.succ = table("selector_successor.weight");
            auto type = r.tensors.at("selector_predecessor.weight").type;
            require(type == r.tensors.at("selector_successor.weight").type, "Mixed candidate codebooks");
            w.codeType = type;
        }
        assign(ggMatrix(r, H * DraftLayers, {{"fc", H}}), w.fc, w.otherFc);
        w.norm = vector(r, "output_norm.weight", H);
        w.hiddenNorm = vector(r, "enc.output_norm.weight", H);
        for (int i = 0; i < DraftLayers; i++) {
            auto p = "blk." + std::to_string(i) + ".";
            auto &l = w.layers[i];
            l.pre = vector(r, p + "attn_norm.weight", H);
            l.post = vector(r, p + "ffn_norm.weight", H);
            l.qnorm = vector(r, p + "attn_q_norm.weight", D);
            l.knorm = vector(r, p + "attn_k_norm.weight", D);
            if (dflash2) {
                for (int j = 0; j < 2; ++j) {
                    auto key = p + (j ? "ffn_conv_" : "attn_conv_");
                    const bool split = FASTMUSE_SM < 80 && (FASTMUSE_SM != 75 || gg.draft != GGLayout::Native);
                    assign(ggMatrix(r, H, {{key + "proj", Dynamic}}, split), l.kernel[j], l.otherKernel[j]);
                    const auto &base = r.tensor(key + "base", {2, 2, H});
                    require(gguf::format(base.type).block == 1, "Expected floating convolution kernel");
                    l.base[j] = arena.take<B>(4 * H);
                    importRows(base, 0, 4, H, l.base[j], 0);
                }
            }
            auto qkv = ggMatrix(r, H, {{p + "attn_q", Q}, {p + "attn_k", DraftKV}, {p + "attn_v", DraftKV}});
            assign(qkv, l.qkv, l.otherQkv);
            if (qkv.w && gg.draft == GGLayout::Native) {
                auto type = r.tensor(p + "attn_q.weight", {Q, H}).type;
                size_t bytes = Allocation::aligned(gguf::rowBytes(type, H) * (qkv.other ? Q / 2 : Q));
                l.packedKv = reinterpret_cast<B *>(qkv.w + bytes);
                if (qkv.other)
                    l.packedPeerKv = reinterpret_cast<B *>(qkv.other + bytes);
            } else if (qkv.w) {
                size_t bytes = size_t(Q / 2) * gguf::rowBytes(gguf::Q8_0, H);
                l.packedKv = reinterpret_cast<B *>(qkv.w + bytes);
                l.packedPeerKv = reinterpret_cast<B *>(qkv.other + bytes);
            }
            assign(ggMatrix(r, Q, {{p + "attn_output", H}}), l.o, l.otherO);
            assign(ggMatrix(r, H, {{p + "ffn_gate", F}, {p + "ffn_up", F}}), l.gateup, l.otherGate);
            assign(ggMatrix(r, F, {{p + "ffn_down", H}}), l.down, l.otherDown);
        }
    }
    void planProjector(Vision &v) {
        auto &r = *files.projector;
        constexpr int W = VisionWidth;
        v.ijPositions = r.strings.at("clip.vision.projector_type") == "muse-glimmer-1.5";
        v.mergedPatch = !r.tensors.count("v.patch_embd.weight.1");
        v.embedding = arena.take<B>(W * (v.mergedPatch ? Patch / 2 : Patch));
        for (int i = 0; i < (v.mergedPatch ? 1 : 2); ++i) {
            auto &t = r.tensor(i ? "v.patch_embd.weight.1" : "v.patch_embd.weight", {W, 3, 14, 14});
            require(t.type == gguf::F32, "Expected F32 patch embedding");
            importRows(t, 0, W, Patch / 2, v.embedding, 0, 0, GGLayout::None, v.mergedPatch ? 0 : Patch,
                       i * Patch / 2);
        }
        auto &pos = r.tensor("v.position_embd.weight", {1024, W});
        require(gguf::format(pos.type).block == 1, "Expected unquantized vision positions");
        v.pos = arena.take<B>(1024 * W);
        importRows(pos, 0, 1024, W, v.pos, 0);
        v.pre = vector(r, "v.pre_ln.weight", W);
        v.preBias = vector(r, "v.pre_ln.bias", W);
        v.post = vector(r, "v.post_ln.weight", W);
        v.postBias = vector(r, "v.post_ln.bias", W);
        auto mat = [&](int k, std::initializer_list<Part> parts) {
            return reinterpret_cast<B *>(ggMatrix(r, k, parts, false).w);
        };
        v.fc1 = mat(4 * W, {{"mm.0", 4096}});
        v.fc2 = mat(4096, {{"mm.1", 4096}});
        v.project = mat(4096, {{"mm.2", H}});
        for (int i = 0; i < VisionDepth; i++) {
            auto p = "v.blk." + std::to_string(i) + ".";
            auto &l = v.layer[i];
            for (int j = 0; j < 2; ++j) {
                auto key = p + (j ? "ln2." : "ln1.");
                l.norm[j] = vector(r, key + "weight", W);
                l.shift[j] = vector(r, key + "bias", W);
            }
            l.weight[0] = mat(W, {{p + "attn_q", W}, {p + "attn_k", W}, {p + "attn_v", W}});
            l.bias[0] = arena.take<B>(3 * W);
            for (int j = 0; j < 3; j++)
                loadVector(r, p + "attn_" + "qkv"[j] + ".bias", W, l.bias[0] ? l.bias[0] + j * W : nullptr,
                           j == 2 ? 0 : 96);
            int j = 1;
            for (auto name : {"attn_out", "ffn_up", "ffn_down"}) {
                int n = j == 2 ? VisionMLP : W, k = j == 3 ? VisionMLP : W;
                l.weight[j] = mat(k, {{p + name, n}});
                l.bias[j] = vector(r, p + name + ".bias", n);
                ++j;
            }
        }
    }
    // Floating-point vectors and image parameters. Q/K permutation is per head.
    static size_t prepareGG(const Job &j, char *buf) {
        auto *src = buf + WindowBytes / 2;
        auto row = [&](int r) {
            if (!j.rope)
                return r;
            int i = r % j.rope;
            return r - i + i % 2 * (j.rope / 2) + i / 2;
        };
        if (j.layout == GGLayout::Native) {
            const size_t stride = gguf::rowBytes(j.type, j.cols);
            for (int i = 0; i < int(j.bytes / stride); ++i)
                memcpy(buf + row(i) * stride, src + i * stride, stride);
            return j.bytes;
        }
        int count = int(j.bytes / (j.type == gguf::F32 ? 4 : 2));
        auto *out = reinterpret_cast<B *>(buf);
        for (int i = 0; i < count; ++i) {
            int d = j.rope ? row(i / j.cols) * j.cols + i % j.cols : i;
            if (j.type == gguf::BF16)
                memcpy(out + d, src + i * 2, 2);
            else if (j.type == gguf::F16)
                out[d] = B(float(reinterpret_cast<const __half *>(src)[i]));
            else
                out[d] = B(reinterpret_cast<const float *>(src)[i]);
        }
        return count * 2;
    }
    void transfer(const Config &c) {
        // Mapped tile transfers need only a few readers per PCIe link.
        // Bound the pinned footprint even on hosts with many cores.
        const bool mapped =
#if FASTMUSE_SM >= 75
            files.target || files.assistant ||
#endif
            primary.fqTarget || primary.nvTarget || primary.nvDraft || gg.target == GGLayout::Q8Tiles ||
            gg.draft == GGLayout::Q8Tiles || gg.projector == GGLayout::Q8Tiles;
        const int threads = mapped || files.target || files.assistant ? std::min(c.threads, 8) : c.threads;
        auto device = [&](const Job &j) {
            if (c.cpu) return -1;
            const int rank = j.rank ? c.peer : c.device;
            require(rank >= 0, "Missing CUDA weight destination");
            return rank;
        };
        const unsigned flags = cudaHostAllocPortable | (mapped ? cudaHostAllocMapped : 0);
        flrt::io::loadByDevice(
            jobs, threads, device,
            [&](const Job &j, flrt::io::UploadWindows *windows) {
                if (j.offsetFd >= 0) {
                    const size_t metaBytes = j.bytes / 64;
                    auto win = windows->acquire(j.bytes + 2 * metaBytes);
                    require(readExact(j.fd, win.data, j.bytes, j.offset) &&
                                readExact(j.scaleFd, win.data + j.bytes, metaBytes, j.scaleOffset) &&
                                readExact(j.offsetFd, win.data + j.bytes + metaBytes, metaBytes, j.zeroOffset),
                            "INT4 weight read failed");
                    loadFqTiles(win.data, j.dst, j.cols / 256, int(j.bytes * 2 / j.cols), j.draftFq, win.stream);
                    return;
                }
        // BF16 expansion runs backwards, including in the final CPU storage.
#if FASTMUSE_SM >= 75
                if (j.scaleFd >= 0) {
                    auto win = windows->acquire(j.bytes + j.bytes / 8);
                    require(readExact(j.fd, win.data, j.bytes, j.offset) &&
                                readExact(j.scaleFd, win.data + j.bytes, j.bytes / 8, j.scaleOffset),
                            "NVFP4 weight read failed");
                    loadNvTiles(win.data, j.dst, j.cols / 32, int(j.bytes * 2 / j.cols), win.stream);
                    return;
                }
#endif
                const bool convert = windows && j.cols &&
                                     (j.layout == GGLayout::None || (j.layout == GGLayout::Native && j.rope));
                const auto window =
                    windows ? windows->acquire(j.bytes) : flrt::io::UploadWindows::Window{j.dst, nullptr};
                char *buf = window.data;
                auto *input = buf + (convert ? WindowBytes / 2 : 0);
                require(readExact(j.fd, input, j.bytes, j.offset), "Weight read failed");
                if (j.expand) {
                    // Only quantization scales and RMS coefficients are expanded.
                    for (size_t k = j.bytes / 2; k-- > 0;) {
                        uint16_t bits;
                        memcpy(&bits, buf + 2 * k, 2);
                        uint32_t raw = uint32_t(bits) << 16;
                        float v;
                        memcpy(&v, &raw, 4);
                        if (j.bias)
                            v += 1.f;
                        memcpy(buf + 4 * k, &v, 4);
                    }
                }
                if (c.cpu)
                    return;
#if FASTMUSE_SM >= 75
                if (j.layout == GGLayout::MmaTiles) {
                    loadGGMma(j.type, buf, j.dst, j.bytes, j.cols, j.rope, window.stream);
                    return;
                }
#endif
#ifdef FASTMUSE_SM75
                if (j.layout == GGLayout::Q8Tiles) {
                    loadQ8(buf, j.dst, j.bytes, j.cols, j.rope, window.stream);
                    return;
                }
#endif
                size_t bytes = convert ? prepareGG(j, buf) : j.bytes * (j.expand ? 2 : 1);
                if (j.outCols)
                    GPU(cudaMemcpy2DAsync(j.dst, j.outCols * 2, buf, j.cols * 2, j.cols * 2,
                                          bytes / (j.cols * 2), cudaMemcpyHostToDevice, window.stream));
                else
                    GPU(cudaMemcpyAsync(j.dst, buf, bytes, cudaMemcpyHostToDevice, window.stream));
            },
            flags, WindowBytes);
    }
};
} // namespace
GGFiles::GGFiles(const Config &c) {
    bool model = gguf::modelFile(c.model);
    bool draft = c.draft && gguf::modelFile(c.draft);
    require(!c.cpu || (!model && !draft), "GGUF requires CUDA");
    require(!c.mmproj || (model && c.media), "--mmproj requires a GGUF model and media input");
    if (model) {
        auto path = gguf::resolve(c.model);
        target = std::make_unique<gguf::Reader>(path);
        require(validateGGUF(*target, false) >= c.context, "Context exceeds GGUF target limit");
        if (c.media) {
            auto dir = path.parent_path();
            if (dir.empty())
                dir = ".";
            auto vis = c.mmproj ? gguf::resolve(c.mmproj, "mmproj") : gguf::resolve(dir, "mmproj");
            projector = std::make_unique<gguf::Reader>(vis);
            validateVisionGGUF(*projector);
        }
    }
    if (draft) {
        assistant = std::make_unique<gguf::Reader>(gguf::resolve(c.draft, "dflash"));
        require(validateGGUF(*assistant, true) >= c.context, "Context exceeds GGUF draft limit");
    }
}
void load(const Config &c, const GGFiles &files, Device &d, Allocation &arena, Allocation &other) {
    require(!c.hostEmbedding || (files.target && !c.cpu && c.peer < 0 && d.gg.target == GGLayout::Native),
            "--host-embedding requires a single GPU with native GGUF weights");
    require(!c.hostDraft || (files.assistant && !c.cpu && c.peer < 0 && d.gg.draft == GGLayout::Native),
            "--host-draft requires a single GPU and a native GGUF draft");
    Import loader(arena, other, d, files);
    loader.hostDraft = c.hostDraft;
#ifdef FASTMUSE_SM75
    loader.w8a8 = d.w8a8;
#endif
    if (!files.target) {
        loader.openModel(c.model);
        if (c.media) {
            auto cfg = meta::load(std::filesystem::path(c.model) / "config.json");
            auto &vision = meta::field(cfg, "vision_config");
            d.vision.ijPositions =
                vision.HasMember("use_ij_pos_encoding") && vision["use_ij_pos_encoding"].IsTrue();
        }
    }
    if (c.draft && !files.assistant)
        loader.openModel(c.draft);
    auto plan = [&] {
        if (files.target)
            loader.planGG(d.model, c.draft != nullptr, c.hostEmbedding);
        else
            loader.plan(d.model, d.sent != nullptr, c.draft != nullptr);
        if (files.projector)
            loader.planProjector(d.vision);
        else if (c.media && !c.cpuVision)
            loader.visionWeights(d.vision);
        if (files.assistant)
            loader.planAssistant(d.draft);
        else if (c.draft)
            loader.draftWeights(d.draft, d.sent != nullptr);
    };
    plan();
    auto reserve = [&](Allocation &a) {
#if FASTMUSE_SM != 70
        if (!a.cpu) {
            size_t available, total;
            GPU(cudaMemGetInfo(&available, &total));
            require(a.used <= available, "Insufficient GPU memory for weights. Reduce batch, context or chunk");
        }
#endif
        a.reserve();
    };
    reserve(arena);
    if (c.peer >= 0) {
        GPU(cudaSetDevice(c.peer));
        reserve(other);
        GPU(cudaSetDevice(c.device));
    }
#if FASTMUSE_CPU_VISION
    if (c.cpuVision)
        cpuVisionLoad(c, d.vision.ijPositions,
                      [&loader](const std::string &name, const std::vector<int> &shape, float *dst) {
                          loader.readHostFloat(name, shape, dst);
                      },
                      [&loader](const std::string &name, const std::vector<int> &shape, B *dst) {
                          loader.readHostBf(name, shape, dst);
                      });
#endif
    plan();
    loader.transfer(c);
}
} // namespace fastmuse
