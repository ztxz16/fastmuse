#include "core.h"
#include "metadata.h"
#include "gguf.h"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <thread>
#include <map>

namespace fastmuse {
namespace {
constexpr size_t WindowBytes = 8u << 20;
struct File {
    int fd = -1;
    size_t bytes = 0, header = 0;
    ~File() {
        if (fd >= 0)
            close(fd);
    }
};
bool readAt(int fd, void *dst, size_t n, size_t offset) {
    while (n) {
        auto got = pread(fd, dst, n, offset);
        if (got < 0 && errno == EINTR)
            continue;
        if (got <= 0)
            return false;
        n -= got;
        offset += got;
        dst = static_cast<char *>(dst) + got;
    }
    return true;
}
int validateGGUF(const gguf::Reader &r, bool draft) {
    const auto &strings = r.strings;
    const auto &numbers = r.numbers;
    const auto &arrays = r.arrays;
    std::string arch = draft ? "dflash" : "muse-glimmer";
    require(strings.at("general.architecture") == arch, "Wrong GGUF architecture");
    auto get = [&](std::string key) { return numbers.at(arch + "." + key); };
    double n = get("context_length");
    require(n >= Window && n <= MaxContext && int(n) == n && get("embedding_length") == H &&
                get("block_count") == (draft ? DraftLayers : L) && get("feed_forward_length") == F &&
                get("attention.head_count") == Q / D &&
                get("attention.head_count_kv") == (draft ? DraftKV : KV) / D &&
                get("attention.key_length") == D && get("attention.value_length") == D &&
                get("attention.sliding_window") == Window && get("rope.freq_base") == 500000 &&
                get("attention.layer_norm_rms_epsilon") == 1e-5f &&
                numbers.at("tokenizer.ggml.bos_token_id") == 200000 &&
                numbers.at("tokenizer.ggml.eos_token_id") == 200001,
            "Unsupported GGUF model configuration");
    auto &pattern = arrays.at(arch + ".attention.sliding_window_pattern");
    require(pattern.size() == (draft ? DraftLayers : L), "Wrong GGUF sliding window count");
    for (int i = 0; i < int(pattern.size()); ++i)
        require(pattern[i] == (draft || localLayer(i)), "Wrong sliding window pattern");
    if (draft) {
        require(get("block_size") == 16 && numbers.at("tokenizer.ggml.mask_token_id") == Mask &&
                    arrays.at("dflash.target_layers") == std::vector<int64_t>{2, 14, 26, 38, 50} &&
                    !numbers.count("dflash.conv_kernel_size") && !numbers.count("dflash.selector_rank"),
                "Expected Muse Glimmer assistant GGUF");
    } else {
        require(get("final_logit_softcapping") == 20 && get("logit_scale") == 0.19611613513818404f,
                "Unsupported GGUF logits");
        // Muse folds the four norm offsets, and stores the fixed Q/K factors as vectors.
        for (int i = 0; i < L; ++i)
            for (bool q : {false, true}) {
                auto &t = r.tensor(
                    "blk." + std::to_string(i) + (q ? ".attn_q_norm.weight" : ".attn_k_norm.weight"), {D});
                float a[D];
                require(t.type == gguf::F32 && readAt(t.fd, a, sizeof(a), t.offset) &&
                            std::all_of(a, a + D, [q](float v) { return v == (q ? 3.87f : 1.f); }),
                        "Unsupported GGUF Q/K norm");
            }
    }
    return int(n);
}
void validateVisionGGUF(const gguf::Reader &r) {
    const auto &strings = r.strings;
    const auto &numbers = r.numbers;
    require(strings.at("general.architecture") == "clip" &&
                strings.at("clip.vision.projector_type") == "muse-glimmer" &&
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
};
struct Import {
    std::map<std::string, Tensor> entries;
    std::vector<Job> jobs;
    Allocation &arena;
    Allocation *peer;
    bool w8a8 = false;
    GGWeights &gg;
    Device *other;
    const GGFiles &files;
    Import(Allocation &a, Allocation &b, Device &d, const GGFiles &f)
        : arena(a), peer(d.peer ? &b : nullptr), gg(d.gg), other(d.peer), files(f) {}
    void open(File &f, const std::string &path) {
        f.fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        struct stat st{};
        if (f.fd < 0 || fstat(f.fd, &st))
            throw std::runtime_error("Cannot open " + path);
        f.bytes = st.st_size;
        uint64_t length = 0;
        require(readAt(f.fd, &length, 8, 0) && length > 0 && length <= meta::MaxBytes && length + 8 <= f.bytes,
                "Invalid safetensors header");
        f.header = length + 8;
        std::string header(length, 0);
        require(readAt(f.fd, header.data(), length, 8), "Truncated header");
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
        if (!ptr)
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
#ifdef FASTMUSE_SM75
    B *shard(const std::string &name, int n, int k, B *&other) {
        size_t half = size_t(n / 2) * k;
        auto *left = arena.take<B>(half);
        other = peer->take<B>(half);
        add(name, {n, k}, left, false, false, false, other, half * sizeof(B));
        return left;
    }
#endif
    void plan(Model &m, bool direct, bool hasDraft) {
        const std::string root = "model.language_model.";
        // Store the embedding on the other GPU when the main GPU also owns the draft.
        if (direct && hasDraft) {
            m.embed = peer->take<B>(size_t(Vocab) * H);
            if (m.embed)
                add(root + "embed_tokens.weight", {Vocab, H}, m.embed, false, false, false, m.embed, 0);
        } else {
            m.embed = bf(root + "embed_tokens.weight", Vocab, H);
        }
#ifdef FASTMUSE_SM75
        if (direct)
            m.head = shard("lm_head.weight", Vocab, H, m.otherHead);
        else
#endif
            m.head = bf("lm_head.weight", Vocab, H);
        bool paired = false;
#ifdef FASTMUSE_SM75
        paired = direct;
#endif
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
    void visionWeights(Vision &v) {
        constexpr int W = VisionWidth;
        auto vec = [&](const std::string &name, int n = VisionWidth) {
            auto *data = arena.take<B>(n);
            add(name, {n}, data);
            return data;
        };
        const std::string root = "model.vision_tower.";
        v.embedding = bf(root + "patch_embedder.patch_embedding.weight", W, Patch);
        v.pos = bf(root + "patch_embedder.position_embedding_table.weight", 1024, W);
        v.pre = vec(root + "ln_pre.weight");
        v.preBias = vec(root + "ln_pre.bias");
        v.post = vec(root + "ln_post.weight");
        v.postBias = vec(root + "ln_post.bias");
        v.fc1 = bf("model.vision_adapter.fc1.weight", 4096, 6144);
        v.fc2 = bf("model.vision_adapter.fc2.weight", 4096, 4096);
        v.project = bf("model.vision_projection.weight", H, 4096);
        for (int i = 0; i < VisionDepth; i++) {
            auto prefix = root + "layers." + std::to_string(i) + ".";
            auto &l = v.layer[i];
            for (int j = 0; j < 2; j++) {
                auto key = prefix + (j ? "norm2." : "norm1.");
                l.norm[j] = vec(key + "weight");
                l.shift[j] = vec(key + "bias");
            }
            l.weight[0] = arena.take<B>(3 * W * W);
            l.bias[0] = arena.take<B>(3 * W);
            int offset = 0;
            for (auto name : {"q_proj", "k_proj", "v_proj"}) {
                auto key = prefix + "attn." + name;
                add(key + ".weight", {W, W}, l.weight[0] ? l.weight[0] + offset * W : nullptr);
                add(key + ".bias", {W}, l.bias[0] ? l.bias[0] + offset : nullptr);
                offset += W;
            }
            int j = 1;
            for (auto name : {"attn.proj", "mlp.fc1", "mlp.fc2"}) {
                int n = j == 2 ? VisionMLP : W, k = j == 3 ? VisionMLP : W;
                l.weight[j] = bf(prefix + name + ".weight", n, k);
                l.bias[j] = vec(prefix + name + ".bias", n);
                j++;
            }
        }
    }
    void draftWeights(Draft &d, bool direct) {
        auto vec = [&](const std::string &name, int n = H) {
            auto *v = arena.take<B>(n);
            add(name + ".weight", {n}, v);
            return v;
        };
        auto projection = [&](const std::string &key, int n, int k, B *&other) {
#ifdef FASTMUSE_SM75
            if (direct)
                return shard(key, n, k, other);
#endif
            return bf(key, n, k);
        };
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
                l.kernel[j] = projection(key + "kernel_projection.weight", Dynamic, H, l.otherKernel[j]);
                l.base[j] = arena.take<B>(4 * H);
                add(key + "base_kernel", {2, 2, H}, l.base[j]);
            }
            auto att = p + "self_attn.";
#ifdef FASTMUSE_SM75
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
            } else
#endif
            {
                l.qkv = arena.take<B>(size_t(DraftQKV) * H);
                add(att + "q_proj.weight", {Q, H}, l.qkv);
                add(att + "k_proj.weight", {DraftKV, H}, l.qkv ? l.kv() : nullptr);
                add(att + "v_proj.weight", {DraftKV, H}, l.qkv ? l.kv() + size_t(DraftKV) * H : nullptr);
            }
            l.qnorm = vec(att + "q_norm", D);
            l.knorm = vec(att + "k_norm", D);
            l.o = projection(att + "o_proj.weight", H, Q, l.otherO);
#ifdef FASTMUSE_SM75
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
#endif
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
        const int group = rope ? rope : tiled ? 16 : 1;
        const size_t capacity = tiled || (layout == GGLayout::Native && !rope) ? WindowBytes : WindowBytes / 2;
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
    using Part = std::pair<std::string, int>;
    Matrix ggMatrix(const gguf::Reader &reader, int k, std::initializer_list<Part> parts, bool split = true) {
        const bool target = &reader == files.target.get(), vision = &reader == files.projector.get();
        const auto layout = target ? gg.target : vision ? gg.projector : gg.draft;
        require(layout != GGLayout::None, "Missing GGUF matrix layout");
        const bool tiled = layout == GGLayout::Q8Tiles;
        // Native TP divides the concatenated output. Head-sharded tiles
        // divide each constituent (Q/K/V, gate/up) independently.
        split = split && peer && (target || tiled);
        int n = 0;
        for (auto &part : parts)
            n += part.second;
        const int local = split ? n / 2 : n;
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
                if (tiled) {
                    rows = split ? width / 2 : width;
                    first = rank * rows;
                    dst = base ? base + offset * stride : nullptr;
                    offset += rows;
                } else {
                    first = std::max(0, rank * local - offset);
                    rows = std::min(width, (rank + 1) * local - offset) - first;
                    offset += width;
                    if (rows <= 0)
                        continue;
                    dst = alloc.take<uint8_t>(rows * stride);
                    if (!base)
                        base = dst;
                    if (dst)
                        (rank ? other->gg : gg).parts.emplace(dst, GGPart{t.type, rows, k});
                }
                int rope = 0;
                if (name.ends_with(".attn_q") || name.ends_with(".attn_k"))
                    rope = target ? D : vision ? 96 : 0;
                importRows(t, first, rows, k, dst, rank, rope, layout);
            }
        }
        return m;
    }
    void planGG(Model &m, bool hasDraft) {
        auto &e = files.target->tensor("token_embd.weight", {Vocab, H});
        // Embeddings always use the original block order, even with tiled projections.
        gg.embedding = e.type;
        const bool remote = hasDraft && gg.target == GGLayout::Q8Tiles;
        auto &where = remote ? *peer : arena;
        m.embed = reinterpret_cast<B *>(where.take<uint8_t>(e.bytes));
        importRows(e, 0, Vocab, H, m.embed, remote, 0, GGLayout::Native);
        auto head = ggMatrix(*files.target, H, {{"output", Vocab}}, gg.target == GGLayout::Q8Tiles);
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
            auto qkv = ggMatrix(r, H, {{p + "attn_q", Q}, {p + "attn_k", DraftKV}, {p + "attn_v", DraftKV}});
            assign(qkv, l.qkv, l.otherQkv);
            if (qkv.w && gg.draft == GGLayout::Native) {
                auto type = r.tensor(p + "attn_q.weight", {Q, H}).type;
                size_t bytes = gguf::rowBytes(type, H) * Q;
                l.packedKv = reinterpret_cast<B *>(qkv.w + Allocation::aligned(bytes));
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
        std::sort(jobs.begin(), jobs.end(),
                  [](const Job &a, const Job &b) { return a.fd != b.fd ? a.fd < b.fd : a.offset < b.offset; });
        // Balance the PCIe links even if whole tensors were stored consecutively by rank.
        std::vector<const Job *> queue[2];
        for (auto &job : jobs)
            queue[job.rank].push_back(&job);
        std::atomic<size_t> next[2]{};
        const bool dual = !queue[1].empty();
        std::atomic<bool> failed{false};
        // Mapped Q8 transfers need only a few readers per PCIe link.
        // Bound the pinned footprint even on hosts with many cores.
        const bool mapped = gg.target == GGLayout::Q8Tiles || gg.draft == GGLayout::Q8Tiles ||
                            gg.projector == GGLayout::Q8Tiles;
        const int threads = files.target || files.assistant ? std::min(c.threads, 8) : c.threads;
        const size_t pinnedBytes = 2 * WindowBytes * threads;
        char *mem = nullptr;
        if (c.cpu)
            mem = new char[pinnedBytes];
        else
            GPU(cudaHostAlloc((void **)&mem, pinnedBytes,
                              cudaHostAllocPortable | (mapped ? cudaHostAllocMapped : 0)));
        std::vector<std::jthread> workers;
        for (int i = 0; i < threads; i++)
            workers.emplace_back([&, i] {
                cudaStream_t streams[2][2]{};
                int previous[2] = {-1, -1};
                auto select = [&](int r) { GPU(cudaSetDevice(r ? c.peer : c.device)); };
                for (int b = 0; !failed; b ^= 1) {
                    int r = dual ? (i & 1) : 0;
                    size_t idx = next[r]++;
                    if (idx >= queue[r].size()) {
                        if (!dual)
                            break;
                        r ^= 1;
                        idx = next[r]++;
                        if (idx >= queue[r].size())
                            break;
                    }
                    auto &j = *queue[r][idx];
                    auto *buf = mem + (2 * i + b) * WindowBytes;
                    if (!c.cpu) {
                        if (previous[b] >= 0) {
                            select(previous[b]);
                            GPU(cudaStreamSynchronize(streams[previous[b]][b]));
                        }
                        select(j.rank);
                        previous[b] = j.rank;
                        if (!streams[j.rank][b])
                            GPU(cudaStreamCreateWithFlags(&streams[j.rank][b], cudaStreamNonBlocking));
                    } else if (!j.expand) {
                        if (!readAt(j.fd, j.dst, j.bytes, j.offset))
                            failed = true;
                        continue;
                    }
                    bool convert =
                        j.cols && (j.layout == GGLayout::None || (j.layout == GGLayout::Native && j.rope));
                    auto *input = buf + (convert ? WindowBytes / 2 : 0);
                    if (!readAt(j.fd, input, j.bytes, j.offset)) {
                        failed = true;
                        break;
                    }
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
#ifdef FASTMUSE_SM75
                    if (j.layout == GGLayout::Q8Tiles) {
                        loadQ8(buf, j.dst, j.bytes, j.cols, j.rope, streams[j.rank][b]);
                        continue;
                    }
#endif
                    size_t bytes = convert ? prepareGG(j, buf) : j.bytes * (j.expand ? 2 : 1);
                    if (c.cpu)
                        memcpy(j.dst, buf, bytes);
                    else if (j.outCols)
                        GPU(cudaMemcpy2DAsync(j.dst, j.outCols * 2, buf, j.cols * 2, j.cols * 2,
                                              bytes / (j.cols * 2), cudaMemcpyHostToDevice,
                                              streams[j.rank][b]));
                    else
                        GPU(cudaMemcpyAsync(j.dst, buf, bytes, cudaMemcpyHostToDevice, streams[j.rank][b]));
                }
                for (int r = 0; r < 2; r++)
                    for (auto stream : streams[r])
                        if (stream) {
                            select(r);
                            GPU(cudaStreamSynchronize(stream));
                            GPU(cudaStreamDestroy(stream));
                        }
            });
        workers.clear();
        if (c.cpu)
            delete[] mem;
        else
            GPU(cudaFreeHost(mem));
        require(!failed, "Weight read failed");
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
    Import loader(arena, other, d, files);
    File a, b, draft;
#ifdef FASTMUSE_SM75
    loader.w8a8 = d.w8a8;
#endif
    if (!files.target) {
        loader.open(a, std::string(c.model) + "/model-00001-of-00002.safetensors");
        loader.open(b, std::string(c.model) + "/model-00002-of-00002.safetensors");
    }
    if (c.draft && !files.assistant) {
        require(meta::validateConfig(c.draft, true) >= c.context, "Context exceeds draft limit");
        loader.open(draft, std::string(c.draft) + "/model.safetensors");
    }
    auto plan = [&] {
        if (files.target)
            loader.planGG(d.model, c.draft != nullptr);
        else
            loader.plan(d.model, d.sent != nullptr, c.draft != nullptr);
        if (files.projector)
            loader.planProjector(d.vision);
        else if (c.media)
            loader.visionWeights(d.vision);
        if (files.assistant)
            loader.planAssistant(d.draft);
        else if (c.draft)
            loader.draftWeights(d.draft, d.sent != nullptr);
    };
    plan();
    auto reserve = [&](Allocation &a) {
        if (files.target || files.assistant) {
            size_t available, total;
            GPU(cudaMemGetInfo(&available, &total));
            require(a.used <= available, "Insufficient GPU memory for GGUF weights");
        }
        a.reserve();
    };
    reserve(arena);
    if (c.peer >= 0) {
        GPU(cudaSetDevice(c.peer));
        reserve(other);
        GPU(cudaSetDevice(c.device));
    }
    plan();
    loader.transfer(c);
}
} // namespace fastmuse
