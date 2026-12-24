#include "core.h"
#include "metadata.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <thread>
#include <map>

namespace fastmuse {
namespace {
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
};
struct Import {
    std::map<std::string, Tensor> entries;
    std::vector<Job> jobs;
    Allocation &arena;
    Allocation *peer;
    bool w8a8 = false;
    explicit Import(Allocation &a, Allocation *b) : arena(a), peer(b) {}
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
        constexpr size_t chunk = 8u << 20;
        size_t boundary = other ? split : e.size;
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
    void transfer(const Config &c, int rank) {
        std::sort(jobs.begin(), jobs.end(),
                  [](const Job &a, const Job &b) { return a.fd != b.fd ? a.fd < b.fd : a.offset < b.offset; });
        std::vector<Job> work;
        for (auto j : jobs)
            if (j.rank == rank)
                work.push_back(j);
        std::atomic<size_t> next{0};
        std::atomic<bool> failed{false};
        constexpr size_t stride = 8u << 20;
        char *mem = nullptr;
        if (c.cpu)
            mem = new char[2 * stride * c.threads];
        else
            GPU(cudaMallocHost((void **)&mem, 2 * stride * c.threads));
        std::vector<std::jthread> workers;
        for (int i = 0; i < c.threads; i++)
            workers.emplace_back([&, i] {
                if (!c.cpu)
                    GPU(cudaSetDevice(rank ? c.peer : c.device));
                cudaStream_t streams[2];
                if (!c.cpu)
                    for (auto &s : streams)
                        GPU(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
                for (int b = 0; !failed; b ^= 1) {
                    size_t idx = next++;
                    if (idx >= work.size())
                        break;
                    auto &j = work[idx];
                    auto *buf = mem + (2 * i + b) * stride;
                    if (!c.cpu)
                        GPU(cudaStreamSynchronize(streams[b]));
                    else if (!j.expand) {
                        if (!readAt(j.fd, j.dst, j.bytes, j.offset))
                            failed = true;
                        continue;
                    }
                    if (!readAt(j.fd, buf, j.bytes, j.offset)) {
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
                    if (c.cpu)
                        memcpy(j.dst, buf, j.bytes * 2);
                    else
                        GPU(cudaMemcpyAsync(j.dst, buf, j.bytes * (j.expand ? 2 : 1), cudaMemcpyHostToDevice,
                                            streams[b]));
                }
                if (!c.cpu)
                    for (auto &s : streams) {
                        GPU(cudaStreamSynchronize(s));
                        GPU(cudaStreamDestroy(s));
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
void load(const Config &c, Device &d, Allocation &arena, Allocation &other) {
    if (c.draft)
        require(meta::validateConfig(c.draft, true) >= c.context, "Context exceeds draft limit");
    Import loader(arena, c.peer >= 0 ? &other : nullptr);
#ifdef FASTMUSE_SM75
    loader.w8a8 = d.w8a8;
#endif
    File a, b, draft;
    loader.open(a, std::string(c.model) + "/model-00001-of-00002.safetensors");
    loader.open(b, std::string(c.model) + "/model-00002-of-00002.safetensors");
    if (c.draft)
        loader.open(draft, std::string(c.draft) + "/model.safetensors");
    auto plan = [&] {
        loader.plan(d.model, d.sent != nullptr, c.draft != nullptr);
        if (c.media)
            loader.visionWeights(d.vision);
        if (c.draft)
            loader.draftWeights(d.draft, d.sent != nullptr);
    };
    plan();
    arena.reserve();
    if (c.peer >= 0) {
        GPU(cudaSetDevice(c.peer));
        other.reserve();
        GPU(cudaSetDevice(c.device));
    }
    plan();
    loader.transfer(c, 0);
    if (c.peer >= 0)
        loader.transfer(c, 1);
}
} // namespace fastmuse
