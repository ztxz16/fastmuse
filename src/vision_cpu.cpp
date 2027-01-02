#include "core.h"
#include "cache_config.h"
#include "cpu_vision_config.h"
#include <cblas.h>
#include <numa.h>
#include <pthread.h>
#include <sched.h>
#include <algorithm>
#include <atomic>
#include <barrier>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

extern "C" void openblas_set_num_threads(int);

namespace fastmuse {
namespace {
constexpr int W = VisionWidth;
constexpr int Depth = VisionDepth;
constexpr int RopeDim = 48;
constexpr int Heads = 16;
constexpr int HeadDim = 96;
constexpr int PosTable = 4096;
constexpr float AttScale = 0.10206207261596575f;

#if FASTMUSE_CPU_VISION_BF16_STORAGE
using StoredWeight = B;
constexpr bool bf16Storage = true;
#else
using StoredWeight = float;
constexpr bool bf16Storage = false;
#endif
static_assert(size_t(3 * W) * W <= VisionMaxMatrix && size_t(VisionMLP) * W <= VisionMaxMatrix &&
              size_t(Q) * (4 * W) <= VisionMaxMatrix && size_t(Q) * Q <= VisionMaxMatrix &&
              size_t(H) * Q == VisionMaxMatrix);
inline float toFloat(float x) { return x; }
inline float toFloat(B x) { return std::bit_cast<float>(uint32_t(std::bit_cast<uint16_t>(x)) << 16); }
inline B bf(float x) {
    uint32_t u = std::bit_cast<uint32_t>(x);
    return std::bit_cast<B>(uint16_t((u + 32767 + ((u >> 16) & 1)) >> 16));
}
inline float roundBf(float x) {
    uint32_t u = std::bit_cast<uint32_t>(x);
    u = (u + 32767 + ((u >> 16) & 1)) & 0xffff0000u;
    return std::bit_cast<float>(u);
}
inline float fastErf(float x) {
    float ax = std::fabs(x);
    float t = 1.f / (1.f + 0.3275911f * ax);
    float poly = (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t +
                   0.254829592f) *
                  t);
    float r = 1.f - poly * std::exp(-ax * ax);
    return x >= 0.f ? r : -r;
}
inline std::pair<int, int> slice(int total, int tid, int count) {
    int q = total / count, r = total % count;
    int a = tid * q + std::min(tid, r);
    return {a, a + q + (tid < r ? 1 : 0)};
}

struct NumaBuf {
    void *p = nullptr;
    size_t bytes = 0;
    void alloc(size_t b, int node) {
        bytes = (b + 4095) & ~size_t(4095);
        p = numa_alloc_onnode(bytes, node);
        if (!p)
            throw std::bad_alloc();
        memset(p, 0, bytes);
    }
    template <typename T> T *as() { return static_cast<T *>(p); }
    ~NumaBuf() {
        if (p)
            numa_free(p, bytes);
    }
    NumaBuf() = default;
    NumaBuf(const NumaBuf &) = delete;
    NumaBuf &operator=(const NumaBuf &) = delete;
};

template <typename T> struct Slab {
    NumaBuf mem;
    size_t cap = 0, used = 0;
    void init(size_t elements, int node) {
        mem.alloc(elements * sizeof(T), node);
        cap = elements;
        used = 0;
    }
    T *take(size_t n) {
        n = (n + 63) & ~size_t(63);
        if (used + n > cap)
            throw std::runtime_error("CPU vision slab overflow");
        T *p = mem.as<T>() + used;
        used += n;
        return p;
    }
};

enum JobKind { J_LN = 0, J_LINEAR, J_ADDPOS, J_ROPE, J_ATTN, J_FOLD, J_PATCHES };

struct Job {
    int kind = 0;
    int n = 0, h = 0, w = 0, N = 0, K = 0;
    int hArg = 0, wArg = 0, heightPx = 0, widthPx = 0, scoreStride = 0;
    bool gelu = false, local = false;
    const float *in = nullptr, *res = nullptr, *table = nullptr;
    const StoredWeight *weight = nullptr, *bias = nullptr, *lnW = nullptr, *lnB = nullptr, *position = nullptr;
    float *x = nullptr, *y = nullptr, *gemmOut = nullptr, *dst = nullptr, *resOut = nullptr,
          *scores = nullptr, *weightTmp = nullptr;
    const unsigned char *pixels = nullptr;
    B *outBf = nullptr;
};

static void execJob(const Job &j, int tid, int T) {
    switch (j.kind) {
    case J_LN: {
        auto [r0, r1] = slice(j.n, tid, T);
        const float *x = j.in;
        const StoredWeight *w = j.lnW, *b = j.lnB;
        float *y = j.y;
        for (int r = r0; r < r1; ++r) {
            const float *xr = x + size_t(r) * W;
            float s = 0, sq = 0;
#pragma omp simd reduction(+ : s, sq)
            for (int k = 0; k < W; ++k) {
                s += xr[k];
                sq += xr[k] * xr[k];
            }
            float mean = s / W;
            float var = std::max(0.f, sq / W - mean * mean);
            float inv = 1.f / std::sqrt(var + 1.e-5f);
            float *yr = y + size_t(r) * W;
#pragma omp simd
            for (int k = 0; k < W; ++k)
                yr[k] = roundBf((xr[k] - mean) * inv * toFloat(w[k]) + toFloat(b[k]));
        }
        return;
    }
    case J_LINEAR: {
        auto [c0, c1] = slice(j.N, tid, T);
        int nc = c1 - c0;
        if (nc <= 0)
            return;
#if FASTMUSE_CPU_VISION_BF16_STORAGE
        float *weight = j.weightTmp + size_t(c0) * j.K;
        const StoredWeight *src = j.weight + size_t(c0) * j.K;
        size_t count = size_t(nc) * j.K;
#pragma omp simd
        for (size_t i = 0; i < count; ++i)
            weight[i] = toFloat(src[i]);
#else
        const float *weight = j.weight + size_t(c0) * j.K;
#endif
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, j.n, nc, j.K, 1.0f, j.in, j.K, weight,
                    j.K, 0.0f, j.gemmOut + c0, j.N);
        const StoredWeight *bias = j.bias;
        const float *res = j.res;
        bool gelu = j.gelu;
        for (int r = 0; r < j.n; ++r) {
            const float *g = j.gemmOut + size_t(r) * j.N + c0;
            const StoredWeight *bs = bias ? bias + c0 : nullptr;
            const float *rr = res ? res + size_t(r) * j.N + c0 : nullptr;
            float *d = j.dst ? j.dst + size_t(r) * j.N + c0 : nullptr;
            B *ob = j.outBf ? j.outBf + size_t(r) * j.N + c0 : nullptr;
            if (ob) {
                for (int k = 0; k < nc; ++k)
                    ob[k] = bf(roundBf(g[k]));
            } else {
#pragma omp simd
                for (int k = 0; k < nc; ++k) {
                    float v = g[k];
                    if (bs)
                        v += toFloat(bs[k]);
                    if (gelu)
                        v = 0.5f * v * (1.f + fastErf(v * 0.70710678118f));
                    if (rr)
                        v += rr[k];
                    d[k] = roundBf(v);
                }
            }
        }
        return;
    }
    case J_ADDPOS: {
        auto [r0, r1] = slice(j.n, tid, T);
        const StoredWeight *table = j.position;
        float *x = j.x;
        int hArg = j.hArg, wArg = j.wArg;
        for (int r = r0; r < r1; ++r) {
            float u = (r % hArg + .5f) * 32.f / hArg - .5f;
            float v = (r / hArg + .5f) * 32.f / wArg - .5f;
            int left = int(floorf(u)), top = int(floorf(v));
            float *row = x + size_t(r) * W;
#pragma omp simd
            for (int k = 0; k < W; ++k) {
                float f = 0;
                for (int y = top; y <= top + 1; ++y)
                    for (int a = left; a <= left + 1; ++a)
                        if (y >= 0 && y < 32 && a >= 0 && a < 32)
                            f += toFloat(table[(y * 32 + a) * W + k]) * (1.f - fabsf(a - u)) *
                                 (1.f - fabsf(y - v));
                row[k] = roundBf(row[k] + f);
            }
        }
        return;
    }
    case J_ROPE: {
        auto [r0, r1] = slice(j.n, tid, T);
        float *qkv = j.x;
        const float *table = j.table; // cos table, sin table follows in second half of allocation
        const float *sinTable = j.table + 24 * PosTable;
        int width = j.w;
        for (int r = r0; r < r1; ++r) {
            float *row = qkv + size_t(r) * W * 3;
            int c1 = r % width, c2 = r / width;
            for (int i = 0; i < W; ++i) {
                int d = i % RopeDim;
                int k = (i / RopeDim) * 96 + d;
                int posIdx = (d < 24 ? c1 : c2);
                float co, si;
                if (posIdx < PosTable) {
                    co = table[(d % 24) * PosTable + posIdx];
                    si = sinTable[(d % 24) * PosTable + posIdx];
                } else {
                    float angle = float(1 + posIdx) / powf(10000.f, float(d % 24) / 24.f);
                    co = cosf(angle);
                    si = sinf(angle);
                }
                float a = row[k], b = row[k + 48];
                row[k] = roundBf(a * co - b * si);
                row[k + 48] = roundBf(a * si + b * co);
            }
        }
        return;
    }
    case J_ATTN: {
        float *allScores = j.scores;
        int stride = j.scoreStride;
        const float *qkv = j.in;
        float *out = j.dst;
        int h = j.h, w = j.w, n = j.n, tasks = Heads * n;
        bool local = j.local;
        float *sc = allScores + size_t(tid) * stride;
        auto [t0, t1] = slice(tasks, tid, T);
        for (int t = t0; t < t1; ++t) {
            int hd = t / n, r = t % n;
            float q[HeadDim];
            const float *qr = qkv + size_t(r) * 3 * W + hd * HeadDim;
#pragma omp simd
            for (int c = 0; c < HeadDim; ++c)
                q[c] = qr[c];
            int x0 = 0, y0 = 0, nx = w, ny = h;
            if (local) {
                x0 = r % w / 32 * 32;
                y0 = r / w / 32 * 32;
                nx = std::min(w - x0, 32);
                ny = std::min(h - y0, 32);
            }
            int count = 0;
            float mx = -INFINITY;
            for (int yy = y0; yy < y0 + ny; ++yy) {
                for (int xx = x0; xx < x0 + nx; ++xx) {
                    int p = yy * w + xx;
                    const float *kr = qkv + size_t(p) * 3 * W + W + hd * HeadDim;
                    float dot = 0;
#pragma omp simd reduction(+ : dot)
                    for (int c = 0; c < HeadDim; ++c)
                        dot += q[c] * kr[c];
                    float s = dot * AttScale;
                    sc[count++] = s;
                    mx = std::max(mx, s);
                }
            }
            float den = 0;
            for (int i = 0; i < count; ++i) {
                float e = expf(sc[i] - mx);
                sc[i] = e;
                den += e;
            }
            float acc[HeadDim] = {};
            int idx = 0;
            for (int yy = y0; yy < y0 + ny; ++yy) {
                for (int xx = x0; xx < x0 + nx; ++xx) {
                    int p = yy * w + xx;
                    const float *vr = qkv + size_t(p) * 3 * W + 2 * W + hd * HeadDim;
                    float wt = sc[idx++];
#pragma omp simd
                    for (int c = 0; c < HeadDim; ++c)
                        acc[c] += vr[c] * wt;
                }
            }
            float *dst = out + size_t(r) * W + hd * HeadDim;
#pragma omp simd
            for (int c = 0; c < HeadDim; ++c)
                dst[c] = roundBf(acc[c] / den);
        }
        return;
    }
    case J_FOLD: {
        auto [p0, p1] = slice(j.h * j.w, tid, T);
        int mergedW = j.w / 2;
        const float *src = j.in;
        float *dst = j.dst;
        for (int p = p0; p < p1; ++p) {
            int r = p / j.w, c = p % j.w;
            size_t base = (size_t(r / 2) * mergedW + c / 2) * 4 * W + (r % 2) * 2 + (c % 2);
            const float *s = src + size_t(p) * W;
#pragma omp simd
            for (int k = 0; k < W; ++k)
                dst[base + 4 * k] = s[k];
        }
        return;
    }
    case J_PATCHES: {
        int n = j.h * j.w, widthPx = j.widthPx, heightPx = j.heightPx;
        const unsigned char *pixels = j.pixels;
        float *out = j.dst;
        auto [r0, r1] = slice(n, tid, T);
        for (int id = r0; id < r1; ++id) {
            float *dstRow = out + size_t(id) * Patch;
            for (int i = 0; i < Patch; ++i) {
                int plane = i / 196;
                int r = (id / j.w) * 14 + (i % 196) / 14, c = (id % j.w) * 14 + i % 14;
                auto px = pixels[((plane / 3 * heightPx + r) * widthPx + c) * 3 + plane % 3];
                dstRow[i] = roundBf(float(px) * (2.f / 255.f) - 1.f);
            }
        }
        return;
    }
    }
}

struct Pool {
    int count;
    bool pin;
    std::vector<int> cpus;
    std::vector<std::thread> threads;
    std::barrier<> bar;
    std::mutex m;
    std::condition_variable cvStart, cvDone, cvReady;
    uint64_t jobGen = 0, doneGen = 0;
    int ready = 0;
    bool stop = false;
    Job job{};
    std::atomic<int> affinityErr{0};

    Pool(int n, std::vector<int> c, bool bind) : count(n), pin(bind), cpus(std::move(c)), bar(n) {
        threads.reserve(count);
        for (int i = 0; i < count; ++i)
            threads.emplace_back([this, i] { loop(i); });
        std::unique_lock<std::mutex> lk(m);
        cvReady.wait(lk, [&] { return ready == count; });
    }
    ~Pool() {
        {
            std::lock_guard<std::mutex> lk(m);
            stop = true;
            cvStart.notify_all();
        }
        for (auto &t : threads)
            t.join();
    }
    void loop(int tid) {
        openblas_set_num_threads(1);
        float a = 1.f, b = 1.f, c = 0.f;
        cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, 1, 1, 1, 1.f, &a, 1, &b, 1, 0.f, &c, 1);
        if (pin) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(cpus[tid], &set);
            if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0)
                affinityErr++;
        }
        {
            std::lock_guard<std::mutex> lk(m);
            ++ready;
            cvReady.notify_one();
        }
        uint64_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(m);
                cvStart.wait(lk, [&] { return stop || jobGen != seen; });
                if (stop)
                    return;
                seen = jobGen;
            }
            execJob(job, tid, count);
            bar.arrive_and_wait();
            if (tid == 0) {
                std::lock_guard<std::mutex> lk(m);
                doneGen = seen;
                cvDone.notify_one();
            }
        }
    }
    void run(const Job &j) {
        {
            std::lock_guard<std::mutex> lk(m);
            job = j;
            ++jobGen;
            cvStart.notify_all();
        }
        std::unique_lock<std::mutex> lk(m);
        cvDone.wait(lk, [&] { return doneGen == jobGen; });
    }
};

struct LayerW {
    StoredWeight *ln1w, *ln1b, *ln2w, *ln2b;
    StoredWeight *qkvW, *qkvB, *projW, *projB, *fc1W, *fc1B, *fc2W, *fc2B;
};

struct CpuVision {
    Config cfg{};
    bool ij = false;
    int limit = 0, maxPatches = 0, threads = 0;
    std::vector<int> cpus;
    std::string cpuSpec;
    std::unique_ptr<Pool> pool;
    std::mutex callMutex;

    Slab<StoredWeight> wslab;
    Slab<float> wk;
    NumaBuf ropeMem;
    StoredWeight *embedding, *pos, *preW, *preB, *postW, *postB;
    LayerW layer[Depth];
    StoredWeight *adapter1W, *adapter2W, *projectW;
    float *hidden, *normal, *packed, *att, *mid, *foldBuf, *gemmTmp, *scores;
    float *weightTmp = nullptr;
    B *pinnedOut = nullptr;

    ~CpuVision() {
        pool.reset();
        if (pinnedOut)
            cudaFreeHost(pinnedOut);
    }

    void runLn(const float *x, float *y, const StoredWeight *w, const StoredWeight *b, int n) {
        Job j{};
        j.kind = J_LN;
        j.n = n;
        j.in = x;
        j.y = y;
        j.lnW = w;
        j.lnB = b;
        pool->run(j);
    }

    void runLinear(const float *in, const StoredWeight *weight, const StoredWeight *bias, float *gemmOut,
                   float *dst, const float *res, bool gelu, int rows, int N, int K, B *outBf = nullptr) {
#if FASTMUSE_CPU_VISION_BF16_STORAGE
        if (size_t(N) * size_t(K) > VisionMaxMatrix)
            throw std::runtime_error("CPU vision weight exceeds conversion scratch");
#endif
        Job j{};
        j.kind = J_LINEAR;
        j.n = rows;
        j.N = N;
        j.K = K;
        j.in = in;
        j.weight = weight;
        j.weightTmp = weightTmp;
        j.bias = bias;
        j.gemmOut = gemmOut;
        j.dst = dst;
        j.res = res;
        j.gelu = gelu;
        j.outBf = outBf;
        pool->run(j);
    }

    void init(const Config &c, bool ijPos,
              const std::function<void(const std::string &, const std::vector<int> &, float *)> &reader,
              const std::function<void(const std::string &, const std::vector<int> &, B *)> &readerBf) {
        cfg = c;
        ij = ijPos;
        limit = c.media;
        int maxMerged = std::min(limit, MaxImageTokens);
        maxPatches = maxMerged * 4;

        int numaNode = c.cpuVisionNuma;
        bool bind = c.cpuVisionCpus != nullptr;
        if (bind) {
            cpus = parseCpuVisionCpus(c.cpuVisionCpus);
            if (cpus.empty())
                throw std::runtime_error("CPU vision CPU list is empty");
            threads = int(cpus.size());
            cpuSpec = c.cpuVisionCpus;
        } else {
            threads = std::max(1, c.cpuVisionThreads);
            if (numa_available() >= 0) {
                auto *mask = numa_allocate_cpumask();
                if (mask) {
                    if (numa_node_to_cpus(numaNode, mask) == 0)
                        for (unsigned i = 0; i < mask->size && int(cpus.size()) < threads && i < CPU_SETSIZE; ++i)
                            if (numa_bitmask_isbitset(mask, i))
                                cpus.push_back(int(i));
                    numa_free_cpumask(mask);
                }
            }
            bind = !cpus.empty();
            if (bind)
                threads = int(cpus.size());
            cpuSpec = bind ? "auto" : "unbound";
        }
        openblas_set_num_threads(1);
        pool = std::make_unique<Pool>(threads, cpus, bind);

        wslab.init(cachecfg::cpuVisionWeightElements(), numaNode);

        auto read = [&](const std::string &name, const std::vector<int> &shape, StoredWeight *dst) {
#if FASTMUSE_CPU_VISION_BF16_STORAGE
            readerBf(name, shape, dst);
#else
            reader(name, shape, dst);
#endif
        };
        auto loadMat = [&](const std::string &name, int n, int k) {
            StoredWeight *p = wslab.take(size_t(n) * k);
            read(name, {n, k}, p);
            return p;
        };
        auto loadVec = [&](const std::string &name, int n) {
            StoredWeight *p = wslab.take(n);
            read(name, {n}, p);
            return p;
        };

        const std::string root = "model.vision_tower.";
        embedding = loadMat(root + "patch_embedder.patch_embedding.weight", W, Patch);
        pos = loadMat(root + "patch_embedder.position_embedding_table.weight", 1024, W);
        preW = loadVec(root + "ln_pre.weight", W);
        preB = loadVec(root + "ln_pre.bias", W);
        postW = loadVec(root + "ln_post.weight", W);
        postB = loadVec(root + "ln_post.bias", W);
        for (int i = 0; i < Depth; ++i) {
            std::string p = root + "layers." + std::to_string(i) + ".";
            auto &l = layer[i];
            l.ln1w = loadVec(p + "norm1.weight", W);
            l.ln1b = loadVec(p + "norm1.bias", W);
            l.ln2w = loadVec(p + "norm2.weight", W);
            l.ln2b = loadVec(p + "norm2.bias", W);
            l.qkvW = wslab.take(size_t(3 * W) * W);
            l.qkvB = wslab.take(3 * W);
            StoredWeight *dw = l.qkvW, *db = l.qkvB;
            for (const char *name : {"q_proj", "k_proj", "v_proj"}) {
                std::string key = p + "attn." + name;
                read(key + ".weight", {W, W}, dw);
                read(key + ".bias", {W}, db);
                dw += size_t(W) * W;
                db += W;
            }
            l.projW = loadMat(p + "attn.proj.weight", W, W);
            l.projB = loadVec(p + "attn.proj.bias", W);
            l.fc1W = loadMat(p + "mlp.fc1.weight", VisionMLP, W);
            l.fc1B = loadVec(p + "mlp.fc1.bias", VisionMLP);
            l.fc2W = loadMat(p + "mlp.fc2.weight", W, VisionMLP);
            l.fc2B = loadVec(p + "mlp.fc2.bias", W);
        }
        adapter1W = loadMat("model.vision_adapter.fc1.weight", Q, 4 * W);
        adapter2W = loadMat("model.vision_adapter.fc2.weight", Q, Q);
        projectW = loadMat("model.vision_projection.weight", H, Q);

        size_t workFloats = cachecfg::cpuVisionWorkspaceElements(c.media, threads, bf16Storage);
        wk.init(workFloats, numaNode);
        size_t cur = 0;
        auto wtake = [&](size_t n) {
            n = (n + 63) & ~size_t(63);
            if (cur + n > workFloats)
                throw std::runtime_error("CPU vision workspace slab overflow");
            float *p = wk.mem.as<float>() + cur;
            cur += n;
            return p;
        };
        hidden = wtake(size_t(maxPatches) * W);
        normal = wtake(size_t(maxPatches) * W);
        packed = wtake(size_t(maxPatches) * 3 * W);
        att = wtake(size_t(maxPatches) * W);
        mid = wtake(size_t(maxPatches) * VisionMLP);
        foldBuf = wtake(size_t(maxPatches) * W);
        gemmTmp = wtake(std::max(size_t(maxPatches) * W, size_t(maxMerged) * H));
        scores = wtake(size_t(threads) * maxPatches);
#if FASTMUSE_CPU_VISION_BF16_STORAGE
        weightTmp = wtake(VisionMaxMatrix);
#endif

        size_t pinnedBytes = cachecfg::cpuVisionPinnedBytes(c.media);
        if (!c.prefix)
            GPU(cudaHostAlloc(reinterpret_cast<void **>(&pinnedOut), pinnedBytes, cudaHostAllocDefault));

        ropeMem.alloc(cachecfg::cpuVisionRopeBytes(), numaNode);
        float *ct = ropeMem.as<float>(), *st = ct + 24 * PosTable;
        for (int d = 0; d < 24; ++d) {
            float denom = powf(10000.f, float(d) / 24.f);
            for (int pos = 0; pos < PosTable; ++pos) {
                float angle = float(1 + pos) / denom;
                ct[d * PosTable + pos] = cosf(angle);
                st[d * PosTable + pos] = sinf(angle);
            }
        }

        if (pool->affinityErr.load() != 0)
            fprintf(stderr, "fastmuse: warning: %d CPU vision worker affinity calls failed\n",
                    pool->affinityErr.load());

        // Warm every kernel and library path before the allocation firewall seals.
        std::vector<B> warmOut(size_t(64) * H);
        std::vector<unsigned char> dummy(size_t(2) * 56 * 56 * 3, 128);
        compute(dummy.data(), 28, 28, warmOut.data());
        compute(dummy.data(), 56, 56, warmOut.data());
        if (pinnedOut) {
            void *devTmp = nullptr;
            GPU(cudaMalloc(&devTmp, pinnedBytes));
            GPU(cudaMemcpyAsync(devTmp, pinnedOut, pinnedBytes, cudaMemcpyHostToDevice, 0));
            GPU(cudaStreamSynchronize(0));
            GPU(cudaFree(devTmp));
        }
    }

    int compute(const unsigned char *pair, int height, int width, B *dst) {
        if (height <= 0 || width <= 0 || height % 28 || width % 28)
            throw std::runtime_error("CPU vision image dimensions must be positive multiples of 28");
        int h = height / 14, w = width / 14;
        int merged = (h / 2) * (w / 2);
        if (merged > limit)
            throw std::runtime_error("CPU vision merged tokens exceed media budget");

        int n = h * w;
        Job jp{};
        jp.kind = J_PATCHES;
        jp.h = h;
        jp.w = w;
        jp.heightPx = height;
        jp.widthPx = width;
        jp.pixels = pair;
        jp.dst = foldBuf;
        pool->run(jp);

        runLinear(foldBuf, embedding, nullptr, normal, normal, nullptr, false, n, W, Patch);

        Job jpos{};
        jpos.kind = J_ADDPOS;
        jpos.n = n;
        jpos.hArg = ij ? w : h;
        jpos.wArg = ij ? h : w;
        jpos.x = normal;
        jpos.position = pos;
        pool->run(jpos);

        runLn(normal, hidden, preW, preB, n);

        for (int i = 0; i < Depth; ++i) {
            const auto &l = layer[i];
            runLn(hidden, normal, l.ln1w, l.ln1b, n);
            runLinear(normal, l.qkvW, l.qkvB, packed, packed, nullptr, false, n, 3 * W, W);

            Job jr{};
            jr.kind = J_ROPE;
            jr.n = n;
            jr.w = w;
            jr.x = packed;
            jr.table = ropeMem.as<float>();
            pool->run(jr);

            Job ja{};
            ja.kind = J_ATTN;
            ja.h = h;
            ja.w = w;
            ja.n = n;
            ja.local = (i % 4 != 3 && i != 49);
            ja.in = packed;
            ja.dst = att;
            ja.scores = scores;
            ja.scoreStride = maxPatches;
            pool->run(ja);

            runLinear(att, l.projW, l.projB, gemmTmp, hidden, hidden, false, n, W, W);
            runLn(hidden, normal, l.ln2w, l.ln2b, n);
            runLinear(normal, l.fc1W, l.fc1B, mid, mid, nullptr, true, n, VisionMLP, W);
            runLinear(mid, l.fc2W, l.fc2B, gemmTmp, hidden, hidden, false, n, W, VisionMLP);
        }
        runLn(hidden, normal, postW, postB, n);

        Job jf{};
        jf.kind = J_FOLD;
        jf.h = h;
        jf.w = w;
        jf.in = normal;
        jf.dst = foldBuf;
        pool->run(jf);

        runLinear(foldBuf, adapter1W, nullptr, mid, mid, nullptr, true, merged, Q, 4 * W);
        runLinear(mid, adapter2W, nullptr, packed, packed, nullptr, true, merged, Q, Q);
        runLinear(packed, projectW, nullptr, gemmTmp, nullptr, nullptr, false, merged, H, Q, dst);
        return merged;
    }
};

CpuVision *g_cpuVision = nullptr;
std::unique_ptr<CpuVision> g_cpuVisionOwner;
} // namespace

void cpuVisionLoad(const Config &c, bool ijPositions,
                   const std::function<void(const std::string &, const std::vector<int> &, float *)> &reader,
                   const std::function<void(const std::string &, const std::vector<int> &, B *)> &readerBf) {
    if (g_cpuVision) {
        const auto &old = g_cpuVision->cfg;
        if (old.media != c.media || old.cpuVisionNuma != c.cpuVisionNuma || old.cpuVisionThreads != c.cpuVisionThreads ||
            std::string_view(old.cpuVisionCpus ? old.cpuVisionCpus : "") !=
                std::string_view(c.cpuVisionCpus ? c.cpuVisionCpus : "") ||
            std::string_view(old.model ? old.model : "") != std::string_view(c.model ? c.model : ""))
            throw std::runtime_error("CPU vision is already initialized with a different model or configuration");
        return;
    }
    auto start = std::chrono::steady_clock::now();
    auto v = std::make_unique<CpuVision>();
    v->init(c, ijPositions, reader, readerBf);
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    g_cpuVision = v.get();
    g_cpuVisionOwner = std::move(v);
    const double workspaceMiB =
        double(cachecfg::cpuVisionWorkspaceElements(c.media, g_cpuVision->threads, false) * sizeof(float)) /
        (1024.0 * 1024.0);
    const double scratchMiB = double(bf16Storage ? VisionMaxMatrix * sizeof(float) : 0) / (1024.0 * 1024.0);
    fprintf(stderr,
            "fastmuse: CPU vision loaded on NUMA node %d (cpus=%s, %d threads, media=%d, %.1fs, storage=%s, %.2f GiB weights, workspace=%.1f MiB, scratch=%.1f MiB, budget_mib=%lld)\n",
            c.cpuVisionNuma, g_cpuVision->cpuSpec.c_str(), g_cpuVision->threads, c.media, sec,
            bf16Storage ? "bf16" : "fp32",
            double(g_cpuVision->wslab.used * sizeof(StoredWeight)) / (1024.0 * 1024.0 * 1024.0), workspaceMiB,
            scratchMiB,
            (long long)cachecfg::cpuVisionMiB(c.media, g_cpuVision->threads, bf16Storage, !c.prefix));
}

bool cpuVisionBf16Storage() { return bf16Storage; }
int cpuVisionThreadsInUse() { return g_cpuVision ? g_cpuVision->threads : 0; }

// Reserved slab capacities before page rounding; pinned output counts only when allocated.
uint64_t cpuVisionFootprint() {
    if (!g_cpuVision)
        return 0;
    const auto *v = g_cpuVision;
    uint64_t bytes = v->wslab.cap * sizeof(StoredWeight) + v->wk.cap * sizeof(float) + v->ropeMem.bytes;
    if (v->pinnedOut)
        bytes += cachecfg::cpuVisionPinnedBytes(v->limit);
    return bytes;
}

void cpuVisionCompute(const unsigned char *pair, int height, int width, B *dst) {
    if (!g_cpuVision)
        throw std::runtime_error("CPU vision is not initialized");
    std::lock_guard<std::mutex> lock(g_cpuVision->callMutex);
    g_cpuVision->compute(pair, height, width, dst);
}

void cpuVisionEncode(Device &d, int slot, int offset, const unsigned char *pair, int height,
                     int width) {
    if (!g_cpuVision)
        throw std::runtime_error("CPU vision is not initialized");
    if (!g_cpuVision->pinnedOut)
        throw std::runtime_error("CPU vision pinned output requires --no-prefix");
    int merged = (height / 14 / 2) * (width / 14 / 2);
    std::lock_guard<std::mutex> lock(g_cpuVision->callMutex);
    g_cpuVision->compute(pair, height, width, g_cpuVision->pinnedOut);
    GPU(cudaMemcpyAsync(d.vision.features + (size_t(slot) * d.vision.limit + offset) * H,
                        g_cpuVision->pinnedOut, size_t(merged) * H * sizeof(B),
                        cudaMemcpyHostToDevice, d.stream));
    GPU(cudaStreamSynchronize(d.stream));
}
} // namespace fastmuse
