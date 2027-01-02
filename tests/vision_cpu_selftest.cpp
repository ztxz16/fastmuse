#include "core.h"
#include "cache_config.h"
#include "cpu_vision_config.h"
#include "metadata.h"
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cerrno>
#include <omp.h>
#include <map>
#include <string>
#include <thread>
#include <vector>

namespace {
using fastmuse::B;
namespace meta = fastmuse::meta;
constexpr int W = 1536, MLP = 8960, DEPTH = 50, PATCH = 1176, DIM_H = fastmuse::H;

float toF(B v) { return std::bit_cast<float>(uint32_t(std::bit_cast<uint16_t>(v)) << 16); }
B toB(float x) {
    uint32_t u = std::bit_cast<uint32_t>(x);
    return std::bit_cast<B>(uint16_t((u + 32767 + ((u >> 16) & 1)) >> 16));
}

struct TensorLoc {
    int shardIdx;
    size_t offset, size;
    std::vector<int> shape;
    std::string dtype;
};

struct Reader {
    std::vector<int> fds;
    std::vector<size_t> bases;
    std::map<std::string, TensorLoc> map;
    std::map<std::string, size_t> shardSizes;

    explicit Reader(const std::string &dir) {
        auto indexDoc = meta::load(dir + "/model.safetensors.index.json");
        auto index = meta::shardIndex(indexDoc);
        std::map<std::string, int> shardIds;
        for (const auto &[tensor, shardName] : index) {
            if (tensor.find("vision") == std::string::npos)
                continue;
            int id = 0;
            auto it = shardIds.find(shardName);
            if (it == shardIds.end()) {
                id = int(fds.size());
                std::string path = dir + "/" + shardName;
                int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
                if (fd < 0)
                    throw std::runtime_error("open failed: " + path);
                size_t bytes = size_t(::lseek(fd, 0, SEEK_END));
                uint64_t hlen = 0;
                if (pread(fd, &hlen, 8, 0) != 8 || hlen == 0 || hlen > meta::MaxBytes)
                    throw std::runtime_error("bad header length");
                std::string hdr(hlen, 0);
                if (pread(fd, hdr.data(), hlen, 8) != ssize_t(hlen))
                    throw std::runtime_error("short header read");
                auto doc = meta::parse(hdr);
                for (const auto &e : doc.GetObject()) {
                    std::string name = std::string(meta::text(e.name));
                    if (name == "__metadata__")
                        continue;
                    auto &j = e.value;
                    auto span = meta::tensorSpan(j, bytes - (size_t(hlen) + 8));
                    TensorLoc t{id, size_t(hlen) + 8 + span.offset, span.size, {}, ""};
                    t.dtype = std::string(meta::text(meta::field(j, "dtype")));
                    for (const auto &d : meta::array(meta::field(j, "shape")))
                        t.shape.push_back(meta::integer(d));
                    map[name] = t;
                }
                fds.push_back(fd);
                shardSizes[shardName] = bytes;
                it = shardIds.emplace(shardName, id).first;
            }
        }
    }
    Reader(const Reader &) = delete;
    Reader &operator=(const Reader &) = delete;
    ~Reader() {
        for (int fd : fds)
            close(fd);
    }
    const TensorLoc &locate(const std::string &name, const std::vector<int> &shape) {
        auto it = map.find(name);
        size_t elements = 1;
        for (int d : shape)
            elements *= size_t(d);
        if (it == map.end() || it->second.shape != shape || it->second.dtype != "BF16" ||
            it->second.size != elements * sizeof(uint16_t))
            throw std::runtime_error("missing/bad tensor " + name);
        return it->second;
    }
    void read(const TensorLoc &t, const std::string &name, void *dst) {
        size_t got = 0;
        while (got < t.size) {
            ssize_t n = pread(fds[t.shardIdx], static_cast<char *>(dst) + got, t.size - got,
                              off_t(t.offset + got));
            if (n <= 0)
                throw std::runtime_error("short tensor pread " + name + " off=" + std::to_string(t.offset) + " got=" + std::to_string(got) + " size=" + std::to_string(t.size) + " ret=" + std::to_string(n) + " errno=" + std::string(strerror(errno)));
            got += size_t(n);
        }
    }
    void operator()(const std::string &name, const std::vector<int> &shape, float *dst) {
        auto &t = locate(name, shape);
        std::vector<uint16_t> raw(t.size / 2);
        read(t, name, raw.data());
        for (size_t i = 0; i < raw.size(); ++i)
            dst[i] = std::bit_cast<float>(uint32_t(raw[i]) << 16);
    }
    void operator()(const std::string &name, const std::vector<int> &shape, B *dst) {
        read(locate(name, shape), name, dst);
    }
};

struct RefModel {
    std::map<std::string, std::vector<float>> w;
    RefModel(Reader &r) {
        auto load = [&](const std::string &n, int a, int b) {
            std::vector<float> v(size_t(a) * b);
            r(n, {a, b}, v.data());
            w[n] = std::move(v);
        };
        auto vec = [&](const std::string &n, int a) {
            std::vector<float> v(static_cast<size_t>(a));
            r(n, {a}, v.data());
            w[n] = std::move(v);
        };
        std::string root = "model.vision_tower.";
        load(root + "patch_embedder.patch_embedding.weight", W, PATCH);
        load(root + "patch_embedder.position_embedding_table.weight", 1024, W);
        vec(root + "ln_pre.weight", W);
        vec(root + "ln_pre.bias", W);
        vec(root + "ln_post.weight", W);
        vec(root + "ln_post.bias", W);
        for (int i = 0; i < DEPTH; ++i) {
            std::string p = root + "layers." + std::to_string(i) + ".";
            vec(p + "norm1.weight", W);
            vec(p + "norm1.bias", W);
            vec(p + "norm2.weight", W);
            vec(p + "norm2.bias", W);
            for (const char *q : {"attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj"}) {
                load(p + q + ".weight", W, W);
                vec(p + q + ".bias", W);
            }
            load(p + "mlp.fc1.weight", MLP, W);
            vec(p + "mlp.fc1.bias", MLP);
            load(p + "mlp.fc2.weight", W, MLP);
            vec(p + "mlp.fc2.bias", W);
        }
        load("model.vision_adapter.fc1.weight", 4096, 4 * W);
        load("model.vision_adapter.fc2.weight", 4096, 4096);
        load("model.vision_projection.weight", DIM_H, 4096);
    }
    const float *get(const std::string &k) const { return w.at(k).data(); }

    static void gemm(const B *x, const float *wt, const float *bias, B *out, int rows, int n, int k,
                     bool gelu, const B *res) {
#pragma omp parallel for
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < n; ++c) {
                double acc = 0;
                const B *xr = x + size_t(r) * k;
                const float *wr = wt + size_t(c) * k;
#pragma omp simd reduction(+ : acc)
                for (int j = 0; j < k; ++j)
                    acc += double(toF(xr[j])) * double(wr[j]);
                if (bias)
                    acc += bias[c];
                if (gelu)
                    acc = 0.5 * acc * (1.0 + erf(acc * 0.70710678118));
                if (res)
                    acc += toF(res[size_t(r) * n + c]);
                out[size_t(r) * n + c] = toB(float(acc));
            }
        }
    }
    static void ln(const B *x, B *y, const float *w, const float *b, int n) {
        for (int r = 0; r < n; ++r) {
            float a = 0, s = 0;
            for (int j = 0; j < W; ++j) {
                float f = toF(x[r * W + j]);
                a += f;
                s += f * f;
            }
            float mean = a / W, inv = 1.f / sqrtf(fmaxf(0.f, s / W - mean * mean) + 1.e-5f);
            for (int j = 0; j < W; ++j)
                y[r * W + j] = toB((toF(x[r * W + j]) - mean) * inv * w[j] + b[j]);
        }
    }
    void run(const unsigned char *pixels, int height, int width, bool ij, B *outFeat) const {
        int h = height / 14, w = width / 14, n = h * w, merged = n / 4;
        std::vector<B> pin(size_t(n) * PATCH), normal(size_t(n) * W), hidden(size_t(n) * W),
            packed(size_t(n) * 3 * W), att(size_t(n) * W), mid(size_t(n) * MLP),
            foldB(size_t(n) * W), tmp(size_t(n) * W);
        for (int id = 0; id < n; ++id)
            for (int i = 0; i < PATCH; ++i) {
                int plane = i / 196;
                int r = (id / w) * 14 + i % 196 / 14, c = (id % w) * 14 + i % 14;
                auto px = pixels[((plane / 3 * height + r) * width + c) * 3 + plane % 3];
                pin[id * PATCH + i] = toB(float(px) * (2.f / 255.f) - 1.f);
            }
        gemm(pin.data(), get("model.vision_tower.patch_embedder.patch_embedding.weight"), nullptr,
             normal.data(), n, W, PATCH, false, nullptr);
        int hArg = ij ? w : h, wArg = ij ? h : w;
        const float *table = get("model.vision_tower.patch_embedder.position_embedding_table.weight");
        for (int r = 0; r < n; ++r) {
            float u = (r % hArg + .5f) * 32 / hArg - .5f, v = (r / hArg + .5f) * 32 / wArg - .5f;
            int left = int(floorf(u)), top = int(floorf(v));
            for (int j = 0; j < W; ++j) {
                float f = 0;
                for (int y = top; y <= top + 1; ++y)
                    for (int a = left; a <= left + 1; ++a)
                        if (y >= 0 && y < 32 && a >= 0 && a < 32)
                            f += table[(y * 32 + a) * W + j] * (1.f - fabsf(a - u)) * (1.f - fabsf(y - v));
                normal[r * W + j] = toB(toF(normal[r * W + j]) + f);
            }
        }
        ln(normal.data(), hidden.data(), get("model.vision_tower.ln_pre.weight"),
           get("model.vision_tower.ln_pre.bias"), n);
        for (int i = 0; i < DEPTH; ++i) {
            std::string p = "model.vision_tower.layers." + std::to_string(i) + ".";
            ln(hidden.data(), normal.data(), get(p + "norm1.weight"), get(p + "norm1.bias"), n);
            // Fused QKV in reference: run three separate W x W projections into packed slices.
            std::vector<B> kb(size_t(n) * W), vb(size_t(n) * W), qtmp(size_t(n) * W);
            gemm(normal.data(), get(p + "attn.q_proj.weight"), get(p + "attn.q_proj.bias"),
                 qtmp.data(), n, W, W, false, nullptr);
            gemm(normal.data(), get(p + "attn.k_proj.weight"), get(p + "attn.k_proj.bias"), kb.data(),
                 n, W, W, false, nullptr);
            gemm(normal.data(), get(p + "attn.v_proj.weight"), get(p + "attn.v_proj.bias"), vb.data(),
                 n, W, W, false, nullptr);
            for (int r = 0; r < n; ++r)
                for (int j = 0; j < W; ++j) {
                    packed[r * 3 * W + j] = qtmp[r * W + j];
                    packed[r * 3 * W + W + j] = kb[r * W + j];
                    packed[r * 3 * W + 2 * W + j] = vb[r * W + j];
                }
            for (int r = 0; r < n; ++r) {
                B *row = packed.data() + size_t(r) * 3 * W;
                for (int k = 0; k < W; ++k) {
                    int d = k % 48;
                    int j = (k / 48) * 96 + d;
                    float angle = (1 + (d < 24 ? r % w : r / w)) / powf(10000.f, float(d % 24) / 24.f);
                    float a = toF(row[j]), b = toF(row[j + 48]);
                    row[j] = toB(a * cosf(angle) - b * sinf(angle));
                    row[j + 48] = toB(a * sinf(angle) + b * cosf(angle));
                }
            }
            bool local = (i % 4 != 3 && i != 49);
            for (int r = 0; r < n; ++r)
                for (int hd = 0; hd < 16; ++hd) {
                    std::vector<float> sc;
                    float mx = -INFINITY;
                    for (int yy = 0; yy < h; ++yy)
                        for (int xx = 0; xx < w; ++xx) {
                            if (local && (xx < r % w / 32 * 32 || xx >= (r % w / 32 * 32 + 32) ||
                                          yy < r / w / 32 * 32 || yy >= r / w / 32 * 32 + 32))
                                continue;
                            int pos = yy * w + xx;
                            const B *kr = packed.data() + size_t(pos) * 3 * W + W + hd * 96;
                            float s = 0;
                            for (int c = 0; c < 96; ++c)
                                s += toF(packed[r * 3 * W + hd * 96 + c]) * toF(kr[c]);
                            s *= 0.10206207261596575f;
                            sc.push_back(s);
                            mx = std::max(mx, s);
                        }
                    float den = 0, acc[96] = {};
                    for (float &v : sc) {
                        v = expf(v - mx);
                        den += v;
                    }
                    size_t idx = 0;
                    for (int yy = 0; yy < h; ++yy)
                        for (int xx = 0; xx < w; ++xx) {
                            if (local && (xx < r % w / 32 * 32 || xx >= (r % w / 32 * 32 + 32) ||
                                          yy < r / w / 32 * 32 || yy >= r / w / 32 * 32 + 32))
                                continue;
                            int pos = yy * w + xx;
                            const B *vr = packed.data() + size_t(pos) * 3 * W + 2 * W + hd * 96;
                            float wt = sc[idx++] / den;
                            for (int c = 0; c < 96; ++c)
                                acc[c] += toF(vr[c]) * wt;
                        }
                    for (int c = 0; c < 96; ++c)
                        att[r * W + hd * 96 + c] = toB(acc[c]);
                }
            gemm(att.data(), get(p + "attn.proj.weight"), get(p + "attn.proj.bias"), hidden.data(), n,
                 W, W, false, hidden.data());
            ln(hidden.data(), normal.data(), get(p + "norm2.weight"), get(p + "norm2.bias"), n);
            gemm(normal.data(), get(p + "mlp.fc1.weight"), get(p + "mlp.fc1.bias"), mid.data(), n, MLP,
                 W, true, nullptr);
            gemm(mid.data(), get(p + "mlp.fc2.weight"), get(p + "mlp.fc2.bias"), hidden.data(), n, W,
                 MLP, false, hidden.data());
        }
        ln(hidden.data(), normal.data(), get("model.vision_tower.ln_post.weight"),
           get("model.vision_tower.ln_post.bias"), n);
        for (int r = 0; r < h; ++r)
            for (int c = 0; c < w; ++c) {
                size_t base = size_t((r / 2) * (w / 2) + c / 2) * 4 * W + (r % 2) * 2 + (c % 2);
                for (int j = 0; j < W; ++j)
                    foldB[base + 4 * j] = normal[(r * w + c) * W + j];
            }
        gemm(foldB.data(), get("model.vision_adapter.fc1.weight"), nullptr, mid.data(), merged, 4096,
             4 * W, true, nullptr);
        gemm(mid.data(), get("model.vision_adapter.fc2.weight"), nullptr, packed.data(), merged, 4096,
             4096, true, nullptr);
        gemm(packed.data(), get("model.vision_projection.weight"), nullptr, outFeat, merged, DIM_H,
             4096, false, nullptr);
    }
};

long memFree(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f)
        return -1;
    char line[256];
    long kb = -1;
    while (fgets(line, sizeof(line), f)) {
        if (strstr(line, "MemFree:")) {
            sscanf(line, "Node %*d MemFree: %ld kB", &kb);
            break;
        }
    }
    fclose(f);
    return kb;
}

std::vector<unsigned char> makeImage(int height, int width, uint32_t seed) {
    std::vector<unsigned char> img(size_t(height) * width * 3 * 2);
    uint32_t s = seed;
    for (size_t i = 0; i < img.size(); ++i) {
        s = s * 1664525u + 1013904223u;
        img[i] = static_cast<unsigned char>((s >> 24) ^ (i % 251));
    }
    return img;
}

uint64_t outputDigest(const std::vector<B> &values) {
    uint64_t h = 14695981039346656037ull;
    const auto *p = reinterpret_cast<const unsigned char *>(values.data());
    for (size_t i = 0; i < values.size() * sizeof(B); ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}
} // namespace

int main(int argc, char **argv) try {
    omp_set_num_threads(32);
    if (argc < 2) {
        fprintf(stderr, "usage: test_vision_cpu MODEL_DIR [threads]\n");
        return 2;
    }
    std::string dir = argv[1];
    int threads = argc > 2 ? atoi(argv[2]) : 32;
    auto cfg = meta::load(dir + "/config.json");
    auto &vc = meta::field(cfg, "vision_config");
    bool ij = vc.HasMember("use_ij_pos_encoding") && vc["use_ij_pos_encoding"].IsTrue();
    printf("ijPositions=%d, threads=%d\n", ij ? 1 : 0, threads);

    long n0Before = memFree("/sys/devices/system/node/node0/meminfo");
    long n1Before = memFree("/sys/devices/system/node/node1/meminfo");

    Reader reader(dir);
    fastmuse::Config c;
    c.model = dir.c_str();
    c.media = 512;
    c.cpuVision = true;
    c.cpuVisionThreads = threads;
    if (argc > 4)
        c.cpuVisionCpus = argv[4];

    auto t0 = std::chrono::steady_clock::now();
    fastmuse::cpuVisionLoad(
        c, ij, [&reader](const std::string &n, const std::vector<int> &sh, float *d) { reader(n, sh, d); },
        [&reader](const std::string &n, const std::vector<int> &sh, B *d) { reader(n, sh, d); });
    double loadSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const int threadsInUse = fastmuse::cpuVisionThreadsInUse();
    if (threadsInUse <= 0 || threadsInUse > fastmuse::cpuVisionThreadCount(c))
        throw std::runtime_error("CPU vision actual thread count exceeds request");
    const uint64_t actualBytes = fastmuse::cpuVisionFootprint();
    const uint64_t expectedBytes = fastmuse::cachecfg::cpuVisionBytes(
        c.media, threadsInUse, fastmuse::cpuVisionBf16Storage(), !c.prefix);
    printf("footprint bytes: actual=%llu expected=%llu\n", (unsigned long long)actualBytes,
           (unsigned long long)expectedBytes);
    if (actualBytes != expectedBytes)
        throw std::runtime_error("CPU vision footprint differs from budget");
    long n0After = memFree("/sys/devices/system/node/node0/meminfo");
    long n1After = memFree("/sys/devices/system/node/node1/meminfo");
    printf("load wall=%.2fs; node0 MemFree delta=%ld MB, node1 MemFree delta=%ld MB\n", loadSec,
           (n0After - n0Before) / 1024, (n1After - n1Before) / 1024);

    bool benchOnly = argc > 3 && std::string(argv[3]) == "bench";
    bool smokeOnly = argc > 3 && std::string(argv[3]) == "smoke";
    bool referenceOnly = argc > 3 && std::string(argv[3]) == "reference";
    int failures = 0;
    if (!benchOnly && !smokeOnly) {
        RefModel ref(reader);
    struct Case {
        int h, w;
    } cases[] = {{4, 4}, {4, 6}, {8, 8}};
    for (auto cs : cases) {
        int height = cs.h * 14, width = cs.w * 14, merged = (cs.h / 2) * (cs.w / 2);
        auto img = makeImage(height, width, 12345 + cs.h * 31 + cs.w);
        std::vector<B> got(size_t(merged) * DIM_H), want(size_t(merged) * DIM_H);
        auto ta = std::chrono::steady_clock::now();
        fastmuse::seal(); fastmuse::cpuVisionCompute(img.data(), height, width, got.data()); fastmuse::unseal();
        double fastSec =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - ta).count();
        ta = std::chrono::steady_clock::now();
        ref.run(img.data(), height, width, ij, want.data());
        double refSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - ta).count();

        double dot = 0, ng = 0, nw = 0, maxAbs = 0, diffUlps = 0;
        int same = 0;
        size_t total = got.size();
        for (size_t i = 0; i < total; ++i) {
            double a = toF(got[i]), b = toF(want[i]);
            dot += a * b;
            ng += a * a;
            nw += b * b;
            maxAbs = std::max(maxAbs, std::fabs(a - b));
            int ua = uint16_t(std::bit_cast<uint16_t>(got[i]));
            int ub = uint16_t(std::bit_cast<uint16_t>(want[i]));
            int d = std::abs(ua - ub);
            if (d == 0)
                same++;
            if (d > 2)
                diffUlps++;
        }
        double cos = dot / (sqrt(ng) * sqrt(nw) + 1e-30);
        printf("case h=%d w=%d (merged=%d): cos=%.8f maxAbs=%.5f >2ulp=%.4f%% exact=%.2f%% fast=%.3fs "
               "ref=%.2fs digest=%016llx\n",
               cs.h, cs.w, merged, cos, maxAbs, 100.0 * diffUlps / total, 100.0 * same / total, fastSec,
               refSec, (unsigned long long)outputDigest(got));
        if (cos < 0.98 || maxAbs > 20.0)
            failures++;
    }

    }
    if (referenceOnly) {
        printf("%s\n", failures ? "SELFTEST FAIL" : "SELFTEST PASS");
        return failures ? 1 : 0;
    }
bench_end:
    // Max budget 512 merged tokens: 16 x 32 merged grid => 448 x 896 pixels.
    for (auto shape : std::vector<std::pair<int, int>>{ {448, 896}, {616, 616}, {280, 560}, {168, 224} }) {
        if (smokeOnly && shape.first != 168) continue;
        int height = shape.first, width = shape.second;
        int merged = (height / 28) * (width / 28);
        if (merged > 512)
            continue;
        auto img = makeImage(height, width, 999);
        std::vector<B> out(size_t(merged) * DIM_H);
        for (int rep = 0; rep < 3; ++rep) {
            auto ta = std::chrono::steady_clock::now();
            fastmuse::seal(); fastmuse::cpuVisionCompute(img.data(), height, width, out.data()); fastmuse::unseal();
            double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta)
                    .count();
            printf("bench %dx%d (merged=%d, patches=%d) rep=%d: %.1f ms digest=%016llx\n", height, width,
                   merged, (height / 14) * (width / 14), rep, ms, (unsigned long long)outputDigest(out));
        }
    }

    // Concurrency smoke test: two callers serialize via mutex and match single-thread output.
    {
        auto img = makeImage(112, 140, 777);
        std::vector<B> single(4 * 5 * DIM_H), a(single.size()), b(single.size());
        fastmuse::seal();
        fastmuse::cpuVisionCompute(img.data(), 112, 140, single.data());
        fastmuse::unseal();
        std::thread t1([&] { fastmuse::cpuVisionCompute(img.data(), 112, 140, a.data()); });
        std::thread t2([&] { fastmuse::cpuVisionCompute(img.data(), 112, 140, b.data()); });
        t1.join();
        t2.join();
        bool eq = memcmp(single.data(), a.data(), single.size() * sizeof(B)) == 0 &&
                  memcmp(single.data(), b.data(), single.size() * sizeof(B)) == 0;
        printf("concurrency identical=%d\n", eq ? 1 : 0);
        if (!eq)
            failures++;
    }

    printf("%s\n", failures ? "SELFTEST FAIL" : "SELFTEST PASS");
    return failures ? 1 : 0;
} catch (const std::exception &e) {
    fprintf(stderr, "SELFTEST exception: %s\n", e.what());
    return 1;
}
