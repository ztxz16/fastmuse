#include "fastmuse.h"
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <vector>
#include <cstring>
using namespace fastmuse;
int main(int argc, char **argv) {
    if (argc < 2)
        return 2;
    Config c;
    c.model = argv[1];
    if (argc > 2)
        c.batch = atoi(argv[2]);
    int length = argc > 3 ? atoi(argv[3]) : 15;
    int steps = argc > 4 ? atoi(argv[4]) : 32;
    if (length < 1 || length > MaxContext || steps < 1 || steps > MaxContext - length || c.batch < 1 ||
        c.batch > MaxBatch)
        return 2;
    c.context = std::max(1024, length + steps);
    c.chunk = std::min(4096, std::max(512, length * c.batch));

    Engine e(c);
    e.warm();
    const int prompt[] = {200000, 10064, 262,  13940, 1023,  393,  290, 64114,
                          75714,  1416,  1574, 1251,  16483, 2736, 1960};
    std::vector<Row> rows(c.chunk);
    std::vector<float> logits(Vocab * c.batch);
    FILE *f = argc > 5 && strcmp(argv[5], "-") ? fopen(argv[5], "wb") : nullptr;
    if (argc > 5 && strcmp(argv[5], "-") && !f)
        return 2;
    if (f)
        setvbuf(f, nullptr, _IONBF, 0);
    std::vector<int> ids(c.batch * steps);
    using Clock = std::chrono::steady_clock;
    fprintf(stderr, "ready bytes=%zu\n", e.bytes());
    std::vector<int> prompts(c.batch * length);
    if (argc > 6) {
        FILE *src = fopen(argv[6], "rb");
        if (!src || fread(prompts.data(), sizeof(int), prompts.size(), src) != prompts.size())
            return 2;
        fclose(src);
    } else {
        for (int i = 0; i < c.batch * length; i++)
            prompts[i] = prompt[(i % length) % 15];
    }
    seal();
    auto start = Clock::now();
    Clock::time_point steady;
    double initial = 0;
    for (int b = 0; b < c.batch;) {
        int n = std::min(c.batch - b, std::max(1, c.chunk / length));
        for (int pos = 0; pos < length; pos += c.chunk) {
            int m = std::min(length - pos, c.chunk);
            for (int i = 0; i < n; i++)
                for (int j = 0; j < m; j++)
                    rows[i * m + j] = {prompts[(b + i) * length + pos + j], b + i, pos + j};
            bool last = pos + m == length;
            auto y = e.forward(rows.data(), m * n, last ? n : 0, last && f ? logits.data() : nullptr);
            if (last) {
                for (int i = 0; i < n; i++)
                    ids[b + i] = y[i].token;
                if (f)
                    fwrite(logits.data(), sizeof(float), Vocab * n, f);
            }
        }
        b += n;
    }
    auto first = Clock::now();
    steady = first;
    for (int j = 1; j < steps; j++) {
        for (int b = 0; b < c.batch; b++)
            rows[b] = {ids[(j - 1) * c.batch + b], b, length + j - 1};
        auto y = e.forward(rows.data(), c.batch, c.batch, f ? logits.data() : nullptr);
        if (f)
            fwrite(logits.data(), sizeof(float), Vocab * c.batch, f);
        if (j == 3 && steps > 4)
            steady = Clock::now();
        if (j == 63)
            initial = 60 * c.batch / std::chrono::duration<double>(Clock::now() - steady).count();
        for (int b = 0; b < c.batch; b++)
            ids[j * c.batch + b] = y[b].token;
    }
    auto end = Clock::now();
    unseal();
    if (f)
        fclose(f);
    printf("n=%d length=%d ttft_ms=%.3f tok_s=%.3f first64_tps=%.3f\n", c.batch, length,
           std::chrono::duration<double, std::milli>(first - start).count(),
           steps > 1
               ? (steps - (steps > 4 ? 4 : 1)) * c.batch / std::chrono::duration<double>(end - steady).count()
               : 0,
           initial);
    for (int i = 0; i < steps; i++)
        printf("%d ", ids[i * c.batch]);
    puts("");
    if (argc > 7) {
        FILE *dst = fopen(argv[7], "wb");
        if (!dst)
            return 2;
        bool ok = fwrite(ids.data(), sizeof(int), ids.size(), dst) == ids.size();
        fclose(dst);
        if (!ok)
            return 2;
    }
}
