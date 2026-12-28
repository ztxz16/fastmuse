#pragma once
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace fastmuse::gguf {
namespace fs = std::filesystem;
enum Type : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    IQ1_M = 29,
    BF16 = 30,
    Q2_0 = 42
};
struct Format {
    int block, bytes;
};
constexpr Format format(Type t) {
    switch (t) {
    case F32:
        return {1, 4};
    case F16:
        return {1, 2};
    case BF16:
        return {1, 2};
    case Q4_0:
        return {32, 18};
    case Q4_1:
        return {32, 20};
    case Q5_0:
        return {32, 22};
    case Q5_1:
        return {32, 24};
    case Q8_0:
        return {32, 34};
    case Q2_0:
        return {64, 18};
    case Q2_K:
        return {256, 84};
    case Q3_K:
        return {256, 110};
    case Q4_K:
        return {256, 144};
    case Q5_K:
        return {256, 176};
    case Q6_K:
        return {256, 210};
    case IQ2_XXS:
        return {256, 66};
    case IQ2_XS:
        return {256, 74};
    case IQ2_S:
        return {256, 82};
    case IQ3_XXS:
        return {256, 98};
    case IQ3_S:
        return {256, 110};
    case IQ1_S:
        return {256, 50};
    case IQ1_M:
        return {256, 56};
    case IQ4_NL:
        return {32, 18};
    case IQ4_XS:
        return {256, 136};
    default:
        return {0, 0};
    }
}
inline size_t rowBytes(Type t, int k) {
    const auto f = format(t);
    return f.block && k > 0 && k % f.block == 0 ? size_t(k / f.block) * f.bytes : 0;
}
struct Tensor {
    int fd;
    size_t offset, bytes;
    Type type;
    std::vector<int> shape; // outermost dimension first
};
struct File {
    int fd = -1;
    explicit File(const fs::path &path);
    ~File();
    File(const File &) = delete;
    File &operator=(const File &) = delete;
};
struct Reader {
    std::vector<std::unique_ptr<File>> files;
    std::map<std::string, Tensor> tensors;
    std::map<std::string, std::string> strings;
    std::map<std::string, double> numbers;
    std::map<std::string, std::vector<int64_t>> arrays;
    std::vector<std::string> tokens, merges;
    // Only load the vocabulary for Tokenizer. The weight planner skips it.
    explicit Reader(const fs::path &path, bool vocabulary = false);
    const Tensor &tensor(const std::string &name, std::vector<int> shape) const;

  private:
    void read(const fs::path &, bool vocabulary, int part);
};
int validateGGUF(const Reader &, bool draft, bool verifyNorms = true);
bool modelFile(const fs::path &);
fs::path resolve(const fs::path &, std::string_view prefix = {});
} // namespace fastmuse::gguf
