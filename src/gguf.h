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
enum Type : uint32_t { F32 = 0, F16 = 1, Q8_0 = 8, BF16 = 30 };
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
bool modelFile(const fs::path &);
fs::path resolve(const fs::path &, std::string_view prefix = {});
} // namespace fastmuse::gguf
