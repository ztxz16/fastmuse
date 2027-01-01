// Source-level regression guard: request handling runs after fastllm_runtime
// seals its allocation firewall (linux_guard.inc wraps malloc/new/cudaHostAlloc
// etc and _exit(86) on any allocation). This test parses the request-path
// functions and asserts they contain no allocation / dynamic container growth.
// It is a CPU-only source check; it does not replace the runtime guard.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace std;

static string readFile(const char *path) {
    ifstream in(path, ios::binary);
    assert(in.good());
    return string((istreambuf_iterator<char>(in)), istreambuf_iterator<char>());
}

static size_t braceBody(const string &src, const string &signature) {
    auto pos = src.find(signature);
    assert(pos != string::npos);
    auto open = src.find('{', pos + signature.size());
    assert(open != string::npos);
    int depth = 0;
    for (size_t i = open; i < src.size(); i++) {
        if (src[i] == '{')
            depth++;
        else if (src[i] == '}') {
            if (--depth == 0)
                return i;
        }
    }
    assert(false);
    return 0;
}

static bool hasBanned(const string &body, const char *needle) {
    return body.find(needle) != string::npos;
}

static void checkAllocationFree(const string &src, const string &signature, const vector<const char *> &banned) {
    size_t start = braceBody(src, signature);
    auto pos = src.find(signature);
    auto open = src.find('{', pos + signature.size());
    string body = src.substr(open + 1, start - open - 1);
    for (auto b : banned) {
        if (body.find(b) != string::npos) {
            fprintf(stderr, "forbidden '%s' in %s\n", b, signature.c_str());
            assert(false);
        }
    }
}

static void require(const string &src, const char *needle, const char *what) {
    if (src.find(needle) == string::npos) {
        fprintf(stderr, "missing expected source: %s (%s)\n", needle, what);
        assert(false);
    }
}

int main(int argc, char **argv) {
    assert(argc == 5);
    string server = readFile(argv[1]);
    string engine = readFile(argv[2]);
    string spillPool = readFile(argv[3]);
    string prefixCache = readFile(argv[4]);

    const vector<const char *> banned = {
        "pinHost",       "unpinHost",      "cudaHostAlloc", "cudaMallocHost", "cudaMalloc(",
        "cudaHostRegister", "malloc(",     "calloc(",       "realloc(",       "mmap(",
        " new ",         "new char",       "new int",       "new float",      "push_back",
        "emplace_back",  "insert(",        ".assign(",      ".resize(",       ".reserve(",
        "std::string",   "std::vector",    "std::make_unique", "std::map",    "std::set",
    };
    for (const char *fn : {"bool spillStore(", "void release(", "void done(", "void emit(",
                           "void handle("})
        checkAllocationFree(server, fn, banned);

    // Preallocated, budget-sized cache metadata in Server: descriptor array,
    // active/position/free lists and allocator scratch (no fixed 8 entries, no
    // per-entry context-sized arrays).
    require(server, "std::unique_ptr<prefixcache::Entry[]> spillEntries;", "descriptor array");
    require(server, "std::unique_ptr<int[]> spillActive, spillPosition, spillFreeList;",
            "active/free index arrays");
    require(server, "std::unique_ptr<spillpool::Entry[]> spillSorted;", "allocator scratch");
    require(server, "spillEntries.reset(new prefixcache::Entry[capacity]);",
            "pre-seal descriptor allocation");
    require(server, "spillActive.reset(new int[capacity]);", "pre-seal active allocation");
    require(server, "spillPosition.reset(new int[capacity]);", "pre-seal position allocation");
    require(server, "spillFreeList.reset(new int[capacity]);", "pre-seal free-list allocation");
    require(server, "spillSorted.reset(new spillpool::Entry[capacity]);",
            "pre-seal scratch allocation");
    require(server, "spillPool = engine.pinHost(spillBudget);", "pre-seal pinned pool");
    require(server, "cache.init(static_cast<char *>(spillPool), spillBudget, spillEntries.get(),",
            "pre-seal cache init");
    // The fixed 8-entry arrays and their context-sized token/logit buffers are gone.
    for (const char *gone : {"MaxSpillEntries", "spillTokens", "spillLogits", "spillpool::MaxEntries",
                             "SpillEntry spillEntries["})
        assert(server.find(gone) == string::npos);
    // Compaction may move the restore entry; the cache metadata/offset must be
    // re-read after spillStore(victim, restoreIdx) before the load callback.
    auto call = server.find("spillStore(victim, restoreIdx)");
    auto reread = server.find("cache.at(restoreIdx)", call == string::npos ? 0 : call);
    auto restoreCall = server.find("cache.restore(", call == string::npos ? 0 : call);
    assert(call != string::npos && reread != string::npos && restoreCall != string::npos &&
           reread > call && restoreCall > call);

    // Constructor owns the only pinHost; destructor owns the only unpinHost.
    size_t pins = 0, unpins = 0;
    for (size_t p = server.find("engine.pinHost("); p != string::npos; p = server.find("engine.pinHost(", p + 1))
        pins++;
    for (size_t p = server.find("engine.unpinHost("); p != string::npos;
         p = server.find("engine.unpinHost(", p + 1))
        unpins++;
    assert(pins == 1 && unpins == 1);
    // The constructor is allowed its one-time pre-seal allocations (fixed
    // storage + pinned pool), but not request-path patterns or unpin.
    checkAllocationFree(server, "Server(Config cfg, Tokenizer &t, View name)",
                        {"unpinHost", "push_back", "emplace_back", "cudaHostAlloc", "cudaMallocHost",
                         "std::vector"});
    checkAllocationFree(server, "~Server()",
                        {"push_back", "emplace_back", ".assign(", ".resize(", "cudaHostAlloc",
                         "cudaMallocHost", "std::vector", "malloc(", "calloc(", "realloc(", " new "});
    size_t poolUnpins = 0;
    {
        auto pos = server.find("~Server()");
        assert(pos != string::npos);
        auto open = server.find('{', pos);
        auto close = braceBody(server, "~Server()");
        string body = server.substr(open, close - open + 1);
        for (size_t p = body.find("engine.unpinHost("); p != string::npos; p = body.find("engine.unpinHost(", p + 1))
            poolUnpins++;
    }
    assert(poolUnpins == 1);

    // Engine snapshot transfer paths move bytes only; pinHost is the sole
    // allocator and is only reached from the Server constructor before seal.
    for (const char *fn : {"size_t eachPrefixSlice(", "size_t prefixBytes(", "bool prefixTransfer(",
                           "size_t Engine::prefixSnapshotBytes(", "bool Engine::prefixSnapshotSave(",
                           "bool Engine::prefixSnapshotLoad("})
        checkAllocationFree(engine, fn,
                            {"cudaHostAlloc", "cudaMallocHost", "cudaMalloc(", "malloc(", "calloc(", "realloc(",
                             " new ", "new char", "new int", "new float", "push_back", "emplace_back",
                             ".assign(", ".resize(", ".reserve(", "std::vector", "std::string"});
    checkAllocationFree(spillPool, "inline Placement place(", banned);
    for (const char *bad : {"malloc(", "calloc(", "realloc(", "std::vector", "std::string", "pinHost",
                            "#include <vector>"})
        assert(spillPool.find(bad) == string::npos);
    // The whole cache header is on the request path: scan every line instead of
    // only selected methods, and require it to stay free of heap/container types.
    for (const char *bad : {"malloc(", "calloc(", "realloc(", "mmap(", " new ", "new char", "new int",
                            "new float", "push_back", "emplace_back", ".assign(", ".resize(",
                            ".reserve(", "std::vector", "std::string", "std::make_unique",
                            "std::unique_ptr", "std::map", "std::set", "#include <vector>",
                            "#include <string>"})
        assert(prefixCache.find(bad) == string::npos);
    for (const char *fn : {"bool store(", "bool findFull(", "bool findPartial(", "bool restore(",
                           "void touch(", "void removeActive(", "size_t formatStats("})
        checkAllocationFree(prefixCache, fn, banned);
    require(prefixCache, "admission::fullHit", "full-hit exact semantic");
    require(prefixCache, "admission::partialBoundary", "partial chunk boundary");
    require(prefixCache, "layout.reusable", "layout.reusable guard");

    puts("prefix_alloc_guard OK");
    return 0;
}
