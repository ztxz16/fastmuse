#pragma once
#include "fastmuse.h"
#include "request.h"
#include <spawn.h>
namespace fastmuse::http {
struct Media {
    Engine &engine;
    posix_spawn_file_actions_t actions{};
    int inputFd = -1, outputFd = -1;
    int cap, fd = -1, slot = 0, used = 0;
    std::unique_ptr<unsigned char[]> rgb;
    explicit Media(Engine &, int);
    ~Media();
    bool append(Buffer &, View source, bool video, bool local = false);
};
} // namespace fastmuse::http
