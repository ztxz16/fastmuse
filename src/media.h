#pragma once
#include "fastmuse.h"
#include "request.h"
#ifndef _WIN32
#include <spawn.h>
#endif
namespace fastmuse::http {
struct Media {
#ifdef _WIN32
    int slot = 0, used = 0;
    explicit Media(Engine &, int) {}
    bool append(Buffer &, View, bool, bool = false) { return false; }
#else
    Engine &engine;
    posix_spawn_file_actions_t actions{};
    int inputFd = -1, outputFd = -1;
    int cap, fd = -1, slot = 0, used = 0;
    std::unique_ptr<unsigned char[]> rgb;
    explicit Media(Engine &, int);
    ~Media();
    bool append(Buffer &, View source, bool video, bool local = false);
#endif
};
} // namespace fastmuse::http
