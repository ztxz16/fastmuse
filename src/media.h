#pragma once
#include "fastmuse.h"
#include "media_identity.h"
#include "request.h"
#ifndef _WIN32
#include <spawn.h>
#endif
namespace fastmuse::http {
struct Media {
    mediaid::Trail trail;
    int slot = 0, used = 0;
    void reset(int nextSlot) {
        slot = nextSlot;
        used = 0;
        trail.clear();
    }
#ifdef _WIN32
    explicit Media(Engine &, int, int = MaxImageTokens) {}
    bool append(Buffer &, View, bool, bool = false) { return false; }
#else
    Engine &engine;
    posix_spawn_file_actions_t actions{};
    int inputFd = -1, outputFd = -1;
    int cap, imageTokens, fd = -1;
    std::unique_ptr<unsigned char[]> rgb;
    explicit Media(Engine &, int, int imageTokens = MaxImageTokens);
    ~Media();
    bool append(Buffer &, View source, bool video, bool local = false);
#endif
};
} // namespace fastmuse::http
