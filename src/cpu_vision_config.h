#pragma once
#include "fastmuse.h"
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>
#ifndef _WIN32
#include <sched.h>
#endif

namespace fastmuse {
inline constexpr int cpuVisionMaxCpus() {
#ifdef _WIN32
    return 1024;
#else
    return CPU_SETSIZE;
#endif
}

inline std::vector<int> parseCpuVisionCpus(const std::string &text) {
    std::vector<int> out;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t comma = text.find(',', pos);
        std::string part = text.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        if (part.empty())
            throw std::runtime_error("Empty entry in --cpu-vision-cpus");
        size_t dash = part.find('-');
        int a = 0, b = -1;
        if (dash == std::string::npos) {
            a = b = std::stoi(part);
        } else {
            a = std::stoi(part.substr(0, dash));
            b = std::stoi(part.substr(dash + 1));
        }
        if (a < 0 || b < a || b >= cpuVisionMaxCpus() || b - a > 4096)
            throw std::runtime_error("Invalid range in --cpu-vision-cpus: " + part);
        for (int c = a; c <= b; ++c)
            out.push_back(c);
        if (comma == std::string::npos)
            break;
        pos = comma + 1;
    }
    if (out.empty())
        throw std::runtime_error("Empty --cpu-vision-cpus");
    return out;
}

inline int cpuVisionThreadCount(const Config &c) {
    return c.cpuVisionCpus ? int(parseCpuVisionCpus(c.cpuVisionCpus).size()) : std::max(1, c.cpuVisionThreads);
}
} // namespace fastmuse
