#pragma once

#include <algorithm>

namespace fastmuse::http {
constexpr int imageGridFloor(int perImage, int cap) {
    return std::min({64, perImage, cap});
}
constexpr int imageGridLimit(int perImage, int cap, int used) {
    const int remaining = cap - used;
    return remaining < imageGridFloor(perImage, cap) ? 0 : std::min(perImage, remaining);
}
} // namespace fastmuse::http
