#include "core.h"
#include <cstdio>
#include <cstdlib>
using namespace fastmuse;
int main() {
    static_assert(VisionMlpMain + VisionMlpPeer == VisionMLP, "vision MLP split mismatch");
    if (VisionMlpMain % 128 || VisionMlpPeer % 128 || VisionMlpMain <= 0 || VisionMlpPeer <= 0)
        return 1;
    if ((VisionWidth / 2) % 128 || (3 * (VisionWidth / 2)) % 128)
        return 2;
    if (VisionOutMain <= 0 || VisionOutMain >= VisionWidth || VisionOutMain % 128 ||
        (VisionWidth - VisionOutMain) % 128)
        return 3;
    if (!visionTpRequested(nullptr) || visionTpRequested("0") || visionTpRequested("off") ||
        visionTpRequested("") || !visionTpRequested("1") || !visionTpRequested("true"))
        return 4;
    puts("vision_tp: automatic selection and shard geometry ok");
    return 0;
}
