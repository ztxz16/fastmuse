#include "media_budget.h"

int main() {
    using fastmuse::http::imageGridLimit;
    static_assert(imageGridLimit(4096, 512, 0) == 512);
    static_assert(imageGridLimit(4096, 512, 100) == 412);
    static_assert(imageGridLimit(256, 512, 100) == 256);
    static_assert(imageGridLimit(256, 512, 448) == 64);
    static_assert(imageGridLimit(256, 512, 449) == 0);
    static_assert(imageGridLimit(256, 512, 500) == 0);
    static_assert(imageGridLimit(4096, 512, 512) == 0);
    static_assert(imageGridLimit(4096, 512, 600) == 0);
    static_assert(imageGridLimit(256, 12, 0) == 12);
    static_assert(imageGridLimit(16, 512, 496) == 16);
    static_assert(imageGridLimit(16, 512, 497) == 0);
    return 0;
}
