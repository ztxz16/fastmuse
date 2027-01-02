#include "loader_format.h"
#include <string_view>

int main() {
    using namespace fastmuse::loaderfmt;
    constexpr auto f32 = format(true, "model.layers.0.self_attn.q_proj.weight_scale", false, true);
    static_assert(f32.bytes == 4 && !f32.convert);
    static_assert(std::string_view(f32.dtype) == "F32");

    constexpr auto bf16 = format(true, "model.layers.0.input_layernorm.weight", false, true);
    static_assert(bf16.bytes == 2 && bf16.convert);
    static_assert(std::string_view(bf16.dtype) == "BF16");

    constexpr auto fp8Scale = format(false, "model.layers.0.self_attn.q_proj.weight_scale", false, true);
    static_assert(fp8Scale.bytes == 2 && fp8Scale.convert);
    static_assert(std::string_view(fp8Scale.dtype) == "BF16");

    constexpr auto w8a8Weight = format(true, "model.layers.0.self_attn.q_proj.weight", true, false);
    static_assert(w8a8Weight.bytes == 1 && !w8a8Weight.convert);
    static_assert(std::string_view(w8a8Weight.dtype) == "I8");

    constexpr auto fp8Weight = format(false, "model.layers.0.self_attn.q_proj.weight", true, false);
    static_assert(fp8Weight.bytes == 1 && !fp8Weight.convert);
    static_assert(std::string_view(fp8Weight.dtype) == "F8_E4M3");

    static_assert(scaleSplitBytes(f32.bytes, 128) == 512);
    static_assert(scaleSplitBytes(fp8Scale.bytes, 128) == 256);
    static_assert(!format(true, "x.weight_scale", true, true).convert);
    return 0;
}
