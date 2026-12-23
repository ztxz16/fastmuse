#include <cuda_bf16.h>
#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/detail/blockwise_scale_layout.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/gemm.h"
#include "cutlass/numeric_types.h"
#include "cutlass/util/packed_stride.hpp"

namespace fastmuse::blockwise {

template <typename Kernel> struct EnableSm120Family : Kernel {
    template <typename... Args> CUTLASS_DEVICE void operator()(Args &&...args) {
#if defined(__CUDA_ARCH__)
#if (__CUDA_ARCH__ >= 1200 && __CUDA_ARCH__ < 1300)
        Kernel::operator()(std::forward<Args>(args)...);
#else
        printf("This kernel only supports sm120/sm121.\n");
        asm("trap;");
#endif
#endif
    }
};

using namespace cute;

template <class OutType, int ScaleGranularityM, int ScaleGranularityN, int ScaleGranularityK,
          class MmaTileShape, class ClusterShape, class EpilogueScheduler, class MainloopScheduler,
          bool SwapAB = false>
struct CutlassFp8BlockwiseGemm {
    static constexpr bool swap_ab = SwapAB;
    using ElementAB = cutlass::float_e4m3_t;

    using ElementA = ElementAB;
    using LayoutA = cutlass::layout::RowMajor;
    using LayoutATranspose = typename cutlass::layout::LayoutTranspose<LayoutA>::type;
    static constexpr int AlignmentA = 128 / cutlass::sizeof_bits<ElementA>::value;

    using ElementB = ElementAB;
    using LayoutB = cutlass::layout::ColumnMajor;
    using LayoutBTranspose = typename cutlass::layout::LayoutTranspose<LayoutB>::type;
    static constexpr int AlignmentB = 128 / cutlass::sizeof_bits<ElementB>::value;

    using ElementD = OutType;
    using LayoutD = cutlass::layout::RowMajor;
    using LayoutDTranspose = typename cutlass::layout::LayoutTranspose<LayoutD>::type;
    static constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;

    using ElementC = void;
    using LayoutC = LayoutD;
    using LayoutCTranspose = LayoutDTranspose;
    static constexpr int AlignmentC = AlignmentD;

    using ElementAccumulator = float;
    using ElementCompute = float;
    using ElementBlockScale = float;

    using ScaleConfig = std::conditional_t<
        SwapAB,
        cutlass::detail::Sm120BlockwiseScaleConfig<ScaleGranularityM, ScaleGranularityN, ScaleGranularityK,
                                                   UMMA::Major::K, UMMA::Major::MN>,
        cutlass::detail::Sm120BlockwiseScaleConfig<ScaleGranularityM, ScaleGranularityN, ScaleGranularityK,
                                                   UMMA::Major::MN, UMMA::Major::K>>;

    using LayoutSFA = decltype(ScaleConfig::deduce_layoutSFA());
    using LayoutSFB = decltype(ScaleConfig::deduce_layoutSFB());

    using ArchTag = cutlass::arch::Sm120;
    using OperatorClass = cutlass::arch::OpClassTensorOp;

    static constexpr auto RoundStyle = cutlass::FloatRoundStyle::round_to_nearest;
    using ElementScalar = float;
    using DefaultOperation = cutlass::epilogue::fusion::LinearCombination<ElementD, ElementCompute, ElementC,
                                                                          ElementScalar, RoundStyle>;

    using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
        ArchTag, OperatorClass, MmaTileShape, ClusterShape, cutlass::epilogue::collective::EpilogueTileAuto,
        ElementAccumulator, ElementCompute, ElementC, std::conditional_t<SwapAB, LayoutCTranspose, LayoutC>,
        AlignmentC, ElementD, std::conditional_t<SwapAB, LayoutDTranspose, LayoutD>, AlignmentD,
        EpilogueScheduler, DefaultOperation>::CollectiveOp;

    using CollectiveMainloop = std::conditional_t<
        SwapAB,
        typename cutlass::gemm::collective::CollectiveBuilder<
            ArchTag, OperatorClass, ElementB, cute::tuple<LayoutBTranspose, LayoutSFA>, AlignmentB, ElementA,
            cute::tuple<LayoutATranspose, LayoutSFB>, AlignmentA, ElementAccumulator, MmaTileShape,
            ClusterShape,
            cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
                sizeof(typename CollectiveEpilogue::SharedStorage))>,
            MainloopScheduler>::CollectiveOp,
        typename cutlass::gemm::collective::CollectiveBuilder<
            ArchTag, OperatorClass, ElementA, cute::tuple<LayoutA, LayoutSFA>, AlignmentA, ElementB,
            cute::tuple<LayoutB, LayoutSFB>, AlignmentB, ElementAccumulator, MmaTileShape, ClusterShape,
            cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
                sizeof(typename CollectiveEpilogue::SharedStorage))>,
            MainloopScheduler>::CollectiveOp>;

    using KernelType =
        EnableSm120Family<cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, CollectiveMainloop,
                                                               CollectiveEpilogue>>;

    struct GemmKernel : public KernelType {};
};

template <typename OutType> struct Sm120Fp8DefaultConfig {
    using KernelSchedule = cutlass::gemm::collective::KernelScheduleAuto;
    using EpilogueSchedule = cutlass::epilogue::collective::EpilogueScheduleAuto;
    using TileShape = Shape<_128, _128, _128>;
    using ClusterShape = Shape<_1, _1, _1>;
    using Gemm = CutlassFp8BlockwiseGemm<OutType, 1, 128, 128, TileShape, ClusterShape, EpilogueSchedule,
                                         KernelSchedule, false>;
};
template <typename OutType, int TileRows> struct Sm120Fp8SwapABConfig {
    using KernelSchedule = cutlass::gemm::KernelTmaWarpSpecializedBlockwiseCooperativeSm120;
    using EpilogueSchedule = cutlass::epilogue::collective::EpilogueScheduleAuto;
    using TileShape = Shape<_128, Int<TileRows>, _128>;
    using ClusterShape = Shape<_1, _1, _1>;
    using Gemm = CutlassFp8BlockwiseGemm<OutType, 128, 1, 128, TileShape, ClusterShape, EpilogueSchedule,
                                         KernelSchedule, true>;
};
template <typename Gemm>
static bool RunCutlassFp8Blockwise(cutlass::float_e4m3_t *input, cutlass::float_e4m3_t *weightTN,
                                   float *inputScales, float *weightScales, typename Gemm::ElementD *output,
                                   int batch, int outFeatures, int inFeatures, cudaStream_t stream) {
    static constexpr bool swapAB = Gemm::swap_ab;
    using GemmKernel = typename Gemm::GemmKernel;
    using StrideA = typename GemmKernel::StrideA;
    using StrideB = typename GemmKernel::StrideB;
    using StrideC = typename GemmKernel::StrideC;
    using StrideD = typename GemmKernel::StrideD;
    using LayoutSFA = typename Gemm::LayoutSFA;
    using LayoutSFB = typename Gemm::LayoutSFB;
    using ScaleConfig = typename Gemm::ScaleConfig;

    StrideA aStride = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(batch, inFeatures, 1));
    StrideB bStride = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(outFeatures, inFeatures, 1));
    StrideC cStride = cutlass::make_cute_packed_stride(
        StrideC{}, swapAB ? cute::make_shape(outFeatures, batch, 1) : cute::make_shape(batch, outFeatures, 1));
    StrideD dStride = cutlass::make_cute_packed_stride(
        StrideD{}, swapAB ? cute::make_shape(outFeatures, batch, 1) : cute::make_shape(batch, outFeatures, 1));

    LayoutSFA layoutSFA =
        swapAB ? ScaleConfig::tile_atom_to_shape_SFA(cute::make_shape(outFeatures, batch, inFeatures, 1))
               : ScaleConfig::tile_atom_to_shape_SFA(cute::make_shape(batch, outFeatures, inFeatures, 1));
    LayoutSFB layoutSFB =
        swapAB ? ScaleConfig::tile_atom_to_shape_SFB(cute::make_shape(outFeatures, batch, inFeatures, 1))
               : ScaleConfig::tile_atom_to_shape_SFB(cute::make_shape(batch, outFeatures, inFeatures, 1));

    typename GemmKernel::MainloopArguments mainloopArgs{};
    mainloopArgs.layout_SFA = layoutSFA;
    mainloopArgs.layout_SFB = layoutSFB;
    if constexpr (swapAB) {
        mainloopArgs.ptr_A = weightTN;
        mainloopArgs.dA = bStride;
        mainloopArgs.ptr_B = input;
        mainloopArgs.dB = aStride;
        mainloopArgs.ptr_SFA = weightScales;
        mainloopArgs.ptr_SFB = inputScales;
    } else {
        mainloopArgs.ptr_A = input;
        mainloopArgs.dA = aStride;
        mainloopArgs.ptr_B = weightTN;
        mainloopArgs.dB = bStride;
        mainloopArgs.ptr_SFA = inputScales;
        mainloopArgs.ptr_SFB = weightScales;
    }

    auto problemShape = swapAB ? cute::make_shape(outFeatures, batch, inFeatures, 1)
                               : cute::make_shape(batch, outFeatures, inFeatures, 1);
    typename GemmKernel::EpilogueArguments epilogueArgs{{}, output, cStride, output, dStride};
    cutlass::KernelHardwareInfo hwInfo;
    int device = 0;
    cudaGetDevice(&device);
    hwInfo.device_id = device;
    cudaDeviceGetAttribute(&hwInfo.sm_count, cudaDevAttrMultiProcessorCount, device);
    typename GemmKernel::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, problemShape, mainloopArgs,
                                        epilogueArgs, hwInfo};

    using GemmOp = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
    GemmOp gemm;
    cutlass::Status status = gemm.can_implement(args);
    if (status != cutlass::Status::kSuccess) {
        return false;
    }
    size_t workspaceBytes = GemmOp::get_workspace_size(args);
    // All selected kernels use a single CTA cluster and no dynamic scratch.
    if (workspaceBytes > 0)
        return false;
    return gemm.run(args, nullptr, stream) == cutlass::Status::kSuccess;
}

} // namespace fastmuse::blockwise

namespace fastmuse {
template <int Rows>
bool tile(void *x, void *w, float *sx, float *sw, void *y, int m, int n, int k, cudaStream_t stream) {
    using namespace blockwise;
    using Out = cutlass::bfloat16_t;
    using Config = std::conditional_t<Rows == 128, Sm120Fp8DefaultConfig<Out>, Sm120Fp8SwapABConfig<Out, Rows>>;
    return RunCutlassFp8Blockwise<typename Config::Gemm>((cutlass::float_e4m3_t *)x, (cutlass::float_e4m3_t *)w,
                                                         sx, sw, (Out *)y, m, n, k, stream);
}
template bool tile<FASTMUSE_TILE>(void *, void *, float *, float *, void *, int, int, int, cudaStream_t);
} // namespace fastmuse
