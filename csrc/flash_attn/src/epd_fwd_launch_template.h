/******************************************************************************
 * EPD-Attention launch template for vLLM's FlashAttention fork.
 *
 * Provides:
 *   - epd_fused_tb_fwd_kernel: __global__ kernel
 *   - run_epd_fused_fwd: host-side launcher
 *   - run_epd_fused_mha_fwd_hdim128: trait selection
 ******************************************************************************/

#pragma once

#include "namespace_config.h"
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>

#include "static_switch.h"
#include "flash.h"
#include "flash_fwd_kernel.h"
#include "epd_fwd_kernel.h"

namespace FLASH_NAMESPACE {

// Reuse arch detection from flash_fwd_launch_template.h
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define EPD_ARCH_SUPPORTS_FLASH
#define EPD_KERNEL_PARAM_MODIFIER __grid_constant__
#else
#define EPD_KERNEL_PARAM_MODIFIER
#endif

#define EPD_FLASH_UNSUPPORTED_ARCH printf("FATAL: EPD-Attention requires sm80 or newer!");

////////////////////////////////////////////////////////////////////////////////////////////////////
// __global__ kernel
////////////////////////////////////////////////////////////////////////////////////////////////////

template<typename Ktraits_a, typename Ktraits_b,
    bool Is_dropout, bool Is_causal_a, bool Is_causal_b,
    bool Is_local_a, bool Is_local_b,
    bool Has_alibi,
    bool Is_even_MN_a, bool Is_even_K_a,
    bool Is_even_MN_b, bool Is_even_K_b,
    bool Is_softcap, bool Return_softmax,
    bool IsSplit_a, bool IsSplit_b,
    bool Append_KV_b, int FusedOp,
    bool UseSplit_a, bool UseSplit_b>
__global__ void epd_fused_tb_fwd_kernel(
    EPD_KERNEL_PARAM_MODIFIER const Flash_fwd_params params_a,
    EPD_KERNEL_PARAM_MODIFIER const Flash_fwd_params params_b,
    int *tbAssign)
{
#if defined(EPD_ARCH_SUPPORTS_FLASH)
    static_assert(!(Is_causal_a && Is_local_a));
    static_assert(!(Is_causal_b && Is_local_b));
    epd::compute_epd_fused_tb_attn<Ktraits_a, Ktraits_b,
        Is_dropout, Is_causal_a, Is_causal_b, Is_local_a, Is_local_b, Has_alibi,
        Is_even_MN_a, Is_even_K_a, Is_even_MN_b, Is_even_K_b,
        Is_softcap, Return_softmax, IsSplit_a, IsSplit_b, Append_KV_b, FusedOp,
        UseSplit_a, UseSplit_b>
        (params_a, params_b, tbAssign);
#else
    EPD_FLASH_UNSUPPORTED_ARCH
#endif
}

// Reuse the combine kernel from FlashAttention
template<typename Kernel_traits, int kBlockM, int Log_max_splits, bool Is_even_K>
__global__ void epd_fwd_splitkv_combine_kernel(EPD_KERNEL_PARAM_MODIFIER const Flash_fwd_params params) {
    static_assert(Log_max_splits >= 1);
    combine_attn_seqk_parallel<Kernel_traits, kBlockM, Log_max_splits, Is_even_K>(params);
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// Host-side launcher
////////////////////////////////////////////////////////////////////////////////////////////////////

template<typename Ktraits_a, typename Ktraits_b,
    bool Is_dropout, bool Is_causal_a, int fused_op, bool IsSplit_b, bool IsSplit_a = false>
void run_epd_fused_fwd(Flash_fwd_params &params_a, Flash_fwd_params &params_b, cudaStream_t stream) {

    assert(params_a.h == params_b.h);
    assert(params_a.d == params_b.d);

    const int num_m_block_a = (params_a.seqlen_q + Ktraits_a::kBlockM - 1) / Ktraits_a::kBlockM;
    const int num_m_block_b = (params_b.seqlen_q + Ktraits_b::kBlockM - 1) / Ktraits_b::kBlockM;

    size_t num_blocks_a = num_m_block_a * params_a.b * params_a.h * params_a.num_splits;
    size_t num_blocks_b;
    if constexpr (IsSplit_b) {
        num_blocks_b = num_m_block_b * params_b.num_splits * params_b.b * params_b.h;
    } else {
        num_blocks_b = num_m_block_b * params_b.b * params_b.h;
    }

    const bool is_even_MN_a = params_a.cu_seqlens_q == nullptr && params_a.cu_seqlens_k == nullptr
        && params_a.seqlen_k % Ktraits_a::kBlockN == 0 && params_a.seqlen_q % Ktraits_a::kBlockM == 0;
    const bool is_even_MN_b = params_b.cu_seqlens_q == nullptr && params_b.cu_seqlens_k == nullptr
        && params_b.seqlen_k % Ktraits_b::kBlockN == 0 && params_b.seqlen_q % Ktraits_b::kBlockM == 0;

    assert(params_a.alibi_slopes_ptr == nullptr);
    assert(params_b.alibi_slopes_ptr == nullptr);
    assert(params_a.softcap == 0.0);
    assert(params_b.softcap == 0.0);

    constexpr static bool IsEvenKConst = true;
    BOOL_SWITCH(is_even_MN_a, IsEvenMNConst_a, [&] {
        BOOL_SWITCH(is_even_MN_b, IsEvenMNConst_b, [&] {
            BOOL_SWITCH(params_b.knew_ptr != nullptr, Append_KV_b, [&] {
            BOOL_SWITCH(params_b.is_causal, Is_causal_b, [&] {
                LOCAL_SWITCH((params_a.window_size_left >= 0 || params_a.window_size_right >= 0) && !Is_causal_a, Is_local_a, [&] {
                    LOCAL_SWITCH((params_b.window_size_left >= 0 || params_b.window_size_right >= 0) && !Is_causal_b, Is_local_b, [&] {
                        BOOL_SWITCH(IsSplit_a || params_a.block_table != nullptr, UseSplit_a, [&] {
                        BOOL_SWITCH(IsSplit_b || Append_KV_b || params_b.cache_batch_idx != nullptr || params_b.block_table != nullptr, UseSplit_b, [&] {
                            constexpr static bool ReturnSoftmaxConst = false;

                            // Cached tbAssign buffer (avoid cudaMalloc per call)
                            auto numSMs = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
                            static int *tbAssign = nullptr;
                            static int tbAssign_size = 0;
                            int needed = numSMs + 2;
                            if (tbAssign == nullptr || tbAssign_size < needed) {
                                if (tbAssign != nullptr) cudaFree(tbAssign);
                                cudaMalloc(&tbAssign, sizeof(int) * needed);
                                tbAssign_size = needed;
                            }
                            cudaMemsetAsync(tbAssign, 0, sizeof(int) * needed, stream);

                            static constexpr int num_threads = Ktraits_a::kNThreads > Ktraits_b::kNThreads
                                ? Ktraits_a::kNThreads : Ktraits_b::kNThreads;
                            static constexpr int blk_factor_a = num_threads / Ktraits_a::kNThreads;
                            static constexpr int blk_factor_b = num_threads / Ktraits_b::kNThreads;

                            dim3 grid = dim3(
                                (num_blocks_a + blk_factor_a - 1) / blk_factor_a
                                + (num_blocks_b + blk_factor_b - 1) / blk_factor_b,
                                1, 1);
                            size_t smem_size = max(Ktraits_a::kSmemSize * blk_factor_a,
                                                   Ktraits_b::kSmemSize * blk_factor_b);

                            auto kernel = &epd_fused_tb_fwd_kernel<Ktraits_a, Ktraits_b,
                                Is_dropout && !false, Is_causal_a, Is_causal_b,
                                Is_local_a && !Is_causal_a, Is_local_b && !Is_causal_b, false,
                                IsEvenMNConst_a && IsEvenKConst && !Is_local_a && !ReturnSoftmaxConst && Ktraits_a::kHeadDim <= 128, IsEvenKConst,
                                IsEvenMNConst_b && !Append_KV_b && IsEvenKConst && !Is_local_b && Ktraits_b::kHeadDim <= 128, IsEvenKConst,
                                false, ReturnSoftmaxConst && Is_dropout && !false,
                                IsSplit_a, IsSplit_b, Append_KV_b, fused_op,
                                UseSplit_a, UseSplit_b>;

                            if (smem_size >= 48 * 1024) {
                                C10_CUDA_CHECK(cudaFuncSetAttribute(
                                    kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
                            }
                            kernel<<<grid, num_threads, smem_size, stream>>>(params_a, params_b, tbAssign);
                            C10_CUDA_KERNEL_LAUNCH_CHECK();

                        // Split-KV combine for phase_a
                        // Use 128-thread traits for combine kernel (it asserts kNThreads==128)
                        if (params_a.num_splits > 1) {
                            using CombineTraits_a = Flash_fwd_kernel_traits<Ktraits_a::kHeadDim, 128, 64, 4, false, false, typename Ktraits_a::Element>;
                            constexpr static int kBlockM_a = Ktraits_a::kHeadDim % 128 == 0 ? 4 : (Ktraits_a::kHeadDim % 64 == 0 ? 8 : 16);
                            dim3 grid_combine((params_a.b * params_a.h * params_a.seqlen_q + kBlockM_a - 1) / kBlockM_a);
                            auto launch_combine = [&](auto log_splits) {
                                epd_fwd_splitkv_combine_kernel<CombineTraits_a, kBlockM_a, decltype(log_splits)::value, IsEvenKConst>
                                    <<<grid_combine, 128, 0, stream>>>(params_a);
                            };
                            if (params_a.num_splits <= 2) launch_combine(std::integral_constant<int, 1>{});
                            else if (params_a.num_splits <= 4) launch_combine(std::integral_constant<int, 2>{});
                            else if (params_a.num_splits <= 8) launch_combine(std::integral_constant<int, 3>{});
                            else if (params_a.num_splits <= 16) launch_combine(std::integral_constant<int, 4>{});
                            else if (params_a.num_splits <= 32) launch_combine(std::integral_constant<int, 5>{});
                            else if (params_a.num_splits <= 64) launch_combine(std::integral_constant<int, 6>{});
                            else if (params_a.num_splits <= 128) launch_combine(std::integral_constant<int, 7>{});
                        }

                        // Split-KV combine for phase_b
                        if (params_b.num_splits > 1) {
                            using CombineTraits_b = Flash_fwd_kernel_traits<Ktraits_b::kHeadDim, 128, 64, 4, false, false, typename Ktraits_b::Element>;
                            constexpr static int kBlockM_b = Ktraits_b::kHeadDim % 128 == 0 ? 4 : (Ktraits_b::kHeadDim % 64 == 0 ? 8 : 16);
                            dim3 grid_combine((params_b.b * params_b.h * params_b.seqlen_q + kBlockM_b - 1) / kBlockM_b);
                            auto launch_combine = [&](auto log_splits) {
                                epd_fwd_splitkv_combine_kernel<CombineTraits_b, kBlockM_b, decltype(log_splits)::value, IsEvenKConst>
                                    <<<grid_combine, 128, 0, stream>>>(params_b);
                            };
                            if (params_b.num_splits <= 2) launch_combine(std::integral_constant<int, 1>{});
                            else if (params_b.num_splits <= 4) launch_combine(std::integral_constant<int, 2>{});
                            else if (params_b.num_splits <= 8) launch_combine(std::integral_constant<int, 3>{});
                            else if (params_b.num_splits <= 16) launch_combine(std::integral_constant<int, 4>{});
                            else if (params_b.num_splits <= 32) launch_combine(std::integral_constant<int, 5>{});
                            else if (params_b.num_splits <= 64) launch_combine(std::integral_constant<int, 6>{});
                            else if (params_b.num_splits <= 128) launch_combine(std::integral_constant<int, 7>{});
                        }

                        });
                        });
                    });
                });
            });
            });
        });
    });
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// Trait selection per fusedOp
////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename T, int Headdim, bool Is_causal_a, int fusedOp, bool SplitB>
void run_epd_fused_mha_fwd_(Flash_fwd_params &params_a, Flash_fwd_params &params_b, cudaStream_t stream);

template <typename T, bool Is_causal_a, int fusedOp, bool SplitB>
void run_epd_fused_mha_fwd_hdim128(Flash_fwd_params &params_a, Flash_fwd_params &params_b, cudaStream_t stream) {
    constexpr static int Headdim = 128;
    constexpr static bool Is_dropout = false;
    using Ktraits = Flash_fwd_kernel_traits<Headdim, 128, 64, 4, false, false, T>;

    if constexpr (fusedOp & 8) {
        const bool a_split = params_a.num_splits > 1;
        constexpr int QDim_b = SplitB ? 64 : 16;
        constexpr int KVDim_b = SplitB ? 128 : 32;
        constexpr int Warps_b = SplitB ? 4 : 1;
        using traits_b = Flash_fwd_kernel_traits<Headdim, QDim_b, KVDim_b, Warps_b, false, false, T>;

        if (!a_split) {
            if constexpr (fusedOp & 2) {
                using traits_a = Flash_fwd_kernel_traits<Headdim, 64, 32, 2, false, false, T>;
                run_epd_fused_fwd<traits_a, traits_b, Is_dropout, Is_causal_a, fusedOp, SplitB>(params_a, params_b, stream);
            } else if constexpr (fusedOp & 4) {
                using traits_a = Flash_fwd_kernel_traits<Headdim, 16, 32, 1, false, false, T>;
                run_epd_fused_fwd<traits_a, traits_b, Is_dropout, Is_causal_a, fusedOp, SplitB>(params_a, params_b, stream);
            } else {
                using traits_a = Flash_fwd_kernel_traits<Headdim, 128, 64, 4, false, false, T>;
                run_epd_fused_fwd<traits_a, traits_b, Is_dropout, Is_causal_a, fusedOp, SplitB>(params_a, params_b, stream);
            }
        } else {
            constexpr int PrefillSplit = true;
            using traits_a = Flash_fwd_kernel_traits<Headdim, 64, 128, 4, false, false, T>;
            run_epd_fused_fwd<traits_a, traits_b, Is_dropout, Is_causal_a, fusedOp, SplitB, PrefillSplit>(params_a, params_b, stream);
        }
    }
}

} // namespace FLASH_NAMESPACE
