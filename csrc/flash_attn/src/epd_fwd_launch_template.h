/******************************************************************************
 * EPD-Attention launch template.
 *
 * Provides:
 *   - epd_fused_fwd_kernel:             __global__ kernel
 *   - run_epd_fused_fwd:                host launcher (grid, tbAssign, combine)
 *   - run_epd_fused_mha_fwd_hdim128:    trait selection
 ******************************************************************************/

#pragma once

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#include "namespace_config.h"
#include "static_switch.h"
#include "hardware_info.h"
#include "flash.h"
#include "flash_fwd_kernel.h"
#include "epd_fwd_kernel.h"

namespace FLASH_NAMESPACE {

// Determine if the architecture supports FLASH
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define EPD_ARCH_SUPPORTS_FLASH
#define EPD_KERNEL_PARAM_MODIFIER __grid_constant__
#else
#define EPD_KERNEL_PARAM_MODIFIER
#endif

////////////////////////////////////////////////////////////////////////////////////////////////////
// __global__ EPD fused kernel
////////////////////////////////////////////////////////////////////////////////////////////////////

template<typename Ktraits_a, typename Ktraits_b,
    bool Is_causal_a, bool Is_causal_b,
    bool Is_even_MN_a, bool Is_even_MN_b,
    bool UseSplit_a, bool UseSplit_b>
__global__ void epd_fused_fwd_kernel(
    EPD_KERNEL_PARAM_MODIFIER const Flash_fwd_params params_a,
    EPD_KERNEL_PARAM_MODIFIER const Flash_fwd_params params_b,
    int *tbAssign)
{
#if defined(EPD_ARCH_SUPPORTS_FLASH)
    epd::compute_epd_fused_attn<Ktraits_a, Ktraits_b,
        Is_causal_a, Is_causal_b,
        Is_even_MN_a, Is_even_MN_b,
        UseSplit_a, UseSplit_b>
        (params_a, params_b, tbAssign);
#else
    printf("FATAL: EPD-Attention requires sm80 or newer!");
#endif
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// Split-KV combine kernel (reuses FA2's combine_attn_seqk_parallel)
////////////////////////////////////////////////////////////////////////////////////////////////////

template<typename Kernel_traits, int kBlockM, int Log_max_splits, bool Is_even_K>
__global__ void epd_fwd_splitkv_combine_kernel(
    EPD_KERNEL_PARAM_MODIFIER const Flash_fwd_params params)
{
    static_assert(Log_max_splits >= 1);
    FLASH_NAMESPACE::combine_attn_seqk_parallel<Kernel_traits, kBlockM, Log_max_splits, Is_even_K>(params);
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// Helper: launch split-KV combine for one phase
////////////////////////////////////////////////////////////////////////////////////////////////////

template<typename Ktraits>
void launch_splitkv_combine(Flash_fwd_params &params, cudaStream_t stream) {
    if (params.num_splits <= 1) return;

    constexpr static int kBlockM = Ktraits::kHeadDim % 128 == 0 ? 4
                                 : (Ktraits::kHeadDim % 64 == 0 ? 8 : 16);
    dim3 grid_combine((params.b * params.h * params.seqlen_q + kBlockM - 1) / kBlockM);
    constexpr int num_threads = 128;

    constexpr bool IsEvenKConst = true;  // hdim=128 always even

    if (params.num_splits <= 2) {
        epd_fwd_splitkv_combine_kernel<Ktraits, kBlockM, 1, IsEvenKConst>
            <<<grid_combine, num_threads, 0, stream>>>(params);
    } else if (params.num_splits <= 4) {
        epd_fwd_splitkv_combine_kernel<Ktraits, kBlockM, 2, IsEvenKConst>
            <<<grid_combine, num_threads, 0, stream>>>(params);
    } else if (params.num_splits <= 8) {
        epd_fwd_splitkv_combine_kernel<Ktraits, kBlockM, 3, IsEvenKConst>
            <<<grid_combine, num_threads, 0, stream>>>(params);
    } else if (params.num_splits <= 16) {
        epd_fwd_splitkv_combine_kernel<Ktraits, kBlockM, 4, IsEvenKConst>
            <<<grid_combine, num_threads, 0, stream>>>(params);
    } else if (params.num_splits <= 32) {
        epd_fwd_splitkv_combine_kernel<Ktraits, kBlockM, 5, IsEvenKConst>
            <<<grid_combine, num_threads, 0, stream>>>(params);
    } else if (params.num_splits <= 64) {
        epd_fwd_splitkv_combine_kernel<Ktraits, kBlockM, 6, IsEvenKConst>
            <<<grid_combine, num_threads, 0, stream>>>(params);
    } else if (params.num_splits <= 128) {
        epd_fwd_splitkv_combine_kernel<Ktraits, kBlockM, 7, IsEvenKConst>
            <<<grid_combine, num_threads, 0, stream>>>(params);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// Host-side launcher: grid config, tbAssign alloc, kernel launch, combine
////////////////////////////////////////////////////////////////////////////////////////////////////

template<typename Ktraits_a, typename Ktraits_b,
    bool Is_causal_a, bool Is_causal_b,
    bool UseSplit_a, bool UseSplit_b>
void run_epd_fused_fwd(Flash_fwd_params &params_a, Flash_fwd_params &params_b, cudaStream_t stream) {
    static_assert(!Ktraits_b::Is_Q_in_regs, "SplitKV implementation does not support Is_Q_in_regs");
    static_assert(!Ktraits_b::Share_Q_K_smem, "SplitKV implementation does not support Share_Q_K_smem");
    static_assert(Ktraits_a::kNThreads >= Ktraits_b::kNThreads,
        "Phase A must have >= threads than phase B");

    const int num_m_block_a = (params_a.seqlen_q + Ktraits_a::kBlockM - 1) / Ktraits_a::kBlockM;
    const int num_m_block_b = (params_b.seqlen_q + Ktraits_b::kBlockM - 1) / Ktraits_b::kBlockM;

    const int blocks_a = UseSplit_a
        ? num_m_block_a * params_a.num_splits * params_a.b * params_a.h
        : num_m_block_a * params_a.b * params_a.h;
    const int blocks_b = UseSplit_b
        ? num_m_block_b * params_b.num_splits * params_b.b * params_b.h
        : num_m_block_b * params_b.b * params_b.h;

    const bool is_even_MN_a = params_a.cu_seqlens_q == nullptr && params_a.cu_seqlens_k == nullptr
        && params_a.seqlen_k % Ktraits_a::kBlockN == 0 && params_a.seqlen_q % Ktraits_a::kBlockM == 0;
    const bool is_even_MN_b = params_b.cu_seqlens_q == nullptr && params_b.cu_seqlens_k == nullptr
        && params_b.seqlen_k % Ktraits_b::kBlockN == 0 && params_b.seqlen_q % Ktraits_b::kBlockM == 0;

    // tbAssign buffer: [0..numSMs-1] = per-SM counters, [numSMs] = phase_a counter, [numSMs+1] = phase_b counter
    auto numSMs = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    static int *tbAssign = nullptr;
    static int tbAssign_size = 0;
    if (tbAssign == nullptr || tbAssign_size < numSMs + 2) {
        if (tbAssign != nullptr) cudaFree(tbAssign);
        tbAssign_size = numSMs + 2;
        cudaMalloc(&tbAssign, sizeof(int) * tbAssign_size);
    }
    cudaMemsetAsync(tbAssign, 0, sizeof(int) * (numSMs + 2), stream);

    constexpr int num_threads = Ktraits_a::kNThreads;
    // blk_factor: how many virtual decode CTAs fit per physical CTA
    constexpr int blk_factor_b = Ktraits_a::kNThreads / Ktraits_b::kNThreads;
    const int slots_b = (blocks_b + blk_factor_b - 1) / blk_factor_b;
    dim3 grid(blocks_a + slots_b, 1, 1);
    // smem must fit all virtual CTAs for decode, or one prefill CTA
    size_t smem_size = std::max((size_t)Ktraits_a::kSmemSize,
                                (size_t)Ktraits_b::kSmemSize * blk_factor_b);

    BOOL_SWITCH(is_even_MN_a, IsEvenMNConst_a, [&] {
        BOOL_SWITCH(is_even_MN_b, IsEvenMNConst_b, [&] {
            // Collapse IsEvenMN with other conditions (same trick as FA2):
            // Only use the even-MN fast path when hdim <= 128 (always true for us)
            constexpr bool IsEvenMN_a = IsEvenMNConst_a && Ktraits_a::kHeadDim <= 128;
            constexpr bool IsEvenMN_b = IsEvenMNConst_b && Ktraits_b::kHeadDim <= 128;

            auto kernel = &epd_fused_fwd_kernel<Ktraits_a, Ktraits_b,
                Is_causal_a, Is_causal_b,
                IsEvenMN_a, IsEvenMN_b,
                UseSplit_a, UseSplit_b>;

            if (smem_size >= 48 * 1024) {
                C10_CUDA_CHECK(cudaFuncSetAttribute(
                    kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
            }
            kernel<<<grid, num_threads, smem_size, stream>>>(params_a, params_b, tbAssign);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        });
    });

    // Split-KV combine for each phase (only if using split path)
    if constexpr (UseSplit_a) {
        launch_splitkv_combine<Ktraits_a>(params_a, stream);
    }
    if constexpr (UseSplit_b) {
        launch_splitkv_combine<Ktraits_b>(params_b, stream);
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// Trait selection: pick tile sizes for each phase
////////////////////////////////////////////////////////////////////////////////////////////////////

template<typename T, bool Is_causal_a, bool Is_causal_b, bool UseSplit_a, bool UseSplit_b>
void run_epd_fused_mha_fwd_hdim128(Flash_fwd_params &params_a, Flash_fwd_params &params_b, cudaStream_t stream) {
    constexpr static int Headdim = 128;

    // Phase B (decode): 1 warp, kBlockM=16, kBlockN=32 → 20 KB smem (non-split only)
    // Split-KV not supported with 1-warp traits (oaccum copy needs 128 threads).
    // Excess threads exit early in epd_fwd_kernel.h.
    static_assert(!UseSplit_b, "1-warp decode traits do not support split-KV");
    using traits_b = Flash_fwd_kernel_traits<Headdim, 16, 32, 1, false, false, T>;

    // Phase A tile size depends on GPU's smem capacity:
    //   A100+ (≥164 KB/SM): standard 128×64 tiles (64 KB) → occupancy 2
    //   A10G  (100 KB/SM):  smaller 64×64 tiles (48 KB) → occupancy 2
    auto smem_per_sm = at::cuda::getCurrentDeviceProperties()->sharedMemPerMultiprocessor;

    if (smem_per_sm >= 164 * 1024) {
        // A100/H100: standard FA2 prefill tiles, no performance penalty
        using traits_a = Flash_fwd_kernel_traits<Headdim, 128, 64, 4, false, false, T>;
        run_epd_fused_fwd<traits_a, traits_b, Is_causal_a, Is_causal_b, UseSplit_a, UseSplit_b>(
            params_a, params_b, stream);
    } else {
        // A10G/L40: smaller prefill tiles to fit 2 CTAs in 100 KB
        using traits_a = Flash_fwd_kernel_traits<Headdim, 64, 64, 4, false, false, T>;
        run_epd_fused_fwd<traits_a, traits_b, Is_causal_a, Is_causal_b, UseSplit_a, UseSplit_b>(
            params_a, params_b, stream);
    }
}

} // namespace FLASH_NAMESPACE
