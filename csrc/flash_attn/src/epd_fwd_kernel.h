/******************************************************************************
 * EPD-Attention: Generalized 2-phase fused attention scheduler.
 *
 * Fuses any pair of attention phases (E+D, P+D, E+P) into a single kernel
 * launch with SM-aware threadblock scheduling.
 *
 * Grafted onto vLLM's FlashAttention fork — calls the existing
 * compute_attn_1rowblock / compute_attn_1rowblock_splitkv with
 * remapped tidx and smem pointers.
 ******************************************************************************/

#pragma once

#include "namespace_config.h"
#include "flash_fwd_kernel.h"

namespace epd {

using namespace cute;

////////////////////////////////////////////////////////////////////////////////////////////////////
// EPD 2-phase fused TB scheduler + dispatch
////////////////////////////////////////////////////////////////////////////////////////////////////

template<typename Ktraits_a, typename Ktraits_b,
    bool Is_dropout,
    bool Is_causal_a, bool Is_causal_b,
    bool Is_local_a, bool Is_local_b,
    bool Has_alibi,
    bool Is_even_MN_a, bool Is_even_K_a,
    bool Is_even_MN_b, bool Is_even_K_b,
    bool Is_softcap, bool Return_softmax,
    bool IsSplit_a, bool IsSplit_b,
    bool Append_KV_b,
    int FusedOp,
    bool UseSplit_a, bool UseSplit_b,
    typename Params>
inline __device__ void compute_epd_fused_tb_attn(
    const Params &params_a, const Params &params_b, int *tbAssign)
{
    // Shared memory
    extern __shared__ char smem_[];

    int tidx = threadIdx.x;

    // --- Step 1: Count work for each phase ---

    const int num_mblocks_a = (params_a.seqlen_q + Ktraits_a::kBlockM - 1) / Ktraits_a::kBlockM;
    const int num_mblocks_b = (params_b.seqlen_q + Ktraits_b::kBlockM - 1) / Ktraits_b::kBlockM;

    static constexpr int max_threads = Ktraits_a::kNThreads > Ktraits_b::kNThreads
                                     ? Ktraits_a::kNThreads : Ktraits_b::kNThreads;
    static constexpr int blk_factor_a = max_threads / Ktraits_a::kNThreads;
    static constexpr int blk_factor_b = max_threads / Ktraits_b::kNThreads;

    const int blocks_a = (IsSplit_a ? num_mblocks_a * params_a.b * params_a.h * params_a.num_splits
                                    : num_mblocks_a * params_a.b * params_a.h);
    const int blocks_b = (IsSplit_b ? num_mblocks_b * params_b.b * params_b.h * params_b.num_splits
                                    : num_mblocks_b * params_b.b * params_b.h);

    // --- Step 2: Thread 0 runs SM-aware scheduler ---

    int op = 0;
    int linear_block_id;

    if (threadIdx.x == 0) {
        int num_SMs;
        asm volatile("mov.u32 %0, %nsmid;" : "=r"(num_SMs));
        asm volatile("mov.u32 %0, %smid;" : "=r"(linear_block_id));

        const int slots_a = (blocks_a + blk_factor_a - 1) / blk_factor_a;
        const int slots_b = (blocks_b + blk_factor_b - 1) / blk_factor_b;

        // Proportional scheduling
        if constexpr (FusedOp & 1) {
            if (slots_a <= slots_b) {
                const int total_tags = slots_b / slots_a + 1;
                op = (atomicAdd(&tbAssign[linear_block_id], 1) % total_tags);
                if (op > 0) op = 1;
            } else {
                const int a_tags = slots_a / slots_b;
                op = (atomicAdd(&tbAssign[linear_block_id], 1) % (a_tags + 1));
                if (op < a_tags) op = 0; else op = 1;
            }
        } else {
            op = atomicAdd(&tbAssign[linear_block_id], 1) % 2;
        }

        // Grab block ID
        linear_block_id = atomicAdd(&tbAssign[num_SMs + op], 1);

        // Work stealing
        if (op == 0 && linear_block_id >= slots_a) {
            linear_block_id = atomicAdd(&tbAssign[num_SMs + 1], 1);
            op = !op;
        } else if (op == 1 && linear_block_id >= slots_b) {
            op = !op;
            linear_block_id = atomicAdd(&tbAssign[num_SMs + 0], 1);
        }

        ((int*)smem_)[0] = linear_block_id;
        ((int*)smem_)[1] = op;
    }

    __syncthreads();
    linear_block_id = ((int*)smem_)[0];
    op = ((int*)smem_)[1];
    __syncthreads();

    // --- Step 3: Dispatch ---

    if (op == 0) {
        // Phase A
        char *smem_map = smem_;
        if constexpr (blk_factor_a > 1) {
            int blk_shift = threadIdx.x / Ktraits_a::kNThreads;
            linear_block_id = linear_block_id * blk_factor_a + blk_shift;
            smem_map += blk_shift * Ktraits_a::kSmemSize;
            tidx = tidx % Ktraits_a::kNThreads;
        }
        if (linear_block_id >= blocks_a) return;

        if constexpr (UseSplit_a) {
            const int num_n_splits = params_a.num_splits;
            const int m_block     = linear_block_id % num_mblocks_a;
            const int n_split_idx = (linear_block_id / num_mblocks_a) % num_n_splits;
            const int bidb        = (linear_block_id / num_mblocks_a / num_n_splits) % params_a.b;
            const int bidh        = (linear_block_id / num_mblocks_a / num_n_splits / params_a.b) % params_a.h;

            FLASH_NAMESPACE::compute_attn_1rowblock_splitkv<Ktraits_a, Is_causal_a, Is_local_a,
                Has_alibi, Is_even_MN_a, Is_even_K_a, Is_softcap, IsSplit_a, /*Append_KV=*/false>
                (params_a, bidb, bidh, m_block, n_split_idx, num_n_splits, tidx, smem_map);
        } else {
            const int m_block = linear_block_id % num_mblocks_a;
            const int bidb    = (linear_block_id / num_mblocks_a) % params_a.b;
            const int bidh    = (linear_block_id / num_mblocks_a / params_a.b) % params_a.h;

            FLASH_NAMESPACE::compute_attn_1rowblock<Ktraits_a, Is_dropout, Is_causal_a,
                Is_local_a, Has_alibi, Is_even_MN_a, Is_even_K_a, Is_softcap, Return_softmax>
                (params_a, bidb, bidh, m_block, tidx, smem_map);
        }
    } else {
        // Phase B
        char *smem_map = smem_;
        if constexpr (blk_factor_b > 1) {
            int blk_shift = threadIdx.x / Ktraits_b::kNThreads;
            linear_block_id = linear_block_id * blk_factor_b + blk_shift;
            smem_map += blk_shift * Ktraits_b::kSmemSize;
            tidx = tidx % Ktraits_b::kNThreads;
        }
        if (linear_block_id >= blocks_b) return;

        if constexpr (UseSplit_b) {
            const int num_n_splits = params_b.num_splits;
            const int m_block     = linear_block_id % num_mblocks_b;
            const int n_split_idx = (linear_block_id / num_mblocks_b) % num_n_splits;
            const int bidb        = (linear_block_id / num_mblocks_b / num_n_splits) % params_b.b;
            const int bidh        = (linear_block_id / num_mblocks_b / num_n_splits / params_b.b) % params_b.h;

            FLASH_NAMESPACE::compute_attn_1rowblock_splitkv<Ktraits_b, Is_causal_b, Is_local_b,
                Has_alibi, Is_even_MN_b, Is_even_K_b, Is_softcap, IsSplit_b, Append_KV_b>
                (params_b, bidb, bidh, m_block, n_split_idx, num_n_splits, tidx, smem_map);
        } else {
            const int m_block = linear_block_id % num_mblocks_b;
            const int bidb    = (linear_block_id / num_mblocks_b) % params_b.b;
            const int bidh    = linear_block_id / num_mblocks_b / params_b.b;

            FLASH_NAMESPACE::compute_attn_1rowblock<Ktraits_b, Is_dropout, Is_causal_b,
                Is_local_b, Has_alibi, Is_even_MN_b, Is_even_K_b, Is_softcap, Return_softmax>
                (params_b, bidb, bidh, m_block, tidx, smem_map);
        }
    }
}

} // namespace epd
