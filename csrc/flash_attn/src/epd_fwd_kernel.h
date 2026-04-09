/******************************************************************************
 * EPD-Attention: SM-aware 2-phase fused attention kernel.
 *
 * Extends POD-Attention's prefill+decode fusion to any pair of phases:
 *   E+D (encode + decode), P+D (prefill + decode), E+P (encode + prefill)
 *
 * The two phases are named "phase_a" and "phase_b". Each threadblock is
 * assigned to exactly one phase by a proportional SM-aware scheduler with
 * work stealing.
 *
 * Based on POD-Attention (Tri Dao, Microsoft) and the deprecated EPD kernel
 * in epd_attn/deprecated/.
 ******************************************************************************/

#pragma once

#include "flash_fwd_kernel.h"

namespace epd {

////////////////////////////////////////////////////////////////////////////////////////////////////
// EPD 2-phase fused TB scheduler + dispatch
//
// Template parameters:
//   Ktraits_a / Ktraits_b   — kernel traits for each phase (tile sizes, warps)
//   Is_causal_a / _b        — causal masking per phase
//   Is_even_MN_a / _b       — whether seq lengths are multiples of tile sizes
//   UseSplit_a / _b          — whether to use split-KV path (paged KV, long context)
//
// Simplifications vs old kernel:
//   - No blk_factor (both phases use 128 threads)
//   - No dropout, alibi, softcap, rotary
//   - Is_even_K always true (hdim=128)
//   - No Append_KV
////////////////////////////////////////////////////////////////////////////////////////////////////

template<typename Ktraits_a, typename Ktraits_b,
    bool Is_causal_a, bool Is_causal_b,
    bool Is_even_MN_a, bool Is_even_MN_b,
    bool UseSplit_a, bool UseSplit_b,
    typename Params>
inline __device__ void compute_epd_fused_attn(
    const Params &params_a, const Params &params_b, int *tbAssign)
{
    // Shared memory
    extern __shared__ char smem_[];

    // --- Step 1: Count work for each phase ---

    const int num_mblocks_a = (params_a.seqlen_q + Ktraits_a::kBlockM - 1) / Ktraits_a::kBlockM;
    const int num_mblocks_b = (params_b.seqlen_q + Ktraits_b::kBlockM - 1) / Ktraits_b::kBlockM;

    // Both phases use the same thread count (no blk_factor needed)
    static_assert(Ktraits_a::kNThreads == Ktraits_b::kNThreads,
        "EPD fused kernel requires both phases to have the same thread count");

    const int blocks_a = UseSplit_a
        ? num_mblocks_a * params_a.num_splits * params_a.b * params_a.h
        : num_mblocks_a * params_a.b * params_a.h;
    const int blocks_b = UseSplit_b
        ? num_mblocks_b * params_b.num_splits * params_b.b * params_b.h
        : num_mblocks_b * params_b.b * params_b.h;

    // --- Step 2: Thread 0 runs the SM-aware scheduler ---

    int op = 0;
    int linear_block_id = 0;

    if (threadIdx.x == 0) {
        int num_SMs;
        int smid;
        asm volatile("mov.u32 %0, %nsmid;" : "=r"(num_SMs));
        asm volatile("mov.u32 %0, %smid;"  : "=r"(smid));

        const int slots_a = blocks_a;
        const int slots_b = blocks_b;

        // Proportional scheduling: interleave a/b in proportion to workload
        if (slots_a > 0 && slots_b > 0) {
            if (slots_a <= slots_b) {
                // More b work: assign 1 a-op per (slots_b/slots_a) b-ops
                const int total_tags = slots_b / slots_a + 1;
                op = (atomicAdd(&tbAssign[smid], 1) % total_tags);
                op = (op > 0) ? 1 : 0;
            } else {
                // More a work: assign (slots_a/slots_b) a-ops per 1 b-op
                const int a_tags = slots_a / slots_b;
                op = (atomicAdd(&tbAssign[smid], 1) % (a_tags + 1));
                op = (op < a_tags) ? 0 : 1;
            }
        } else {
            // Only one phase has work
            op = (slots_a > 0) ? 0 : 1;
        }

        // Grab the next block ID for the chosen phase
        linear_block_id = atomicAdd(&tbAssign[num_SMs + op], 1);

        // Work stealing: if chosen phase is exhausted, switch to the other
        if (op == 0 && linear_block_id >= slots_a) {
            linear_block_id = atomicAdd(&tbAssign[num_SMs + 1], 1);
            op = 1;
        } else if (op == 1 && linear_block_id >= slots_b) {
            linear_block_id = atomicAdd(&tbAssign[num_SMs + 0], 1);
            op = 0;
        }

        // Broadcast to all threads via shared memory
        ((int*)smem_)[0] = linear_block_id;
        ((int*)smem_)[1] = op;
    }

    __syncthreads();
    linear_block_id = ((int*)smem_)[0];
    op = ((int*)smem_)[1];
    __syncthreads();

    // --- Step 3: Dispatch to the assigned phase ---

    if (op == 0) {
        // Phase A
        if (linear_block_id >= blocks_a) return;

        if constexpr (UseSplit_a) {
            const int num_n_splits = params_a.num_splits;
            const int m_block     = linear_block_id % num_mblocks_a;
            const int n_split_idx = (linear_block_id / num_mblocks_a) % num_n_splits;
            const int bidb        = (linear_block_id / num_mblocks_a / num_n_splits) % params_a.b;
            const int bidh        = (linear_block_id / num_mblocks_a / num_n_splits / params_a.b);

            FLASH_NAMESPACE::compute_attn_1rowblock_splitkv<Ktraits_a,
                Is_causal_a, /*Is_local=*/false, /*Has_alibi=*/false,
                Is_even_MN_a, /*Is_even_K=*/true, /*Is_softcap=*/false,
                /*Split=*/true, /*Append_KV=*/false>
                (params_a, bidb, bidh, m_block, n_split_idx, num_n_splits);
        } else {
            const int m_block = linear_block_id % num_mblocks_a;
            const int bidb    = (linear_block_id / num_mblocks_a) % params_a.b;
            const int bidh    = (linear_block_id / num_mblocks_a / params_a.b);

            FLASH_NAMESPACE::compute_attn_1rowblock<Ktraits_a,
                /*Is_dropout=*/false, Is_causal_a, /*Is_local=*/false,
                /*Has_alibi=*/false, Is_even_MN_a, /*Is_even_K=*/true,
                /*Is_softcap=*/false, /*Return_softmax=*/false>
                (params_a, bidb, bidh, m_block);
        }
    } else {
        // Phase B
        if (linear_block_id >= blocks_b) return;

        // When phase B uses fewer threads than phase A (e.g., 1-warp decode
        // in a 4-warp CTA), excess threads exit here.  bar.sync in the
        // compute function will only wait for non-exited threads.
        if constexpr (Ktraits_b::kNThreads < Ktraits_a::kNThreads) {
            if (threadIdx.x >= Ktraits_b::kNThreads) return;
        }

        if constexpr (UseSplit_b) {
            const int num_n_splits = params_b.num_splits;
            const int m_block     = linear_block_id % num_mblocks_b;
            const int n_split_idx = (linear_block_id / num_mblocks_b) % num_n_splits;
            const int bidb        = (linear_block_id / num_mblocks_b / num_n_splits) % params_b.b;
            const int bidh        = (linear_block_id / num_mblocks_b / num_n_splits / params_b.b);

            FLASH_NAMESPACE::compute_attn_1rowblock_splitkv<Ktraits_b,
                Is_causal_b, /*Is_local=*/false, /*Has_alibi=*/false,
                Is_even_MN_b, /*Is_even_K=*/true, /*Is_softcap=*/false,
                /*Split=*/true, /*Append_KV=*/false>
                (params_b, bidb, bidh, m_block, n_split_idx, num_n_splits);
        } else {
            const int m_block = linear_block_id % num_mblocks_b;
            const int bidb    = (linear_block_id / num_mblocks_b) % params_b.b;
            const int bidh    = (linear_block_id / num_mblocks_b / params_b.b);

            FLASH_NAMESPACE::compute_attn_1rowblock<Ktraits_b,
                /*Is_dropout=*/false, Is_causal_b, /*Is_local=*/false,
                /*Has_alibi=*/false, Is_even_MN_b, /*Is_even_K=*/true,
                /*Is_softcap=*/false, /*Return_softmax=*/false>
                (params_b, bidb, bidh, m_block);
        }
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

} // namespace epd
