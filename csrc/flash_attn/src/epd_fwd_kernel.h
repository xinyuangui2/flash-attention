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
 * Phase B supports blk_factor > 1: when Ktraits_b has fewer threads than
 * Ktraits_a, multiple "virtual CTAs" are packed per physical CTA. Each
 * virtual CTA gets its own tidx and smem region.
 *
 * Based on POD-Attention (Tri Dao, Microsoft) and the deprecated EPD kernel
 * in epd_attn/deprecated/.
 ******************************************************************************/

#pragma once

#include "flash_fwd_kernel.h"

namespace epd {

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

    // Phase A determines the physical CTA thread count.
    // Phase B may use fewer threads → blk_factor packs multiple virtual CTAs.
    static_assert(Ktraits_a::kNThreads >= Ktraits_b::kNThreads,
        "Phase A must have >= threads than phase B");
    static_assert(Ktraits_a::kNThreads % Ktraits_b::kNThreads == 0,
        "Phase A threads must be a multiple of phase B threads");

    static constexpr int blk_factor_b = Ktraits_a::kNThreads / Ktraits_b::kNThreads;

    const int blocks_a = UseSplit_a
        ? num_mblocks_a * params_a.num_splits * params_a.b * params_a.h
        : num_mblocks_a * params_a.b * params_a.h;
    const int blocks_b = UseSplit_b
        ? num_mblocks_b * params_b.num_splits * params_b.b * params_b.h
        : num_mblocks_b * params_b.b * params_b.h;

    // With blk_factor, each physical CTA handles blk_factor_b decode blocks.
    // The scheduler works in "slots" (physical CTA count).
    const int slots_b = (blocks_b + blk_factor_b - 1) / blk_factor_b;

    // --- Step 2: Thread 0 runs the SM-aware scheduler ---

    int op = 0;
    int linear_block_id = 0;

    if (threadIdx.x == 0) {
        int num_SMs;
        int smid;
        asm volatile("mov.u32 %0, %nsmid;" : "=r"(num_SMs));
        asm volatile("mov.u32 %0, %smid;"  : "=r"(smid));

        const int slots_a = blocks_a;  // blk_factor_a is always 1

        // Proportional scheduling: interleave a/b in proportion to workload
        if (slots_a > 0 && slots_b > 0) {
            if (slots_a <= slots_b) {
                const int total_tags = slots_b / slots_a + 1;
                op = (atomicAdd(&tbAssign[smid], 1) % total_tags);
                op = (op > 0) ? 1 : 0;
            } else {
                const int a_tags = slots_a / slots_b;
                op = (atomicAdd(&tbAssign[smid], 1) % (a_tags + 1));
                op = (op < a_tags) ? 0 : 1;
            }
        } else {
            op = (slots_a > 0) ? 0 : 1;
        }

        // Grab the next slot for the chosen phase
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
        // Phase A — all threads participate (blk_factor_a = 1)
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
        // Phase B — with blk_factor: each warp is a virtual CTA
        // linear_block_id is a "slot" index; expand to per-virtual-CTA block IDs.
        const int virt_id = threadIdx.x / Ktraits_b::kNThreads;  // which virtual CTA (0..blk_factor-1)
        const int tidx = threadIdx.x % Ktraits_b::kNThreads;     // remapped thread index
        char *smem_b = smem_ + virt_id * Ktraits_b::kSmemSize;   // per-virtual-CTA smem region
        const int virt_block_id = linear_block_id * blk_factor_b + virt_id;

        if (virt_block_id >= blocks_b) return;

        if constexpr (UseSplit_b) {
            const int num_n_splits = params_b.num_splits;
            const int m_block     = virt_block_id % num_mblocks_b;
            const int n_split_idx = (virt_block_id / num_mblocks_b) % num_n_splits;
            const int bidb        = (virt_block_id / num_mblocks_b / num_n_splits) % params_b.b;
            const int bidh        = (virt_block_id / num_mblocks_b / num_n_splits / params_b.b);

            FLASH_NAMESPACE::compute_attn_1rowblock_splitkv<Ktraits_b,
                Is_causal_b, /*Is_local=*/false, /*Has_alibi=*/false,
                Is_even_MN_b, /*Is_even_K=*/true, /*Is_softcap=*/false,
                /*Split=*/true, /*Append_KV=*/false>
                (params_b, bidb, bidh, m_block, n_split_idx, num_n_splits, tidx, smem_b);
        } else {
            const int m_block = virt_block_id % num_mblocks_b;
            const int bidb    = (virt_block_id / num_mblocks_b) % params_b.b;
            const int bidh    = (virt_block_id / num_mblocks_b / params_b.b);

            FLASH_NAMESPACE::compute_attn_1rowblock<Ktraits_b,
                /*Is_dropout=*/false, Is_causal_b, /*Is_local=*/false,
                /*Has_alibi=*/false, Is_even_MN_b, /*Is_even_K=*/true,
                /*Is_softcap=*/false, /*Return_softmax=*/false>
                (params_b, bidb, bidh, m_block, tidx, smem_b);
        }
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

} // namespace epd
