/******************************************************************************
 * EPD (Encode-Prefill-Decode) fused attention API — incremental build.
 *
 * Piece 1: Single-phase wrapper around mha_fwd_kvcache.
 * Takes one set of q/kcache/vcache and delegates to the existing FA kernel.
 * No fusion, no second phase — just verifying the interface works.
 ******************************************************************************/

#include <torch/nn/functional.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include "src/namespace_config.h"

namespace FLASH_NAMESPACE {

// Extern: the real mha_fwd_kvcache from flash_api.cpp
extern std::vector<at::Tensor>
mha_fwd_kvcache(at::Tensor &q,
                const at::Tensor &kcache,
                const at::Tensor &vcache,
                std::optional<const at::Tensor> &k_,
                std::optional<const at::Tensor> &v_,
                std::optional<const at::Tensor> &seqlens_k_,
                std::optional<const at::Tensor> &rotary_cos_,
                std::optional<const at::Tensor> &rotary_sin_,
                std::optional<const at::Tensor> &cache_batch_idx_,
                std::optional<const at::Tensor> &leftpad_k_,
                std::optional<at::Tensor> &block_table_,
                std::optional<at::Tensor> &alibi_slopes_,
                std::optional<at::Tensor> &out_,
                const float softmax_scale,
                bool is_causal,
                int window_size_left,
                int window_size_right,
                const float softcap,
                bool is_rotary_interleaved,
                int num_splits);

// ---------------------------------------------------------------------------
// epd_fwd_kvcache: single-phase passthrough (piece 1)
//
// Identical signature to mha_fwd_kvcache. Just forwards the call.
// Later pieces will add the second phase and the fused kernel.
// ---------------------------------------------------------------------------

std::vector<at::Tensor>
epd_fwd_kvcache(at::Tensor &q,
                const at::Tensor &kcache,
                const at::Tensor &vcache,
                std::optional<const at::Tensor> &seqlens_k_,
                std::optional<at::Tensor> &block_table_,
                std::optional<at::Tensor> &out_,
                const float softmax_scale,
                bool is_causal,
                int window_size_left,
                int window_size_right,
                int num_splits)
{
    // Unused features — pass nullopt
    std::optional<const at::Tensor> k_new = std::nullopt;
    std::optional<const at::Tensor> v_new = std::nullopt;
    std::optional<const at::Tensor> rotary_cos = std::nullopt;
    std::optional<const at::Tensor> rotary_sin = std::nullopt;
    std::optional<const at::Tensor> cache_batch_idx = std::nullopt;
    std::optional<const at::Tensor> leftpad_k = std::nullopt;
    std::optional<at::Tensor> alibi_slopes = std::nullopt;

    return mha_fwd_kvcache(
        q, kcache, vcache,
        k_new, v_new,
        seqlens_k_,
        rotary_cos, rotary_sin,
        cache_batch_idx, leftpad_k,
        block_table_, alibi_slopes, out_,
        softmax_scale, is_causal,
        window_size_left, window_size_right,
        /*softcap=*/0.f,
        /*is_rotary_interleaved=*/false,
        num_splits);
}

} // namespace FLASH_NAMESPACE
