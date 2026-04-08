/******************************************************************************
 * EPD-Attention API for vLLM's FlashAttention fork.
 *
 * Python-facing entry point. The CUDA dispatcher (run_epd_fused_mha_fwd)
 * lives in epd_flash_api.cu to be compiled by nvcc.
 ******************************************************************************/

#include <torch/nn/functional.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <ATen/cuda/CUDAContext.h>

#include "src/namespace_config.h"
#include "src/flash.h"
#include "src/static_switch.h"

namespace FLASH_NAMESPACE {

// Forward-declare from flash_api.cpp
extern void set_params_fprop(Flash_fwd_params &params,
    const size_t b, const size_t seqlen_q, const size_t seqlen_k,
    const size_t seqlen_q_rounded, const size_t seqlen_k_rounded,
    const size_t h, const size_t h_k, const size_t d, const size_t d_rounded,
    const at::Tensor q, const at::Tensor k, const at::Tensor v, at::Tensor out,
    void *cu_seqlens_q_d, void *cu_seqlens_k_d, void *seqused_k,
    void *p_d, void *softmax_lse_d, float p_dropout, float softmax_scale,
    int window_size_left, int window_size_right, const float softcap,
    bool seqlenq_ngroups_swapped, const bool unpadded_lse);

extern std::tuple<at::Tensor, at::Tensor> set_params_splitkv(
    Flash_fwd_params &params, const int batch_size,
    const int num_heads, const int head_size, const int max_seqlen_k, const int max_seqlen_q,
    const int head_size_rounded, const float p_dropout,
    const int num_splits, const int num_sm, struct c10::TensorOptions opts);

// Forward-declare from epd_flash_api.cu
extern void run_epd_fused_mha_fwd(Flash_fwd_params &params_a, Flash_fwd_params &params_b, cudaStream_t stream);

// Helper: setup one phase's params (mirrors the setup logic from mha_fwd_kvcache)
static void setup_phase_params(
    Flash_fwd_params &params,
    at::Tensor &q,
    const at::Tensor &kcache,
    const at::Tensor &vcache,
    std::optional<const at::Tensor> &seqlens_k_,
    std::optional<at::Tensor> &block_table_,
    std::optional<at::Tensor> &out_,
    at::Tensor &out,
    at::Tensor &softmax_lse,
    at::Tensor &softmax_lse_accum,
    at::Tensor &out_accum,
    float softmax_scale,
    bool is_causal,
    int window_size_left,
    int window_size_right,
    int num_splits,
    bool &was_swapped,
    int &batch_size_orig,
    int &seqlen_q_orig,
    int &num_heads_orig
) {
    auto dprops = at::cuda::getCurrentDeviceProperties();

    const auto sizes = q.sizes();
    const int batch_size = sizes[0];
    int seqlen_q = sizes[1];
    int num_heads = sizes[2];
    const int head_size_og = sizes[3];

    at::Tensor block_table;
    const bool paged_KV = block_table_.has_value();
    if (paged_KV) {
        block_table = block_table_.value();
    }

    const int max_num_blocks_per_seq = !paged_KV ? 0 : block_table.size(1);
    const int num_blocks = !paged_KV ? 0 : kcache.size(0);
    const int page_block_size = !paged_KV ? 1 : kcache.size(1);
    const int seqlen_k = !paged_KV ? kcache.size(1) : max_num_blocks_per_seq * page_block_size;
    const int num_heads_k = kcache.size(2);
    const int batch_size_c = !paged_KV ? kcache.size(0) : batch_size;

    batch_size_orig = batch_size;
    seqlen_q_orig = seqlen_q;
    num_heads_orig = num_heads;

    if (seqlen_q == 1) { is_causal = false; }
    if (is_causal) { window_size_right = 0; }

    // Skip GQA head swapping — let the kernel handle GQA natively via h_h_k_ratio.
    // The swap optimization requires stride adjustments that conflict with the EPD
    // scheduler's block indexing. Can be revisited once the kernel is verified correct.
    was_swapped = false;

    if (window_size_left >= seqlen_k) { window_size_left = -1; }
    if (window_size_right >= seqlen_k) { window_size_right = -1; }

    auto round_multiple = [](int x, int m) { return (x + m - 1) / m * m; };
    const int head_size = round_multiple(head_size_og, 8);
    const int head_size_rounded = round_multiple(head_size, 32);
    const int seqlen_q_rounded = round_multiple(seqlen_q, 128);
    const int seqlen_k_rounded = round_multiple(seqlen_k, 128);

    auto opts = q.options();
    if (out_.has_value()) {
        out = out_.value();
    } else {
        out = torch::empty_like(q);
    }
    softmax_lse = torch::empty({batch_size, num_heads, seqlen_q}, opts.dtype(at::kFloat));

    set_params_fprop(params,
        batch_size, seqlen_q, seqlen_k,
        seqlen_q_rounded, seqlen_k_rounded,
        num_heads, num_heads_k,
        head_size, head_size_rounded,
        q, kcache, vcache, out,
        nullptr, nullptr, nullptr, nullptr,
        softmax_lse.data_ptr(),
        0.f, softmax_scale,
        window_size_left, window_size_right, 0.0,
        false /*seqlenq_ngroups_swapped*/, false);

    params.is_seqlens_k_cumulative = true;
    params.rotary_dim = 0;

    auto num_sm = dprops->multiProcessorCount;
    std::tie(softmax_lse_accum, out_accum) = set_params_splitkv(
        params, batch_size, num_heads, head_size, seqlen_k, seqlen_q,
        head_size_rounded, 0.f, num_splits, num_sm, opts);

    if (paged_KV) {
        params.block_table = block_table.data_ptr<int>();
        params.block_table_batch_stride = block_table.stride(0);
    } else {
        params.block_table = nullptr;
    }
    params.page_block_size = page_block_size;
    params.alibi_slopes_ptr = nullptr;

    if (seqlens_k_.has_value()) {
        auto seqlens_k = seqlens_k_.value();
        params.cu_seqlens_k = static_cast<int *>(seqlens_k.data_ptr());
        params.is_seqlens_k_cumulative = false;
    }
}

// Main entry point: fused 2-phase attention with KV cache
std::vector<at::Tensor>
epd_fwd_kvcache(
    at::Tensor &q_a,
    const at::Tensor &kcache_a,
    const at::Tensor &vcache_a,
    std::optional<const at::Tensor> &seqlens_k_a,
    at::Tensor &q_b,
    const at::Tensor &kcache_b,
    const at::Tensor &vcache_b,
    std::optional<const at::Tensor> &seqlens_k_b,
    std::optional<const at::Tensor> &k_new_,    // new K for phase_b (decode append)
    std::optional<const at::Tensor> &v_new_,    // new V for phase_b (decode append)
    std::optional<at::Tensor> &block_table_a_,
    std::optional<at::Tensor> &block_table_b_,
    std::optional<const at::Tensor> &cache_batch_idx_,
    std::optional<at::Tensor> &out_a_,          // pre-allocated output for phase_a
    std::optional<at::Tensor> &out_b_,          // pre-allocated output for phase_b
    const float softmax_scale,
    bool is_causal_a,
    bool is_causal_b,
    int window_size_left,
    int window_size_right,
    int num_splits_a,
    int num_splits_b
) {
    at::cuda::CUDAGuard device_guard{q_a.device()};

    TORCH_CHECK(q_a.dtype() == torch::kFloat16, "EPD-Attention currently supports fp16 only");
    TORCH_CHECK(q_a.sizes()[3] == q_b.sizes()[3], "Phase A and B must have same head_size");

    Flash_fwd_params params_a, params_b;
    at::Tensor out_a, out_b;
    at::Tensor softmax_lse_a, softmax_lse_accum_a, out_accum_a;
    at::Tensor softmax_lse_b, softmax_lse_accum_b, out_accum_b;
    bool swapped_a = false, swapped_b = false;
    int bs_a_orig, sq_a_orig, h_a_orig;
    int bs_b_orig, sq_b_orig, h_b_orig;

    setup_phase_params(params_a, q_a, kcache_a, vcache_a, seqlens_k_a, block_table_a_,
        out_a_, out_a, softmax_lse_a, softmax_lse_accum_a, out_accum_a,
        softmax_scale, is_causal_a, window_size_left, window_size_right, num_splits_a,
        swapped_a, bs_a_orig, sq_a_orig, h_a_orig);

    setup_phase_params(params_b, q_b, kcache_b, vcache_b, seqlens_k_b, block_table_b_,
        out_b_, out_b, softmax_lse_b, softmax_lse_accum_b, out_accum_b,
        softmax_scale, is_causal_b, window_size_left, window_size_right, num_splits_b,
        swapped_b, bs_b_orig, sq_b_orig, h_b_orig);

    // Handle new K/V for phase_b (decode append)
    at::Tensor k_new, v_new;
    if (k_new_.has_value()) {
        TORCH_CHECK(v_new_.has_value());
        k_new = k_new_.value();
        v_new = v_new_.value();
        params_b.seqlen_knew = k_new.size(1);
        params_b.knew_ptr = k_new.data_ptr();
        params_b.vnew_ptr = v_new.data_ptr();
        params_b.knew_batch_stride = k_new.stride(0);
        params_b.vnew_batch_stride = v_new.stride(0);
        params_b.knew_row_stride = k_new.stride(-3);
        params_b.vnew_row_stride = v_new.stride(-3);
        params_b.knew_head_stride = k_new.stride(-2);
        params_b.vnew_head_stride = v_new.stride(-2);
    }

    if (cache_batch_idx_.has_value()) {
        auto cache_batch_idx = cache_batch_idx_.value();
        params_b.cache_batch_idx = reinterpret_cast<int *>(cache_batch_idx.data_ptr());
    }

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    run_epd_fused_mha_fwd(params_a, params_b, stream);
    cudaDeviceSynchronize();  // DEBUG: force sync to rule out async issues

    // Un-swap GQA output: [bs, ngroups, hk, dim] -> [bs, 1, H, dim]
    if (swapped_a) {
        out_a = out_a.transpose(1, 2).reshape({bs_a_orig, 1, h_a_orig, params_a.d});
    }
    if (swapped_b) {
        out_b = out_b.transpose(1, 2).reshape({bs_b_orig, 1, h_b_orig, params_b.d});
    }

    return {out_a, out_b};
}

} // namespace FLASH_NAMESPACE
