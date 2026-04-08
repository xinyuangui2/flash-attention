/******************************************************************************
 * EPD (Eager Paged Dual-phase) Attention API for vLLM's FlashAttention fork.
 *
 * Approach: instead of a custom setup_phase_params helper (which diverged from
 * upstream and had bugs around GQA strides, seqlenq_ngroups_swapped, etc.),
 * we clone the param-setup logic from mha_fwd_kvcache in flash_api.cpp
 * VERBATIM for each phase via setup_one_phase.  The only simplifications are:
 *   - No k_new / v_new appending
 *   - No rotary embedding
 *   - No leftpad_k
 *   - No alibi slopes
 *   - No softcap (hardcoded to 0)
 *
 * The CUDA kernel dispatcher (run_epd_fused_mha_fwd) lives in
 * epd_flash_api.cu and is compiled by nvcc.
 ******************************************************************************/

#include <torch/nn/functional.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include "src/namespace_config.h"
#include "src/hardware_info.h"
#include "src/flash.h"
#include "src/static_switch.h"

#define CHECK_DEVICE(x) TORCH_CHECK(x.is_cuda(), #x " must be on CUDA")
#define CHECK_SHAPE(x, ...) TORCH_CHECK(x.sizes() == torch::IntArrayRef({__VA_ARGS__}), #x " must have shape (" #__VA_ARGS__ ")")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")

namespace FLASH_NAMESPACE {

// ---------------------------------------------------------------------------
// Extern declarations: functions defined in flash_api.cpp
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// Extern declaration: CUDA kernel dispatcher from epd_flash_api.cu
// ---------------------------------------------------------------------------

extern void run_epd_fused_mha_fwd(Flash_fwd_params &params_a,
                                  Flash_fwd_params &params_b,
                                  cudaStream_t stream);

// ---------------------------------------------------------------------------
// setup_one_phase: line-by-line clone of the param setup from mha_fwd_kvcache
// (flash_api.cpp lines ~1258-1496), stripped of rotary / alibi / leftpad /
// k_new / v_new.  Returns everything needed to run the kernel and to un-swap
// the GQA output afterwards.
// ---------------------------------------------------------------------------

struct PhaseResult {
    Flash_fwd_params params;
    at::Tensor out;
    at::Tensor softmax_lse;
    at::Tensor softmax_lse_accum;
    at::Tensor out_accum;
    bool seqlenq_ngroups_swapped;
    int batch_size;
    int seqlen_q_og;
    int num_heads_og;
    int head_size_og;
    int num_heads_k;
};

static PhaseResult setup_one_phase(
    at::Tensor &q,
    const at::Tensor &kcache,
    const at::Tensor &vcache,
    std::optional<const at::Tensor> &seqlens_k_,
    std::optional<at::Tensor> &block_table_,
    std::optional<at::Tensor> &out_,
    const float softmax_scale,
    bool is_causal,
    int window_size_left,
    int window_size_right,
    const float softcap,
    int num_splits)
{
    PhaseResult result = {};

    auto q_dtype = q.dtype();
    TORCH_CHECK(q_dtype == torch::kFloat16 || q_dtype == torch::kBFloat16,
                "FlashAttention only supports fp16 and bf16 data type");
    TORCH_CHECK(kcache.dtype() == q_dtype, "query and key must have the same dtype");
    TORCH_CHECK(vcache.dtype() == q_dtype, "query and value must have the same dtype");

    CHECK_DEVICE(q); CHECK_DEVICE(kcache); CHECK_DEVICE(vcache);

    TORCH_CHECK(q.stride(-1) == 1, "Input tensor must have contiguous last dimension");
    TORCH_CHECK(kcache.stride(-1) == 1, "Input tensor must have contiguous last dimension");
    TORCH_CHECK(vcache.stride(-1) == 1, "Input tensor must have contiguous last dimension");

    at::Tensor block_table;
    const bool paged_KV = block_table_.has_value();
    if (paged_KV) {
        block_table = block_table_.value();
        CHECK_DEVICE(block_table);
        TORCH_CHECK(block_table.dtype() == torch::kInt32, "block_table must have dtype torch.int32");
        TORCH_CHECK(block_table.stride(-1) == 1, "block_table must have contiguous last dimension");
    }

    const auto sizes = q.sizes();

    const int batch_size = sizes[0];
    int seqlen_q = sizes[1];
    int num_heads = sizes[2];
    const int head_size_og = sizes[3];
    const int seqlen_q_og = seqlen_q;
    const int num_heads_og = num_heads;

    const int max_num_blocks_per_seq = !paged_KV ? 0 : block_table.size(1);
    const int num_blocks = !paged_KV ? 0 : kcache.size(0);
    const int page_block_size = !paged_KV ? 1 : kcache.size(1);
    TORCH_CHECK(!paged_KV || page_block_size % 16 == 0, "Paged KV cache block size must be divisible by 16");
    const int seqlen_k = !paged_KV ? kcache.size(1) : max_num_blocks_per_seq * page_block_size;
    const int num_heads_k = kcache.size(2);
    const int batch_size_c = !paged_KV ? kcache.size(0) : batch_size;
    TORCH_CHECK(batch_size > 0, "batch size must be positive");
    TORCH_CHECK(head_size_og <= 256, "FlashAttention forward only supports head dimension at most 256");
    TORCH_CHECK(num_heads % num_heads_k == 0, "Number of heads in key/value must divide number of heads in query");

    if (seqlen_q == 1) { is_causal = false; }
    if (is_causal) { window_size_right = 0; }

    // GQA optimisation: transpose q from (b, 1, nheads_kv*ngroups, d) to
    // (b, ngroups, nheads_kv, d) so each warp processes one head.
    const int seqlenq_ngroups_swapped =
        seqlen_q == 1 && num_heads > num_heads_k
        && window_size_left < 0 && window_size_right < 0
        && head_size_og % 8 == 0;
    if (seqlenq_ngroups_swapped) {
        const int ngroups = num_heads / num_heads_k;
        q = q.reshape({batch_size, num_heads_k, ngroups, head_size_og}).transpose(1, 2);
        seqlen_q = ngroups;
        num_heads = num_heads_k;
    }

    if (window_size_left >= seqlen_k) { window_size_left = -1; }
    if (window_size_right >= seqlen_k) { window_size_right = -1; }

    CHECK_SHAPE(q, batch_size, seqlen_q, num_heads, head_size_og);
    if (!paged_KV) {
        CHECK_SHAPE(kcache, batch_size_c, seqlen_k, num_heads_k, head_size_og);
        CHECK_SHAPE(vcache, batch_size_c, seqlen_k, num_heads_k, head_size_og);
    } else {
        CHECK_SHAPE(kcache, num_blocks, page_block_size, num_heads_k, head_size_og);
        CHECK_SHAPE(vcache, num_blocks, page_block_size, num_heads_k, head_size_og);
        CHECK_SHAPE(block_table, batch_size, max_num_blocks_per_seq);
    }

    at::Tensor q_padded, kcache_padded, vcache_padded;
    if (head_size_og % 8 != 0) {
        q_padded = torch::nn::functional::pad(q, torch::nn::functional::PadFuncOptions({0, 8 - head_size_og % 8}));
        kcache_padded = torch::nn::functional::pad(kcache, torch::nn::functional::PadFuncOptions({0, 8 - head_size_og % 8}));
        vcache_padded = torch::nn::functional::pad(vcache, torch::nn::functional::PadFuncOptions({0, 8 - head_size_og % 8}));
    } else {
        q_padded = q;
        kcache_padded = kcache;
        vcache_padded = vcache;
    }

    at::Tensor out;
    if (out_.has_value()) {
        out = out_.value();
        TORCH_CHECK(out.dtype() == q_dtype, "Output must have the same dtype as inputs");
        CHECK_DEVICE(out);
        TORCH_CHECK(out.stride(-1) == 1, "Output tensor must have contiguous last dimension");
        CHECK_SHAPE(out, batch_size, seqlen_q_og, num_heads_og, head_size_og);
        if (head_size_og % 8 != 0) {
            out = torch::empty_like(q_padded);
        } else if (seqlenq_ngroups_swapped) {
            out = out.reshape({batch_size, num_heads, seqlen_q, head_size_og}).transpose(1, 2);
        }
    } else {
        out = torch::empty_like(q_padded);
    }

    auto round_multiple = [](int x, int m) { return (x + m - 1) / m * m; };
    const int head_size = round_multiple(head_size_og, 8);
    const int head_size_rounded = round_multiple(head_size, head_size <= 128 ? 32 : 64);
    const int seqlen_q_rounded = round_multiple(seqlen_q, 128);
    const int seqlen_k_rounded = round_multiple(seqlen_k, 128);

    auto opts = q.options();

    auto softmax_lse = torch::empty({batch_size, num_heads, seqlen_q}, opts.dtype(at::kFloat));

    Flash_fwd_params &params = result.params;
    set_params_fprop(params,
                     batch_size,
                     seqlen_q, seqlen_k,
                     seqlen_q_rounded, seqlen_k_rounded,
                     num_heads, num_heads_k,
                     head_size, head_size_rounded,
                     q_padded, kcache_padded, vcache_padded, out,
                     /*cu_seqlens_q_d=*/nullptr,
                     /*cu_seqlens_k_d=*/nullptr,
                     /*seqused_k=*/nullptr,
                     /*p_d=*/nullptr,
                     softmax_lse.data_ptr(),
                     /*p_dropout=*/0.f,
                     softmax_scale,
                     window_size_left,
                     window_size_right,
                     softcap,
                     seqlenq_ngroups_swapped);

    if (seqlens_k_.has_value()) {
        auto seqlens_k = seqlens_k_.value();
        TORCH_CHECK(seqlens_k.dtype() == torch::kInt32, "seqlens_k must have dtype int32");
        CHECK_DEVICE(seqlens_k);
        CHECK_CONTIGUOUS(seqlens_k);
        CHECK_SHAPE(seqlens_k, batch_size);
        params.cu_seqlens_k = static_cast<int *>(seqlens_k.data_ptr());
    }
    params.is_seqlens_k_cumulative = !(seqlens_k_.has_value());

    params.rotary_dim = 0;

    at::Tensor softmax_lse_accum, out_accum;
    std::tie(softmax_lse_accum, out_accum) = set_params_splitkv(
        params, batch_size, num_heads, head_size, seqlen_k, seqlen_q,
        head_size_rounded, /*dropout=*/0.f, num_splits,
        get_num_sm(get_current_device()), opts);

    if (paged_KV) {
        params.block_table = block_table.data_ptr<int>();
        params.block_table_batch_stride = block_table.stride(0);
    }
    params.page_block_size = page_block_size;

    params.alibi_slopes_ptr = nullptr;

    result.out = out;
    result.softmax_lse = softmax_lse;
    result.softmax_lse_accum = softmax_lse_accum;
    result.out_accum = out_accum;
    result.seqlenq_ngroups_swapped = seqlenq_ngroups_swapped;
    result.batch_size = batch_size;
    result.seqlen_q_og = seqlen_q_og;
    result.num_heads_og = num_heads_og;
    result.head_size_og = head_size_og;
    result.num_heads_k = num_heads_k;

    return result;
}

// ---------------------------------------------------------------------------
// epd_fwd_kvcache: fused 2-phase paged attention with KV cache
// ---------------------------------------------------------------------------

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
    std::optional<const at::Tensor> &k_new_,
    std::optional<const at::Tensor> &v_new_,
    std::optional<at::Tensor> &block_table_a_,
    std::optional<at::Tensor> &block_table_b_,
    std::optional<const at::Tensor> &cache_batch_idx_,
    std::optional<at::Tensor> &out_a_,
    std::optional<at::Tensor> &out_b_,
    const float softmax_scale,
    bool is_causal_a,
    bool is_causal_b,
    int window_size_left,
    int window_size_right,
    int num_splits_a,
    int num_splits_b)
{
    at::cuda::CUDAGuard device_guard{q_a.device()};

    auto [cc_major, cc_minor] = get_compute_capability(get_current_device());
    TORCH_CHECK(cc_major >= 8, "FlashAttention only supports Ampere GPUs or newer.");

    TORCH_CHECK(q_a.sizes()[3] == q_b.sizes()[3],
                "Phase A and B must have the same head dimension");

    // --- Phase A setup ---
    PhaseResult ra = setup_one_phase(
        q_a, kcache_a, vcache_a, seqlens_k_a, block_table_a_, out_a_,
        softmax_scale, is_causal_a, window_size_left, window_size_right,
        /*softcap=*/0.f, num_splits_a);

    // --- Phase B setup ---
    PhaseResult rb = setup_one_phase(
        q_b, kcache_b, vcache_b, seqlens_k_b, block_table_b_, out_b_,
        softmax_scale, is_causal_b, window_size_left, window_size_right,
        /*softcap=*/0.f, num_splits_b);

    // --- cache_batch_idx applies to phase B (the decode phase) ---
    if (cache_batch_idx_.has_value()) {
        auto cache_batch_idx = cache_batch_idx_.value();
        CHECK_DEVICE(cache_batch_idx);
        CHECK_CONTIGUOUS(cache_batch_idx);
        TORCH_CHECK(cache_batch_idx.scalar_type() == torch::kInt32,
                     "cache_batch_idx must have dtype int32");
        rb.params.cache_batch_idx = reinterpret_cast<int *>(cache_batch_idx.data_ptr());
    }

    // --- Launch the fused kernel ---
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    run_epd_fused_mha_fwd(ra.params, rb.params, stream);

    // --- Un-swap GQA outputs ---
    at::Tensor out_a = ra.out;
    at::Tensor out_b = rb.out;

    if (ra.seqlenq_ngroups_swapped) {
        int seqlen_q = ra.params.seqlen_q;  // ngroups after swap
        out_a = out_a.transpose(1, 2).reshape(
            {ra.batch_size, 1, ra.num_heads_k * seqlen_q, ra.head_size_og});
    }
    if (rb.seqlenq_ngroups_swapped) {
        int seqlen_q = rb.params.seqlen_q;
        out_b = out_b.transpose(1, 2).reshape(
            {rb.batch_size, 1, rb.num_heads_k * seqlen_q, rb.head_size_og});
    }

    // Handle head_size not divisible by 8 (rare but correct)
    if (ra.head_size_og % 8 != 0) {
        out_a = out_a.index({"...", torch::indexing::Slice(torch::indexing::None, ra.head_size_og)});
        if (out_a_.has_value()) { out_a_.value().copy_(out_a); }
    }
    if (rb.head_size_og % 8 != 0) {
        out_b = out_b.index({"...", torch::indexing::Slice(torch::indexing::None, rb.head_size_og)});
        if (out_b_.has_value()) { out_b_.value().copy_(out_b); }
    }

    return {out_a, out_b};
}

} // namespace FLASH_NAMESPACE
