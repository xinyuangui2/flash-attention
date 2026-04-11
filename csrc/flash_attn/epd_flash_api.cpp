/******************************************************************************
 * EPD (Encode-Prefill-Decode) fused attention API — incremental build.
 *
 * Piece 3: Two-phase with custom param setup (setup_one_phase) that clones
 * mha_fwd_kvcache's logic verbatim, then calls run_mha_fwd directly.
 * Still serial — no fusion kernel yet.
 *
 * Simplifications vs mha_fwd_kvcache:
 *   - No k_new / v_new appending
 *   - No rotary embedding
 *   - No leftpad_k
 *   - No alibi slopes
 *   - No softcap (hardcoded to 0)
 *   - No cache_batch_idx
 ******************************************************************************/

#include <torch/nn/functional.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include "src/namespace_config.h"
#include "src/hardware_info.h"
#include "src/flash.h"

#define CHECK_DEVICE(x) TORCH_CHECK(x.is_cuda(), #x " must be on CUDA")
#define CHECK_SHAPE(x, ...) TORCH_CHECK(x.sizes() == torch::IntArrayRef({__VA_ARGS__}), #x " must have shape (" #__VA_ARGS__ ")")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")

namespace FLASH_NAMESPACE {

// ---------------------------------------------------------------------------
// Externs from flash_api.cpp
// ---------------------------------------------------------------------------

extern void set_params_fprop(Flash_fwd_params &params,
    const size_t b, const size_t seqlen_q, const size_t seqlen_k,
    const size_t seqlen_q_rounded, const size_t seqlen_k_rounded,
    const size_t h, const size_t h_k, const size_t d, const size_t d_rounded,
    const at::Tensor q, const at::Tensor k, const at::Tensor v, at::Tensor out,
    void *cu_seqlens_q_d, void *cu_seqlens_k_d, void *seqused_k,
    void *p_d, void *softmax_lse_d, float p_dropout, float softmax_scale,
    int window_size_left, int window_size_right, const float softcap,
    bool seqlenq_ngroups_swapped=false, const bool unpadded_lse=false);

extern std::tuple<at::Tensor, at::Tensor> set_params_splitkv(
    Flash_fwd_params &params, const int batch_size,
    const int num_heads, const int head_size, const int max_seqlen_k, const int max_seqlen_q,
    const int head_size_rounded, const float p_dropout,
    const int num_splits, const int num_sm, struct c10::TensorOptions opts);

extern void run_mha_fwd(Flash_fwd_params &params, cudaStream_t stream, bool force_split_kernel);
extern void run_epd_fused_mha_fwd(Flash_fwd_params &params_a, Flash_fwd_params &params_b, cudaStream_t stream, int *tbAssign, int numSMs);

// ---------------------------------------------------------------------------
// PhaseResult: holds everything needed to launch kernel + un-swap output
// ---------------------------------------------------------------------------

struct PhaseResult {
    Flash_fwd_params params;
    at::Tensor out;
    at::Tensor softmax_lse;
    at::Tensor softmax_lse_accum;  // keeps tensor alive for split-KV
    at::Tensor out_accum;          // keeps tensor alive for split-KV
    bool seqlenq_ngroups_swapped;
    bool paged_KV;
    int batch_size;
    int seqlen_q;       // after GQA swap (= ngroups)
    int seqlen_q_og;
    int num_heads_og;
    int num_heads_k;
    int head_size_og;
};

// ---------------------------------------------------------------------------
// setup_one_phase: verbatim clone of mha_fwd_kvcache param setup
// (flash_api.cpp lines ~1258-1496), stripped of rotary / alibi / leftpad /
// k_new / v_new / cache_batch_idx / softcap.
// ---------------------------------------------------------------------------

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
    TORCH_CHECK(!paged_KV || page_block_size % 16 == 0,
                "Paged KV cache block size must be divisible by 16");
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
                     /*softcap=*/0.f);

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
    result.paged_KV = paged_KV;
    result.batch_size = batch_size;
    result.seqlen_q = seqlen_q;
    result.seqlen_q_og = seqlen_q_og;
    result.num_heads_og = num_heads_og;
    result.num_heads_k = num_heads_k;
    result.head_size_og = head_size_og;

    return result;
}

// ---------------------------------------------------------------------------
// finalize_output: GQA un-swap + head_size padding trim
// ---------------------------------------------------------------------------

static at::Tensor finalize_output(PhaseResult &r, std::optional<at::Tensor> &out_) {
    at::Tensor out = r.out;

    if (r.head_size_og % 8 != 0) {
        out = out.index({"...", torch::indexing::Slice(torch::indexing::None, r.head_size_og)});
        if (out_.has_value()) { out_.value().copy_(out); }
    }

    if (r.seqlenq_ngroups_swapped) {
        out = out.transpose(1, 2).reshape(
            {r.batch_size, 1, r.num_heads_k * r.seqlen_q, r.head_size_og});
    }

    return out;
}

// ---------------------------------------------------------------------------
// epd_fwd_kvcache: two-phase, each with own param setup + run_mha_fwd
// ---------------------------------------------------------------------------

std::vector<at::Tensor>
epd_fwd_kvcache(
    at::Tensor &q_a,
    const at::Tensor &kcache_a,
    const at::Tensor &vcache_a,
    std::optional<const at::Tensor> &seqlens_k_a_,
    std::optional<at::Tensor> &block_table_a_,
    std::optional<at::Tensor> &out_a_,
    at::Tensor &q_b,
    const at::Tensor &kcache_b,
    const at::Tensor &vcache_b,
    std::optional<const at::Tensor> &seqlens_k_b_,
    std::optional<at::Tensor> &block_table_b_,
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

    // --- Phase A: setup ---
    PhaseResult ra = setup_one_phase(
        q_a, kcache_a, vcache_a, seqlens_k_a_, block_table_a_, out_a_,
        softmax_scale, is_causal_a, window_size_left, window_size_right,
        num_splits_a);

    // --- Phase B: setup (force non-split for 1-warp decode traits) ---
    // The fused kernel uses 1-warp (32-thread) decode traits for occupancy >= 2.
    // These traits don't support split-KV (oaccum copy needs 128 threads).
    // Force num_splits=1 so decode processes full KV range per CTA.
    PhaseResult rb = setup_one_phase(
        q_b, kcache_b, vcache_b, seqlens_k_b_, block_table_b_, out_b_,
        softmax_scale, is_causal_b, window_size_left, window_size_right,
        /*num_splits=*/1);

    auto stream = at::cuda::getCurrentCUDAStream().stream();

    // Fall back to serial dispatch if phase B uses paged KV (not supported
    // with 1-warp traits) or phase A has paged KV with num_splits<=1.
    const bool paged_nosplit_a = ra.paged_KV && ra.params.num_splits <= 1;
    if (paged_nosplit_a || rb.paged_KV) {
        run_mha_fwd(ra.params, stream, /*force_split_kernel=*/ra.paged_KV);
        run_mha_fwd(rb.params, stream, /*force_split_kernel=*/rb.paged_KV);
    } else {
        // Allocate tbAssign as a zeroed torch tensor. It stays alive until
        // this function returns. Torch's caching allocator ensures the memory
        // won't be reused until kernels on the same stream complete.
        int numSMs = get_num_sm(get_current_device());
        auto tbAssign_tensor = torch::zeros({numSMs + 2},
            torch::dtype(torch::kInt32).device(q_a.device()));
        run_epd_fused_mha_fwd(ra.params, rb.params, stream,
            tbAssign_tensor.data_ptr<int>(), numSMs);
    }

    // --- Finalize outputs ---
    at::Tensor out_a = finalize_output(ra, out_a_);
    at::Tensor out_b = finalize_output(rb, out_b_);

    return {out_a, out_b};
}

} // namespace FLASH_NAMESPACE
