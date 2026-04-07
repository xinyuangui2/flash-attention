/******************************************************************************
 * EPD-Attention CUDA dispatcher.
 *
 * Contains run_epd_fused_mha_fwd — the runtime dispatcher that selects
 * fusedOp and calls into the templated launch code. Must be compiled by nvcc.
 ******************************************************************************/

#include "src/flash.h"
#include "src/static_switch.h"
#include "src/epd_fwd_launch_template.h"

#include <ATen/cuda/CUDAContext.h>
#include <cutlass/numeric_types.h>

namespace FLASH_NAMESPACE {

// Runtime dispatcher (currently hdim128 only)
void run_epd_fused_mha_fwd(Flash_fwd_params &params_a, Flash_fwd_params &params_b, cudaStream_t stream) {
    TORCH_CHECK(params_a.d == 128, "EPD-Attention currently supports head_dim=128 only, got ", params_a.d);
    constexpr static int kHeadDim = 128;
    BOOL_SWITCH(params_a.is_causal, Is_causal_a, [&] {
        BOOL_SWITCH(params_b.num_splits > 1, SplitB, [&] {
            // Auto-select fusedOp based on workload
            auto dprops = at::cuda::getCurrentDeviceProperties();
            int dim_a = params_a.num_splits > 1 ? 64 : 128;
            int work_a = params_a.b * params_a.h * ((params_a.seqlen_q + dim_a - 1) / dim_a) * params_a.num_splits;
            int work_b = params_b.b * params_b.h * ((params_b.seqlen_q + 64) / 64) * params_b.num_splits;

            if (params_a.num_splits > 1 || params_b.num_splits > 1) {
                run_epd_fused_mha_fwd_<cutlass::half_t, kHeadDim, Is_causal_a, 9, SplitB>(params_a, params_b, stream);
            } else if (work_a < dprops->multiProcessorCount * 2 && work_b < dprops->multiProcessorCount * 3) {
                run_epd_fused_mha_fwd_<cutlass::half_t, kHeadDim, Is_causal_a, 11, SplitB>(params_a, params_b, stream);
            } else if (work_b >= work_a) {
                run_epd_fused_mha_fwd_<cutlass::half_t, kHeadDim, Is_causal_a, 11, SplitB>(params_a, params_b, stream);
            } else {
                run_epd_fused_mha_fwd_<cutlass::half_t, kHeadDim, Is_causal_a, 9, SplitB>(params_a, params_b, stream);
            }
        });
    });
}

} // namespace FLASH_NAMESPACE
