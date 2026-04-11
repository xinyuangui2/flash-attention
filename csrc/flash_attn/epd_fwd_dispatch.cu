/******************************************************************************
 * EPD-Attention runtime dispatcher.
 *
 * Instantiates the fused kernel for needed template combinations.
 * Phase B (decode) always uses non-split path with 1-warp traits for
 * occupancy >= 2 CTAs per SM.
 *
 * Template axes: Is_causal_a x Is_causal_b x UseSplit_a = 8 variants
 * (UseSplit_b is always false — 1-warp traits don't support split-KV)
 *
 * Currently supports: fp16 + bf16, hdim=128 only.
 ******************************************************************************/

#include "src/namespace_config.h"
#include "src/epd_fwd_launch_template.h"

#include <cutlass/numeric_types.h>

namespace FLASH_NAMESPACE {

void run_epd_fused_mha_fwd(Flash_fwd_params &params_a, Flash_fwd_params &params_b, cudaStream_t stream, int *tbAssign, int numSMs) {
    TORCH_CHECK(params_a.d == 128, "EPD fused kernel only supports head_dim=128, got ", params_a.d);
    TORCH_CHECK(params_b.d == 128, "EPD fused kernel only supports head_dim=128, got ", params_b.d);
    TORCH_CHECK(params_a.d == params_b.d);
    TORCH_CHECK(params_a.is_bf16 == params_b.is_bf16);

    // Phase B (decode) always uses non-split 1-warp path for occupancy benefit.
    // The caller must set params_b.num_splits = 1 and not use paged KV for B.
    constexpr bool UseSplit_b = false;

    if (!params_a.is_bf16) {
        BOOL_SWITCH(params_a.is_causal, Is_causal_a, [&] {
            BOOL_SWITCH(params_b.is_causal, Is_causal_b, [&] {
                BOOL_SWITCH(params_a.num_splits > 1 || params_a.block_table != nullptr, UseSplit_a, [&] {
                    run_epd_fused_mha_fwd_hdim128<cutlass::half_t,
                        Is_causal_a, Is_causal_b, UseSplit_a, UseSplit_b>(
                        params_a, params_b, stream, tbAssign, numSMs);
                });
            });
        });
    } else {
        BOOL_SWITCH(params_a.is_causal, Is_causal_a, [&] {
            BOOL_SWITCH(params_b.is_causal, Is_causal_b, [&] {
                BOOL_SWITCH(params_a.num_splits > 1 || params_a.block_table != nullptr, UseSplit_a, [&] {
                    run_epd_fused_mha_fwd_hdim128<cutlass::bfloat16_t,
                        Is_causal_a, Is_causal_b, UseSplit_a, UseSplit_b>(
                        params_a, params_b, stream, tbAssign, numSMs);
                });
            });
        });
    }
}

} // namespace FLASH_NAMESPACE
