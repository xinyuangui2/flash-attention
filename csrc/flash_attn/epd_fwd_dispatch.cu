/******************************************************************************
 * EPD-Attention runtime dispatcher.
 *
 * Instantiates the fused kernel for all needed template combinations:
 *   Is_causal_a x Is_causal_b x UseSplit_a x UseSplit_b = 16 variants
 * (Is_even_MN handled at runtime inside run_epd_fused_fwd via BOOL_SWITCH)
 *
 * Currently supports: fp16, hdim=128 only.
 ******************************************************************************/

#include "src/namespace_config.h"
#include "src/epd_fwd_launch_template.h"

#include <cutlass/numeric_types.h>

namespace FLASH_NAMESPACE {

void run_epd_fused_mha_fwd(Flash_fwd_params &params_a, Flash_fwd_params &params_b, cudaStream_t stream) {
    TORCH_CHECK(params_a.d == 128, "EPD fused kernel only supports head_dim=128, got ", params_a.d);
    TORCH_CHECK(params_b.d == 128, "EPD fused kernel only supports head_dim=128, got ", params_b.d);

    // Both phases must have same head dim and same dtype
    TORCH_CHECK(params_a.d == params_b.d);
    TORCH_CHECK(params_a.is_bf16 == params_b.is_bf16);

    if (!params_a.is_bf16) {
        // fp16
        BOOL_SWITCH(params_a.is_causal, Is_causal_a, [&] {
            BOOL_SWITCH(params_b.is_causal, Is_causal_b, [&] {
                BOOL_SWITCH(params_a.num_splits > 1 || params_a.block_table != nullptr, UseSplit_a, [&] {
                    BOOL_SWITCH(params_b.num_splits > 1 || params_b.block_table != nullptr, UseSplit_b, [&] {
                        run_epd_fused_mha_fwd_hdim128<cutlass::half_t,
                            Is_causal_a, Is_causal_b, UseSplit_a, UseSplit_b>(
                            params_a, params_b, stream);
                    });
                });
            });
        });
    } else {
        // bf16
        BOOL_SWITCH(params_a.is_causal, Is_causal_a, [&] {
            BOOL_SWITCH(params_b.is_causal, Is_causal_b, [&] {
                BOOL_SWITCH(params_a.num_splits > 1 || params_a.block_table != nullptr, UseSplit_a, [&] {
                    BOOL_SWITCH(params_b.num_splits > 1 || params_b.block_table != nullptr, UseSplit_b, [&] {
                        run_epd_fused_mha_fwd_hdim128<cutlass::bfloat16_t,
                            Is_causal_a, Is_causal_b, UseSplit_a, UseSplit_b>(
                            params_a, params_b, stream);
                    });
                });
            });
        });
    }
}

} // namespace FLASH_NAMESPACE
