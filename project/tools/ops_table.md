| 目录 | Inkling 闭包 | 引入者/依赖链 | A 删四模型 | B 再裁 qwen3_5 | CMake | tests/bench |
|---|---|---|---|---|---|---|
| attn_input_proj | 否 | public API: src/calibration/device_calibration.cu | 保留 | 保留 | sources.cmake | 9/3 |
| candidate_selector | 否 | public API: src/models/dspine/drafter.cpp | 保留 | 保留 | sources.cmake | 2/1 |
| common | 是 | closure: src/runtime/engine/model_instance.cpp -> src/ops/common/device_route.h | 保留 | 保留 | basic_sources | 20/3 |
| context_kv_materialize | 否 | public API: src/models/qwen3_5/execution/draft.cpp | 保留 | 可删 | sources.cmake | 1/1 |
| dspine | 否 | public API: src/models/dspine/drafter.cpp | 保留 | 保留 | sources.cmake | 1/0 |
| dynamic_grouped_conv | 否 | public API: src/models/qwen3_5/execution/draft.cpp | 保留 | 可删 | sources.cmake | 3/2 |
| gdn_gating_proj | 否 | public API: src/models/qwen3_5/execution/gdn.cpp | 保留 | 可删 | sources.cmake | 1/1 |
| gdn_input_proj | 否 | public API: src/calibration/device_calibration.cu | 保留 | 保留 | sources.cmake | 11/3 |
| hyper_connection | 否 | - | 可删 | 可删 | basic_sources | 3/1 |
| kernel | 是 | closure: src/ops/kv_cache/kv_row_codec.cuh -> src/ops/kv_cache/e8_root_codec.cuh -> src/ops/kernel/paged_kv_address.cuh | 保留 | 保留 | none | 0/1 |
| kv_cache | 是 | closure: src/ops/kv_cache/row128_codec.cuh -> src/ops/kv_cache/kv_row_codec.cuh -> src/ops/kv_cache/e8_root_codec.cuh | 保留 | 保留 | sources.cmake | 15/0 |
| kv_stream | 否 | - | 可删 | 可删 | basic_sources | 1/0 |
| launcher | 否 | public API: src/calibration/device_calibration.cu | 保留 | 保留 | basic_sources | 0/2 |
| linear | 是 | closure: src/models/inkling2/cpu_experts.cpp -> src/ops/linear/gguf/ggml_bridge.h | 保留 | 保留 | sources.cmake | 65/4 |
| linear_add | 否 | public API: src/calibration/device_calibration.cu | 保留 | 保留 | sources.cmake | 13/9 |
| linear_attention | 否 | public API: src/calibration/device_calibration.cu | 保留 | 保留 | sources.cmake | 0/1 |
| linear_pair | 否 | public API: src/models/dspine/drafter.cpp | 保留 | 保留 | sources.cmake | 3/2 |
| linear_swiglu | 否 | public API: src/calibration/device_calibration.cu | 保留 | 保留 | sources.cmake | 16/8 |
| linear_topk | 否 | public API: src/models/qwen3_5/execution/draft.cpp | 保留 | 可删 | sources.cmake | 1/1 |
| moe_experts | 是 | closure: src/models/inkling2/cpu_experts.h -> src/ops/moe_experts/gguf_expert_cpu.h | 保留 | 保留 | basic_sources | 8/2 |
| moe_route | 否 | - | 可删 | 可删 | basic_sources | 2/0 |
| ple_inject | 否 | - | 可删 | 可删 | basic_sources | 2/0 |
| qsa_indexer | 否 | - | 可删 | 可删 | basic_sources | 2/1 |
| rmsnorm_rope | 否 | public API: src/models/dspine/drafter.cpp | 保留 | 保留 | sources.cmake | 2/1 |
| softmax_attention | 否 | public API: src/calibration/device_calibration.cu | 保留 | 保留 | sources.cmake | 8/4 |
| sparse_attention | 否 | - | 可删 | 可删 | basic_sources | 3/0 |
| sparse_moe | 是 | closure: src/models/qwen3_5/execution/expert_runtime.h -> src/ops/sparse_moe/streamed_cpu.h | 保留 | 保留 | sources.cmake | 4/1 |
| wrapper | 否 | - | 可删 | 可删 | basic_sources | 0/0 |