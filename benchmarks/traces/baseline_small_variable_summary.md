Trace `benchmarks/traces/baseline_small_variable.sqlite`

| Measure | Value |
| --- | --- |
| Host time (`scenario variable`) | 7486.11 ms |
| GPU span | 7478.60 ms |
| GPU busy | 7286.20 ms (97.4% of the span) |
| Kernels | 117,624 |
| Steps | 1,014 |
| Kernels per step | 116.0 |
| Host time per step (mean) | 3.413 ms |
| GPU busy per step (mean) | 7.186 ms |

| Kernel | GPU time (ms) | Share |
| --- | --- | --- |
| `Kernel2` | 5532.54 | 75.9% |
| `elementwise_kernel` | 512.65 | 7.0% |
| `cudnn_generated_fort_native_sdpa_sm90_flash_fprop_wgmma_f16_knob_7_64x` | 297.67 | 4.1% |
| `vectorized_layer_norm_kernel` | 228.75 | 3.1% |
| `vectorized_elementwise_kernel` | 182.05 | 2.5% |
| `CatArrayBatchedCopy` | 159.64 | 2.2% |
| `reduce_kernel` | 34.80 | 0.5% |
| `nvjet_sm90_tst_128x288_64x4_2x1_v_bz_coopA_bias_TNT` | 29.19 | 0.4% |
