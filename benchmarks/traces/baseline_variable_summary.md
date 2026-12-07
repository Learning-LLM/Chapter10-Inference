Trace `benchmarks/traces/baseline_variable.sqlite`

| Measure | Value |
| --- | --- |
| Host time (`scenario variable`) | 61442.66 ms |
| GPU span | 61433.36 ms |
| GPU busy | 60049.14 ms (97.7% of the span) |
| Kernels | 604,344 |
| Steps | 1,014 |
| Kernels per step | 596.0 |
| Host time per step (mean) | 59.417 ms |
| GPU busy per step (mean) | 59.220 ms |

| Kernel | GPU time (ms) | Share |
| --- | --- | --- |
| `Kernel2` | 19353.87 | 32.2% |
| `elementwise_kernel` | 12159.70 | 20.2% |
| `vectorized_elementwise_kernel` | 4265.34 | 7.1% |
| `CatArrayBatchedCopy` | 3813.24 | 6.4% |
| `cudnn_generated_fort_native_sdpa_sm90_flash_fprop_wgmma_f16_knob_7_64x` | 3333.70 | 5.6% |
| `vectorized_layer_norm_kernel` | 2254.03 | 3.8% |
| `nvjet_sm90_tst_256x128_64x4_1x2_h_bz_coopA_bias_TNT` | 2077.34 | 3.5% |
| `nvjet_sm90_tst_256x144_64x4_1x2_h_bz_coopA_bias_TNT` | 1602.69 | 2.7% |
