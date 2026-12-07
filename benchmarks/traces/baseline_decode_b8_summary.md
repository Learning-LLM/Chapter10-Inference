Trace `benchmarks/traces/baseline_decode_b8.sqlite`

| Measure | Value |
| --- | --- |
| Host time (`scenario decode_b8`) | 2123.33 ms |
| GPU span | 2121.20 ms |
| GPU busy | 1991.74 ms (93.9% of the span) |
| Kernels | 76,288 |
| Steps | 128 |
| Kernels per step | 596.0 |
| Host time per step (mean) | 15.998 ms |
| GPU busy per step (mean) | 15.560 ms |

| Kernel | GPU time (ms) | Share |
| --- | --- | --- |
| `Kernel2` | 639.67 | 32.1% |
| `elementwise_kernel` | 395.50 | 19.9% |
| `vectorized_elementwise_kernel` | 132.87 | 6.7% |
| `CatArrayBatchedCopy` | 122.72 | 6.2% |
| `cudnn_generated_fort_native_sdpa_sm90_flash_fprop_wgmma_f16_knob_7_64x` | 94.50 | 4.7% |
| `vectorized_layer_norm_kernel` | 79.72 | 4.0% |
| `nvjet_sm90_tst_256x128_64x4_2x1_v_bz_coopA_bias_TNT` | 41.91 | 2.1% |
| `nvjet_sm90_tst_256x144_64x4_2x1_v_bz_coopA_bias_TNT` | 37.44 | 1.9% |
