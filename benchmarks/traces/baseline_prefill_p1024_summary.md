Trace `benchmarks/traces/baseline_prefill_p1024.sqlite`

| Measure | Value |
| --- | --- |
| Host time (`scenario prefill_p1024`) | 14.28 ms |
| GPU span | 12.83 ms |
| GPU busy | 4.66 ms (36.3% of the span) |
| Kernels | 595 |
| Steps | 1 |
| Kernels per step | 595.0 |
| Host time per step (mean) | 11.761 ms |
| GPU busy per step (mean) | 4.663 ms |

| Kernel | GPU time (ms) | Share |
| --- | --- | --- |
| `Kernel2` | 1.11 | 23.9% |
| `elementwise_kernel` | 0.96 | 20.6% |
| `nvjet_sm90_tst_128x64_64x8_1x2_h_bz_TNT` | 0.56 | 12.0% |
| `nvjet_sm90_tst_128x64_64x8_1x2_h_bz_bias_TNT` | 0.47 | 10.1% |
| `nvjet_sm90_tst_256x128_64x4_1x2_h_bz_coopA_bias_TNT` | 0.37 | 7.8% |
| `cudnn_generated_fort_native_sdpa_sm90_flash_fprop_wgmma_f16_knob_7_64x` | 0.31 | 6.7% |
| `CatArrayBatchedCopy` | 0.31 | 6.7% |
| `vectorized_elementwise_kernel` | 0.28 | 6.0% |
