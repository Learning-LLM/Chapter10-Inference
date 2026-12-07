Trace `benchmarks/traces/baseline_decode_b1.sqlite`

| Measure | Value |
| --- | --- |
| Host time (`scenario decode_b1`) | 1435.32 ms |
| GPU span | 1433.22 ms |
| GPU busy | 448.69 ms (31.3% of the span) |
| Kernels | 76,160 |
| Steps | 128 |
| Kernels per step | 595.0 |
| Host time per step (mean) | 10.923 ms |
| GPU busy per step (mean) | 3.505 ms |

| Kernel | GPU time (ms) | Share |
| --- | --- | --- |
| `elementwise_kernel` | 96.50 | 21.5% |
| `Kernel2` | 89.25 | 19.9% |
| `CatArrayBatchedCopy` | 30.84 | 6.9% |
| `cudnn_generated_fort_native_sdpa_sm90_flash_fprop_wgmma_f16_knob_7_64x` | 29.52 | 6.6% |
| `vectorized_elementwise_kernel` | 25.73 | 5.7% |
| `vectorized_layer_norm_kernel` | 25.55 | 5.7% |
| `nvjet_sm90_tst_64x80_64x11_2x1_v_bz_bias_TNT` | 24.92 | 5.6% |
| `nvjet_sm90_tst_64x80_64x11_2x1_v_bz_TNT` | 19.48 | 4.3% |
