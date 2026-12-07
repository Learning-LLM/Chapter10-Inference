Trace `benchmarks/traces/baseline_prefill_p128.sqlite`

| Measure | Value |
| --- | --- |
| Host time (`scenario prefill_p128`) | 13.91 ms |
| GPU span | 12.37 ms |
| GPU busy | 2.24 ms (18.1% of the span) |
| Kernels | 619 |
| Steps | 1 |
| Kernels per step | 619.0 |
| Host time per step (mean) | 12.135 ms |
| GPU busy per step (mean) | 2.242 ms |

| Kernel | GPU time (ms) | Share |
| --- | --- | --- |
| `elementwise_kernel` | 0.63 | 28.0% |
| `nvjet_sm90_tst_24x64_64x16_4x2_h_bz_bias_TNN` | 0.34 | 15.3% |
| `vectorized_layer_norm_kernel` | 0.17 | 7.8% |
| `nvjet_sm90_tst_64x64_64x13_4x2_h_bz_splitK_TNT` | 0.17 | 7.5% |
| `Kernel2` | 0.16 | 7.3% |
| `nvjet_sm90_tst_64x64_64x13_2x1_v_bz_bias_TNT` | 0.16 | 7.0% |
| `CatArrayBatchedCopy` | 0.15 | 6.7% |
| `vectorized_elementwise_kernel` | 0.12 | 5.5% |
