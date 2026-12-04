# 20261204-184156_Orin_jetson_study_ablation_prep

GPU: Orin (sm_87), driver None, torch 2.11.0+cu130, transformers 5.19.0, causal_conv1d: False, idle power: 7.1 W

| variant | workload | bs | gen | tiles | img tok | TTFT ms | vision ms | prefill ms | TPOT ms | tok/s | step host/gpu ms | J/run | J/tok (dyn) | avg W | min SM MHz | mem GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fused_gemv_pf_vfused | img_fhd | 1 | 1 | 9 | 2300 | 1405.1 | – | – | – | – | –/– | 43.95 | – (–) | 31.2 | 1173 | 3.33 |
| fused_gemv_pf_vfused | img_fhd | 1 | 128 | 9 | 2300 | 1405.1 | – | – | 26.54 | 37.7 | –/– | 122.22 | 0.616 (0.429) | 25.6 | 1173 | 3.33 |
| fused_gemv_pf_vfused | img_small | 1 | 1 | 1 | 234 | 164.5 | – | – | – | – | –/– | 4.76 | – (–) | 29.0 | 1173 | 3.02 |
| fused_gemv_pf_vfused | img_small | 1 | 128 | 1 | 234 | 164.5 | – | – | 26.03 | 38.4 | –/– | 81.99 | 0.608 (0.424) | 23.6 | 1173 | 3.03 |
| fused_gemv_pf_vfused | text | 1 | 1 | 0 | 0 | 42.3 | – | – | – | – | –/– | 0.56 | – (–) | 13.1 | 1173 | 2.99 |
| fused_gemv_pf_vfused | text | 1 | 128 | 0 | 0 | 42.3 | – | – | 25.67 | 39.0 | –/– | 77.02 | 0.602 (0.421) | 23.3 | 1173 | 2.99 |
