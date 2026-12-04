# 20261204-184343_Orin_jetson_study_ablation_vgraph

GPU: Orin (sm_87), driver None, torch 2.11.0+cu130, transformers 5.19.0, causal_conv1d: False, idle power: 7.1 W

| variant | workload | bs | gen | tiles | img tok | TTFT ms | vision ms | prefill ms | TPOT ms | tok/s | step host/gpu ms | J/run | J/tok (dyn) | avg W | min SM MHz | mem GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fused_gemv_pf_vfused | img_fhd | 1 | 1 | 9 | 2300 | 1405.6 | – | – | – | – | –/– | 43.99 | – (–) | 31.3 | 1173 | 3.39 |
| fused_gemv_pf_vfused | img_fhd | 1 | 128 | 9 | 2300 | 1405.6 | – | – | 26.80 | 37.3 | –/– | 122.64 | 0.619 (0.429) | 25.5 | 1173 | 3.39 |
| fused_gemv_pf_vfused | img_small | 1 | 1 | 1 | 234 | 162.3 | – | – | – | – | –/– | 4.72 | – (–) | 29.4 | 1173 | 3.04 |
| fused_gemv_pf_vfused | img_small | 1 | 128 | 1 | 234 | 162.3 | – | – | 26.25 | 38.1 | –/– | 82.15 | 0.610 (0.423) | 23.5 | 1173 | 3.05 |
| fused_gemv_pf_vfused | text | 1 | 1 | 0 | 0 | 42.8 | – | – | – | – | –/– | 0.59 | – (–) | 13.0 | 1173 | 2.99 |
| fused_gemv_pf_vfused | text | 1 | 128 | 0 | 0 | 42.8 | – | – | 26.07 | 38.4 | –/– | 77.50 | 0.606 (0.420) | 23.1 | 1173 | 2.99 |
