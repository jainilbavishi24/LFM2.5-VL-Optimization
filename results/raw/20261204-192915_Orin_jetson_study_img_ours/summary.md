# 20261204-192915_Orin_jetson_study_img_ours

GPU: Orin (sm_87), driver None, torch 2.11.0+cu130, transformers 5.19.0, causal_conv1d: False, idle power: 6.7 W

| variant | workload | bs | gen | tiles | img tok | TTFT ms | vision ms | prefill ms | TPOT ms | tok/s | step host/gpu ms | J/run | J/tok (dyn) | avg W | min SM MHz | mem GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fused_gemv_pf_vfused | img_fhd | 1 | 1 | 9 | 2300 | 1376.5 | – | – | – | – | –/– | 43.08 | – (–) | 31.3 | 1173 | 3.42 |
| fused_gemv_pf_vfused | img_hd | 1 | 1 | 3 | 764 | 468.3 | – | – | – | – | –/– | 14.37 | – (–) | 30.8 | 1173 | 3.15 |
| fused_gemv_pf_vfused | img_small | 1 | 1 | 1 | 234 | 162.4 | – | – | – | – | –/– | 4.53 | – (–) | 28.1 | 1173 | 3.04 |
| fused_gemv_pf_vfused | text | 1 | 1 | 0 | 0 | 42.8 | – | – | – | – | –/– | 0.56 | – (–) | 12.8 | 1173 | 2.99 |
| fused_w8all_pf_vfused | img_fhd | 1 | 1 | 9 | 2300 | 1627.7 | – | – | – | – | –/– | 40.51 | – (–) | 24.9 | 1173 | 2.20 |
| fused_w8all_pf_vfused | img_hd | 1 | 1 | 3 | 764 | 559.7 | – | – | – | – | –/– | 13.65 | – (–) | 24.5 | 1173 | 1.95 |
| fused_w8all_pf_vfused | img_small | 1 | 1 | 1 | 234 | 183.3 | – | – | – | – | –/– | 4.22 | – (–) | 23.0 | 1173 | 1.86 |
| fused_w8all_pf_vfused | text | 1 | 1 | 0 | 0 | 26.4 | – | – | – | – | –/– | 0.42 | – (–) | 15.7 | 1173 | 1.82 |
