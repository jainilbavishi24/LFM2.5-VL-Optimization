# 20261205-001114_Orin_jetson_study_phases_ours

GPU: Orin (sm_87), driver None, torch 2.11.0+cu130, transformers 5.19.0, causal_conv1d: False, idle power: 6.8 W

| variant | workload | bs | gen | tiles | img tok | TTFT ms | vision ms | prefill ms | TPOT ms | tok/s | step host/gpu ms | J/run | J/tok (dyn) | avg W | min SM MHz | mem GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fused_gemv_pf_vfused | img_fhd | 1 | 1 | 9 | 2300 | 1364.2 | 902.1 | – | – | – | –/– | 42.61 | – (–) | 31.2 | 1173 | 3.39 |
| fused_gemv_pf_vfused | img_small | 1 | 1 | 1 | 234 | 163.5 | 93.8 | – | – | – | –/– | 4.38 | – (–) | 27.1 | 1173 | 3.04 |
