# 20261205-001014_Orin_jetson_study_phases_hf

GPU: Orin (sm_87), driver None, torch 2.11.0+cu130, transformers 5.19.0, causal_conv1d: False, idle power: 6.8 W

| variant | workload | bs | gen | tiles | img tok | TTFT ms | vision ms | prefill ms | TPOT ms | tok/s | step host/gpu ms | J/run | J/tok (dyn) | avg W | min SM MHz | mem GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | img_fhd | 1 | 1 | 9 | 2300 | 1744.2 | 1129.0 | 560.2 | – | – | –/– | 48.18 | – (–) | 27.6 | 1173 | 3.26 |
| baseline | img_small | 1 | 1 | 1 | 234 | 237.4 | 125.3 | 83.1 | – | – | –/– | 5.27 | – (–) | 21.8 | 1173 | 3.02 |
