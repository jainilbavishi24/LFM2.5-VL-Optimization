# 20261204-192545_Orin_jetson_study_img_hf

GPU: Orin (sm_87), driver None, torch 2.11.0+cu130, transformers 5.19.0, causal_conv1d: False, idle power: 6.7 W

| variant | workload | bs | gen | tiles | img tok | TTFT ms | vision ms | prefill ms | TPOT ms | tok/s | step host/gpu ms | J/run | J/tok (dyn) | avg W | min SM MHz | mem GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | img_fhd | 1 | 1 | 9 | 2300 | 1749.8 | – | – | – | – | –/– | 48.56 | – (–) | 27.7 | 1173 | 3.26 |
| baseline | img_hd | 1 | 1 | 3 | 764 | 624.5 | – | – | – | – | –/– | 16.71 | – (–) | 26.8 | 1173 | 3.08 |
| baseline | img_small | 1 | 1 | 1 | 234 | 238.7 | – | – | – | – | –/– | 5.55 | – (–) | 23.6 | 1173 | 3.02 |
| baseline | text | 1 | 1 | 0 | 0 | 61.7 | – | – | – | – | –/– | 0.70 | – (–) | 11.7 | 1173 | 2.99 |
| cudagraph | img_fhd | 1 | 1 | 9 | 2300 | 1728.3 | – | – | – | – | –/– | 48.56 | – (–) | 28.1 | 1173 | 3.27 |
| cudagraph | img_hd | 1 | 1 | 3 | 764 | 601.3 | – | – | – | – | –/– | 16.65 | – (–) | 27.7 | 1173 | 3.09 |
| cudagraph | img_small | 1 | 1 | 1 | 234 | 220.5 | – | – | – | – | –/– | 5.49 | – (–) | 25.2 | 1173 | 3.02 |
| cudagraph | text | 1 | 1 | 0 | 0 | 50.0 | – | – | – | – | –/– | 0.61 | – (–) | 12.1 | 1173 | 3.00 |
