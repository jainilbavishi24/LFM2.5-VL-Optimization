# 20261204-170028_Orin_jetson_refs_hf

GPU: Orin (sm_87), driver None, torch 2.11.0+cu130, transformers 5.19.0, causal_conv1d: False, idle power: 6.7 W

| variant | workload | bs | gen | tiles | img tok | TTFT ms | vision ms | prefill ms | TPOT ms | tok/s | step host/gpu ms | J/run | J/tok (dyn) | avg W | min SM MHz | mem GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | img_fhd | 1 | 1 | 9 | 2300 | 1751.4 | – | – | – | – | –/– | 48.51 | – (–) | 27.7 | 1173 | 3.26 |
| baseline | img_fhd | 1 | 128 | 9 | 2300 | 1751.4 | – | – | 42.49 | 23.5 | –/– | 152.69 | 0.820 (0.537) | 21.4 | 1173 | 3.26 |
| baseline | img_small | 1 | 1 | 1 | 234 | 236.0 | – | – | – | – | –/– | 5.74 | – (–) | 24.6 | 1173 | 3.02 |
| baseline | img_small | 1 | 128 | 1 | 234 | 236.0 | – | – | 41.79 | 23.9 | –/– | 107.63 | 0.802 (0.523) | 19.4 | 1173 | 3.02 |
| baseline | text | 1 | 1 | 0 | 0 | 60.6 | – | – | – | – | –/– | 0.71 | – (–) | 11.5 | 1173 | 2.99 |
| baseline | text | 1 | 128 | 0 | 0 | 60.6 | – | – | 41.85 | 23.9 | –/– | 102.83 | 0.804 (0.525) | 19.1 | 1173 | 3.00 |
