# 20261204-170309_Orin_jetson_refs_compile

GPU: Orin (sm_87), driver None, torch 2.11.0+cu130, transformers 5.19.0, causal_conv1d: False, idle power: 6.7 W

| variant | workload | bs | gen | tiles | img tok | TTFT ms | vision ms | prefill ms | TPOT ms | tok/s | step host/gpu ms | J/run | J/tok (dyn) | avg W | min SM MHz | mem GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| compile_static | img_fhd | 1 | 1 | 9 | 2300 | 1772.1 | – | – | – | – | –/– | 48.90 | – (–) | 27.6 | 1173 | 3.26 |
| compile_static | img_fhd | 1 | 128 | 9 | 2300 | 1772.1 | – | – | 33.08 | 30.2 | –/– | 143.97 | 0.749 (0.526) | 24.1 | 1173 | 3.26 |
| compile_static | img_small | 1 | 1 | 1 | 234 | 234.8 | – | – | – | – | –/– | 5.85 | – (–) | 24.9 | 1173 | 3.02 |
| compile_static | img_small | 1 | 128 | 1 | 234 | 234.8 | – | – | 30.25 | 33.1 | –/– | 91.45 | 0.674 (0.470) | 22.5 | 1173 | 3.02 |
| compile_static | text | 1 | 1 | 0 | 0 | 64.2 | – | – | – | – | –/– | 0.75 | – (–) | 11.3 | 1173 | 2.99 |
| compile_static | text | 1 | 128 | 0 | 0 | 64.2 | – | – | 30.16 | 33.2 | –/– | 85.89 | 0.670 (0.467) | 22.1 | 1173 | 3.00 |
