# 20261204-170710_Orin_jetson_refs_graph

GPU: Orin (sm_87), driver None, torch 2.11.0+cu130, transformers 5.19.0, causal_conv1d: False, idle power: 6.7 W

| variant | workload | bs | gen | tiles | img tok | TTFT ms | vision ms | prefill ms | TPOT ms | tok/s | step host/gpu ms | J/run | J/tok (dyn) | avg W | min SM MHz | mem GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cudagraph | img_fhd | 1 | 1 | 9 | 2300 | 1734.1 | – | – | – | – | –/– | 48.44 | – (–) | 27.9 | 1173 | 3.30 |
| cudagraph | img_fhd | 1 | 128 | 9 | 2300 | 1734.1 | – | – | 27.78 | 36.0 | –/– | 135.32 | 0.684 (0.497) | 25.7 | 1173 | 3.34 |
| cudagraph | img_small | 1 | 1 | 1 | 234 | 218.5 | – | – | – | – | –/– | 5.67 | – (–) | 26.2 | 1173 | 3.04 |
| cudagraph | img_small | 1 | 128 | 1 | 234 | 218.5 | – | – | 26.89 | 37.2 | –/– | 89.72 | 0.662 (0.481) | 24.7 | 1173 | 3.06 |
| cudagraph | text | 1 | 1 | 0 | 0 | 49.4 | – | – | – | – | –/– | 0.58 | – (–) | 11.8 | 1173 | 2.99 |
| cudagraph | text | 1 | 128 | 0 | 0 | 49.4 | – | – | 27.06 | 37.0 | –/– | 84.65 | 0.662 (0.480) | 24.3 | 1173 | 3.01 |
