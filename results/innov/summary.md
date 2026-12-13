# Innovation batch summary

runs recorded: 15 (expected 15 = 5 configs x 3 seeds)

validation ids: identical across all runs (b517c42bb5b40909...)

| config | h | d_k=d_v | width | params | BLEU mean | SD | Δ vs same-batch base | Δ SD | NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 8 | 16 | 128 | 2929056 | 18.08 | 0.46 | — | — | 3.2453 |
| F_h1_dk16 | 1 | 16 | 16 | 2409936 | 16.64 | 1.48 | -1.44 | 1.94 | 3.2971 |
| F_h2_dk16 | 2 | 16 | 32 | 2484096 | 16.91 | 2.51 | -1.17 | 2.38 | 3.2854 |
| F_h4_dk16 | 4 | 16 | 64 | 2632416 | 18.02 | 0.32 | -0.06 | 0.73 | 3.2361 |
| F_h1_dk64 | 1 | 64 | 64 | 2632416 | 18.74 | 0.51 | +0.66 | 0.69 | 3.1894 |

Primary contrast: `F_h4_dk16` vs `F_h1_dk64` -- width 64 and parameter count 2,632,416 for both, so only the head partition differs.

