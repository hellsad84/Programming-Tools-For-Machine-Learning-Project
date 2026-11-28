# Week 4 measured translation results

Measured workflow: [Transformer reproduction #1](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/46128390884), 7 m 24 s.
Commit: `4ebac33e3816cf84a7251ae3e63aa558b5a94c57` (main).
Environment: macOS 15.8.2, Apple M1 (arm64), Python 3.13.15, PyTorch 2.15.0.

[Report outline](report-outline.md) · [Data check](data-check.md) · [Raw scores](full/runs.csv) · [Seed averages](full/summary.csv) · [Paired gains](full/paired.csv) · [Win counts](full/gains.csv)

| Training pairs | Seed | Heads | BLEU | Validation NLL | Evidence |
| ---: | ---: | ---: | ---: | ---: | --- |
| 5,000 | 11 | 1 | 5.69 | 4.1053 | [metrics](full/evidence/5000/h1_s11/metrics.json) |
| 5,000 | 11 | 8 | 6.75 | 4.0647 | [metrics](full/evidence/5000/h8_s11/metrics.json) |
| 5,000 | 22 | 1 | 3.73 | 4.1429 | [metrics](full/evidence/5000/h1_s22/metrics.json) |
| 5,000 | 22 | 8 | 6.17 | 4.0675 | [metrics](full/evidence/5000/h8_s22/metrics.json) |
| 5,000 | 33 | 1 | 5.97 | 4.0951 | [metrics](full/evidence/5000/h1_s33/metrics.json) |
| 5,000 | 33 | 8 | 7.17 | 4.0596 | [metrics](full/evidence/5000/h8_s33/metrics.json) |

Seed averages:

| Training pairs | Heads | BLEU mean ± sample SD | NLL mean ± sample SD |
| ---: | ---: | --- | --- |
| 5,000 | 1 | 5.13 ± 1.22 | 4.1145 ± 0.0251 |
| 5,000 | 8 | 6.70 ± 0.50 | 4.0639 ± 0.0040 |

At 5,000 pairs, eight heads scored higher on all three seeds. The paired gains (eight minus one) were 1.06, 2.44 and 1.19 BLEU, with a mean of 1.56 and a sample SD of 0.76. Validation NLL also favoured eight heads on every seed, by 0.036 to 0.075.

Most of the spread comes from seed 22, where the one-head run finished at BLEU 3.73; without that seed the mean gain would be 1.13 BLEU. Three seeds at 500 updates support a direction, not a stable size, and the test split was not scored.

This note covers the 5,000-pair condition. The 2,500-pair subset was built and checked (see the [data check](data-check.md)) but has not been through a measured run.

SacreBLEU signature: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`.
