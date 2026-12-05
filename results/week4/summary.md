# Week 4 measured translation results

Measured workflow: [Transformer reproduction #3](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/46258735586), one job, 12 models, 12 m 13 s.
Commit: `361328351209034c0e6dac370de5db302605badf` (main).
Environment: macOS 15.8.2, Apple M1 (arm64), Python 3.13.15, PyTorch 2.15.0.

[Report outline](report-outline.md) · [Data check](data-check.md) · [Pair check](pair-check.md) · [Raw scores](full/runs.csv) · [Seed averages](full/summary.csv) · [Paired gains](full/paired.csv) · [Win counts](full/gains.csv) · [Extension](full/extension.csv)· [Independent rerun](reproduction-log.md)

| Training pairs | Seed | Heads | BLEU | Validation NLL | Evidence |
| ---: | ---: | ---: | ---: | ---: | --- |
| 5,000 | 11 | 1 | 5.69 | 4.1053 | [metrics](full/evidence/5000/h1_s11/metrics.json) |
| 5,000 | 11 | 8 | 6.75 | 4.0647 | [metrics](full/evidence/5000/h8_s11/metrics.json) |
| 5,000 | 22 | 1 | 3.73 | 4.1429 | [metrics](full/evidence/5000/h1_s22/metrics.json) |
| 5,000 | 22 | 8 | 6.17 | 4.0675 | [metrics](full/evidence/5000/h8_s22/metrics.json) |
| 5,000 | 33 | 1 | 5.97 | 4.0951 | [metrics](full/evidence/5000/h1_s33/metrics.json) |
| 5,000 | 33 | 8 | 7.17 | 4.0596 | [metrics](full/evidence/5000/h8_s33/metrics.json) |
| 2,500 | 11 | 1 | 7.24 | 4.1610 | [metrics](full/evidence/2500/h1_s11/metrics.json) |
| 2,500 | 11 | 8 | 8.22 | 4.1248 | [metrics](full/evidence/2500/h8_s11/metrics.json) |
| 2,500 | 22 | 1 | 4.87 | 4.1958 | [metrics](full/evidence/2500/h1_s22/metrics.json) |
| 2,500 | 22 | 8 | 6.59 | 4.1413 | [metrics](full/evidence/2500/h8_s22/metrics.json) |
| 2,500 | 33 | 1 | 6.62 | 4.1833 | [metrics](full/evidence/2500/h1_s33/metrics.json) |
| 2,500 | 33 | 8 | 6.82 | 4.1204 | [metrics](full/evidence/2500/h8_s33/metrics.json) |

Seed averages:

| Training pairs | Heads | BLEU mean ± sample SD | NLL mean ± sample SD |
| ---: | ---: | --- | --- |
| 5,000 | 1 | 5.13 ± 1.22 | 4.1145 ± 0.0251 |
| 5,000 | 8 | 6.70 ± 0.50 | 4.0639 ± 0.0040 |
| 2,500 | 1 | 6.25 ± 1.23 | 4.1800 ± 0.0177 |
| 2,500 | 8 | 7.21 ± 0.88 | 4.1288 ± 0.0110 |

![Validation BLEU by head count across three training seeds](full/validation_bleu.png)

Eight heads won all six pairs. At 5,000 pairs the paired gains (eight minus one) were 1.06, 2.44 and 1.19 BLEU, mean 1.56 with a sample SD of 0.76. At 2,500 pairs they were 0.98, 1.72 and 0.20, mean 0.97 with a sample SD of 0.76. Validation NLL moved the same way on every pair, by 0.036 to 0.075.

The absolute scores are higher at 2,500 pairs, not lower: BLEU rises from 5.13 to 6.25 for one head and from 6.70 to 7.21 for eight heads. With a fixed budget of 500 updates at a nominal batch size of 16, the models saw 7,992 examples in the 5,000-pair condition and 7,964 in the 2,500-pair condition, about 1.60 and 3.19 passes over the respective pools. Both conditions scored the same 1,014 validation captions. Because the number of distinct examples and average exposure changed together, this comparison cannot identify what caused the higher absolute BLEU on the smaller subset.

The advantage of eight heads shrinks on the smaller subset by 0.60 BLEU on average. Per seed the change is −0.08 (11), −0.72 (22) and −0.99 (33) BLEU, so the direction never reverses but the size does drop.

Two limits to keep in mind. The six 2,500-pair runs saw 7,964 training examples in 500 updates rather than 8,000, because the last batch stops at the end of the shuffled list. Three seeds on one dataset, one model size and one update budget are enough to show a repeated direction, not to estimate a stable effect size, and no significance test was run.

SacreBLEU signature: `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`.
