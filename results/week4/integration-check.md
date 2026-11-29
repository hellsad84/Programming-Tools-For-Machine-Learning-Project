# Week 4 integration check

The full comparison ran on 29 November 2026 at commit `361328351209034c0e6dac370de5db302605badf`. GitHub artifact `transformer-results-46258735586-1` (ID 15308584003) contains the measured results under `actions-results/full/`. Its downloaded ZIP matched GitHub’s SHA-256 digest `076c25c319f90a2a6abbd08f1b8c593c81276d81162cd64190379f596ca99ecf`. [Workflow run](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/46258735586)

All twelve archived metrics records matched the job log and the BLEU and NLL columns of `runs.csv`. Each recorded 500 updates and 1,014 validation pairs. Both head counts had matching batch-order and manifest hashes, token and example counts, parameter counts and BLEU signatures within each training-size/seed pair.

## Two records traced to source

Paths below are relative to `actions-results/full/`.

| Metrics file | Heads | Seed | Validation pairs | BLEU | Validation NLL |
|---|---:|---:|---:|---:|---:|
| `evidence/5000/h8_s11/metrics.json` | 8 | 11 | 1,014 | 6.752218 | 4.064678 |
| `evidence/2500/h8_s11/metrics.json` | 8 | 11 | 1,014 | 8.216383 | 4.124831 |

## Paired calculation

The gain is eight-head BLEU minus one-head BLEU within a seed. The final column subtracts the 5,000-pair gain from the 2,500-pair gain. All calculations used unrounded metrics.

| Seed | Gain at 5,000 pairs | Gain at 2,500 pairs | Change in gain |
|---:|---:|---:|---:|
| 11 | +1.0574 | +0.9753 | −0.0821 |
| 22 | +2.4434 | +1.7185 | −0.7249 |
| 33 | +1.1941 | +0.2017 | −0.9924 |
| Mean | +1.5650 | +0.9652 | −0.5998 |

The recomputed means and sample standard deviations (0.7638 and 0.7584) agree with `gains.csv`. All three signed changes agree with `extension.csv`. The smaller subset had a smaller eight-head advantage at each seed. T2 separately rescored the archived translations against the frozen references. The NLL values were checked against the recorded metrics. [Paired evaluation audit](pair-check.md)
