# Paired statistics

Training level: n = 3 seeds, paired by seed, descriptive 95% interval with t(0.975, df=2) = 4.303. Corpus level: paired bootstrap on the same 1,014 sentence ids, 1,000 resamples, averaged over the three seeds; p from the paired difference distribution, Holm-corrected inside each family.

## innov / primary family

| contrast | metric | seed Δ mean | SD | seed 95% CI | corpus Δ | corpus 95% CI | p (bootstrap) | p (Holm) |
|---|---|---:|---:|---|---:|---|---:|---:|
| width 64: 4 heads vs 1 head | bleu | -0.72 | 0.40 | [-1.72, +0.28] | -0.72 | [-1.11, -0.33] | 0.002 | 0.002 |
| width 64: 4 heads vs 1 head | chrf | -0.70 | 0.25 | [-1.32, -0.08] | -0.70 | [-1.00, -0.42] | 0.002 | 0.002 |

- width 64: 4 heads vs 1 head: per-seed ΔBLEU s11 -1.05 s22 -0.83 s33 -0.27

## innov / secondary family

| contrast | metric | seed Δ mean | SD | seed 95% CI | corpus Δ | corpus 95% CI | p (bootstrap) | p (Holm) |
|---|---|---:|---:|---|---:|---|---:|---:|
| F_h1_dk16 vs same-batch base | bleu | -1.44 | 1.94 | [-6.25, +3.37] | -1.45 | [-1.90, -1.06] | 0.002 | 0.008 |
| F_h2_dk16 vs same-batch base | bleu | -1.17 | 2.38 | [-7.09, +4.75] | -1.18 | [-1.60, -0.76] | 0.002 | 0.008 |
| F_h4_dk16 vs same-batch base | bleu | -0.06 | 0.73 | [-1.88, +1.76] | -0.07 | [-0.47, +0.33] | 0.737 | 0.737 |
| F_h1_dk64 vs same-batch base | bleu | +0.66 | 0.69 | [-1.04, +2.36] | +0.65 | [+0.23, +1.04] | 0.006 | 0.012 |

- F_h1_dk16 vs same-batch base: per-seed ΔBLEU s11 -3.68 s22 -0.35 s33 -0.30
- F_h2_dk16 vs same-batch base: per-seed ΔBLEU s11 -0.34 s22 +0.68 s33 -3.86
- F_h4_dk16 vs same-batch base: per-seed ΔBLEU s11 -0.84 s22 +0.62 s33 +0.04
- F_h1_dk64 vs same-batch base: per-seed ΔBLEU s11 +0.21 s22 +1.45 s33 +0.31

## abcde / primary family

| contrast | metric | seed Δ mean | SD | seed 95% CI | corpus Δ | corpus 95% CI | p (bootstrap) | p (Holm) |
|---|---|---:|---:|---|---:|---|---:|---:|
| width 128: 4 heads vs 1 head | bleu | +0.11 | 1.17 | [-2.80, +3.03] | +0.12 | [-0.26, +0.54] | 0.637 | 0.637 |
| width 128: 4 heads vs 1 head | chrf | +0.10 | 0.21 | [-0.41, +0.62] | +0.10 | [-0.19, +0.39] | 0.531 | 0.531 |

- width 128: 4 heads vs 1 head: per-seed ΔBLEU s11 +1.42 s22 -0.85 s33 -0.24

## abcde / secondary family

| contrast | metric | seed Δ mean | SD | seed 95% CI | corpus Δ | corpus 95% CI | p (bootstrap) | p (Holm) |
|---|---|---:|---:|---|---:|---|---:|---:|
| A_h1 vs replicated base | bleu | +0.81 | 1.50 | [-2.90, +4.53] | +0.81 | [+0.36, +1.22] | 0.002 | 0.006 |
| A_h4 vs replicated base | bleu | +0.93 | 0.33 | [+0.11, +1.75] | +0.92 | [+0.52, +1.31] | 0.002 | 0.006 |
| A_h16 vs replicated base | bleu | -1.41 | 0.31 | [-2.17, -0.64] | -1.42 | [-1.79, -1.02] | 0.002 | 0.006 |

- A_h1 vs replicated base: per-seed ΔBLEU s11 -0.83 s22 +2.10 s33 +1.17
- A_h4 vs replicated base: per-seed ΔBLEU s11 +0.59 s22 +1.25 s33 +0.93
- A_h16 vs replicated base: per-seed ΔBLEU s11 -1.67 s22 -1.07 s33 -1.48

Reading rule (locked before launch): the equal-parameter contrasts are the primary tests. A 4-head-vs-1-head effect is reported as a split effect only if both widths point the same way, the corpus interval excludes zero and the Holm-corrected p is below 0.05; if the two widths disagree the result is a width effect; if an interval spans zero the design is underpowered.
