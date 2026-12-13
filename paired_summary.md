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

## Not computed

- width 128 (A_h4 vs A_h1) and the three A-vs-base rows need the archived Table 3 predictions: download the `abcde-*` artifacts and pass `--abcde <dir>/runs/abcde` (the archived run directory keeps eval/valid.pred.de).

Reading rule (locked before launch): the equal-parameter contrasts are the primary tests. A 4-head-vs-1-head effect is reported as a split effect only if both widths point the same way, the corpus interval excludes zero and the Holm-corrected p is below 0.05; if the two widths disagree the result is a width effect; if an interval spans zero the design is underpowered.
