# December 13 innovation experiment review

At a total projection width of 64, the single-head model scored higher than the four-head model at all three training seeds. Both models had 2,632,416 parameters. Subtracting single-head BLEU from four-head BLEU gave differences of -1.0524, -0.8319 and -0.2747 at seeds 11, 22 and 33, respectively. The mean difference was -0.7197 BLEU. See [paired scores](width64-paired-bleu.csv).

In the final paired randomization analysis, the width-64 corpus BLEU difference (four heads minus one) is −0.72. Its paired sentence bootstrap 95% interval is [−1.12, −0.30]; the Holm-adjusted randomization p is 0.0016. The descriptive interval across three training seeds [−1.72, +0.28] includes zero. The two primary BLEU contrasts share one Holm family; the seven secondary BLEU contrasts are corrected separately. See the [final analysis](../paired-randomization-review/README.md) and report §§5.6 and 7.

## Data checks

The source artifact was `innov-results.zip` from commit `f8a34663`. Its SHA-256 matched the digest published by GitHub. The five configurations each ran for 3,000 steps at seeds 11, 22 and 33. All 15 configuration-seed combinations were unique. Head counts, projection widths and parameter counts matched the design. Validation ID and data manifest hashes matched the archived runs. The 12 rows in [t3f.csv](t3f.csv) and three rows in [innov-base.csv](innov-base.csv) matched the corresponding tables in the artifact. [Source workflow run](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/49084000196)

## Figures

- [Figure 1](figure1-head-count.png) fixes the per-head width at 16 and varies the head count. Blue points are the three F configurations plus the same-batch retrained base; the grey dashed line is the archived 42-run base (18.08, reproduced to six decimals by the retrain). Every point is labelled with its total width and parameter count, because this curve changes both at once and therefore cannot isolate the effect of the head count on its own. [Plot data](figure1-head-count.csv)
- [Figure 2](figure2-single-head-width.png) keeps a single head and widens the projection. Blue points are the innovation batch, the green triangle is the archived `A_h1` (width 128), and the red open circle is `F_h4_dk16`, the four-head configuration with the same total width (64) and the same 2,632,416 parameters as `F_h1_dk64`; the annotation gives the paired difference of -0.72 BLEU (corpus 95% CI [−1.12, −0.30], Holm-adjusted randomization p = 0.0016). Error bars in both figures are the sample standard deviation across seeds 11, 22 and 33. Captions for both figures are collected in [figures-caption.md](figures-caption.md). [Plot data](figure2-single-head-width.csv)

## Independent rerun

The [checklist](independent-rerun-checklist.csv) lists 14 configurations at three seeds each. The independent matrix has since completed (`ABCDE matrix` #4 on 2026-12-13), and the 42-row [runs.csv](../abcde/runs.csv) stored in this repository matches the values used in this review to six decimals at the `base` configuration - the three seeds are 18.609958, 17.760984 and 17.874763 in both. Across the full 42 pairs, 24 predictions are identical and 18 differ, all in groups B and C, with a single-run maximum of 0.593 BLEU and a largest configuration-mean shift of 0.304 BLEU. The configuration ranking is unchanged (Spearman 1.000); per-run drift is not zero. See [drift.md](../abcde/drift.md).

For width 128, the independent ABCDE #4 predictions give `A_h4` vs `A_h1` = +0.11 BLEU (corpus 95% paired bootstrap interval [−0.26, +0.50], Holm-adjusted randomization p = 0.5613). See the [final paired results](../paired-randomization-review/paired-results.csv). Figure 2 keeps the archived `A_h1` point for visual context; its scores match the independent `A_h1` run for each seed. The within-width tests do not directly test a head-count-by-width interaction.
