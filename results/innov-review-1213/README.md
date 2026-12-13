# December 13 innovation experiment review

At a total projection width of 64, the single-head model scored higher than the four-head model at all three training seeds. Both models had 2,632,416 parameters. Subtracting single-head BLEU from four-head BLEU gave differences of -1.0524, -0.8319 and -0.2747 at seeds 11, 22 and 33, respectively. The mean difference was -0.7197 BLEU. See [paired scores](width64-paired-bleu.csv).

The descriptive 95% interval across training seeds was [-1.72, 0.28] BLEU. The paired sentence bootstrap interval reported in the artifact was [-1.11, -0.33] BLEU. The original analysis used bootstrap p-values. The updated analysis uses two-sided paired randomization tests for p-values and paired bootstrap resampling for confidence intervals. Holm correction was applied separately to the two primary BLEU comparisons and the seven secondary BLEU comparisons. The Holm-adjusted p-values for the primary comparisons were 0.0016 at width 64 and 0.5613 at width 128. See [PR #24](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/pull/24) for the script and full results.

## Data checks

The source artifact was `innov-results.zip` from commit `f8a34663`. Its SHA-256 matched the digest published by GitHub. The five configurations each ran for 3,000 steps at seeds 11, 22 and 33. All 15 configuration-seed combinations were unique. Head counts, projection widths and parameter counts matched the design. Validation ID and data manifest hashes matched the archived runs. The 12 rows in [t3f.csv](t3f.csv) and three rows in [innov-base.csv](innov-base.csv) matched the corresponding tables in the artifact. [Source workflow run](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/49084000196)

## Figures

- [Figure 1](figure1-head-count.png) fixes the per-head width at 16 and varies the head count. Blue points are the three F configurations plus the same-batch retrained base; the grey dashed line is the archived 42-run base (18.08, For the baseline configuration (`base`), the rerun BLEU score matched the archived score at each of the three training seeds (11, 22, and 33).). Every point is labelled with its total width and parameter count, because this curve changes both at once and therefore cannot isolate the effect of the head count on its own. [Plot data](figure1-head-count.csv)
- [Figure 2](figure2-single-head-width.png) keeps a single head and widens the projection. Blue points are the innovation batch, the green triangle is the archived `A_h1` (width 128), and the red open circle is `F_h4_dk16`, the four-head configuration with the same total width (64) and the same 2,632,416 parameters as `F_h1_dk64`; the annotation gives the paired difference of -0.72 BLEU (95% CI [-1.11, -0.33], Holm p = 0.002). Error bars in both figures are the sample standard deviation across seeds 11, 22 and 33. Captions for both figures are collected in [figures-caption.md](figures-caption.md). [Plot data](figure2-single-head-width.csv)

## Independent rerun

The [checklist](independent-rerun-checklist.csv) lists 14 configurations at three seeds each. The independent matrix has since completed (`ABCDE matrix` #4 on 2026-12-13), and the 42-row [runs.csv](../abcde/runs.csv) stored in this repository matches the values used in this review to six decimals - the three `base` seeds are 18.609958, 17.760984 and 17.874763 in both - so the measured drift is zero at the reported precision and the configuration ranking is unchanged (Spearman 1.000).

The width-128 comparison is no longer blocked: the archived per-sentence predictions give `A_h4` vs `A_h1` = +0.12 BLEU with a 95% interval of [-0.26, +0.54] and a Holm-adjusted p of 0.637, recorded in [paired_primary_abcde.csv](../innov/stats/paired_primary_abcde.csv). Figure 2 already carries the archived `A_h1` point next to the equal-parameter four-head configuration.
