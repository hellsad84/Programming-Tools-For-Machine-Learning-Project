# December 13 innovation experiment review

At a total projection width of 64, the single-head model scored higher than the four-head model at all three training seeds. Both models had 2,632,416 parameters. Subtracting single-head BLEU from four-head BLEU gave differences of -1.0524, -0.8319 and -0.2747 at seeds 11, 22 and 33, respectively. The mean difference was -0.7197 BLEU. See [paired scores](width64-paired-bleu.csv).

The descriptive 95% interval across training seeds was [-1.72, 0.28] BLEU. The paired sentence bootstrap interval reported in the artifact was [-1.11, -0.33] BLEU. The original analysis used bootstrap p-values. The updated analysis uses two-sided paired randomization tests for p-values and paired bootstrap resampling for confidence intervals. Holm correction was applied separately to the two primary BLEU comparisons and the seven secondary BLEU comparisons. The Holm-adjusted p-values for the primary comparisons were 0.0016 at width 64 and 0.5613 at width 128. See [PR #24](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/pull/24) for the script and full results.

## Data checks

The source artifact was `innov-results.zip` from commit `f8a34663`. Its SHA-256 matched the digest published by GitHub. The five configurations each ran for 3,000 steps at seeds 11, 22 and 33. All 15 configuration-seed combinations were unique. Head counts, projection widths and parameter counts matched the design. Validation ID and data manifest hashes matched the archived runs. The 12 rows in [t3f.csv](t3f.csv) and three rows in [innov-base.csv](innov-base.csv) matched the corresponding tables in the artifact. [Source workflow run](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/49084000196)

## Figures

- [Figure 1](figure1-head-count.png) fixes the per-head width at 16 and varies the head count. Blue points are the three F configurations plus the same-batch retrained base; the grey dashed line shows the archived baseline mean of 18.08 BLEU. The baseline rerun matched the archived BLEU score at each seed (11, 22, and 33). Every point is labelled with its total width and parameter count, because this curve changes both at once and therefore cannot isolate the effect of the head count on its own. [Plot data](figure1-head-count.csv)
- [Figure 2](figure2-single-head-width.png) keeps a single head and widens the projection. Blue points are the innovation batch, the green triangle is the archived `A_h1` (width 128), and the red open circle is `F_h4_dk16`, the four-head configuration with the same total width (64) and the same 2,632,416 parameters as `F_h1_dk64`; the annotation gives the paired difference of -0.72 BLEU (95% CI [-1.11, -0.33], Holm p = 0.002). These are the original figure annotations. The updated width-64 result was −0.72 BLEU (95% CI [−1.12, −0.30], Holm-adjusted p = 0.0016). Error bars in both figures are the sample standard deviation across seeds 11, 22 and 33. Captions for both figures are collected in [figures-caption.md](figures-caption.md). [Plot data](figure2-single-head-width.csv)

## Independent rerun

The [checklist](independent-rerun-checklist.csv) lists 14 configurations at three seeds each. The independent rerun covered all 42 pairs. Predictions and BLEU scores matched exactly in 24 pairs, including all three baseline seeds. The other 18 pairs were in groups B and C. The ranking was unchanged (Spearman’s ρ = 1.000), and the largest shift in mean BLEU across configurations was +0.304.

In independent ABCDE Run #4, four heads scored 0.11 BLEU higher than one head at width 128 (95% CI [−0.26, +0.50], Holm-adjusted p = 0.5613). Figure 2 already carries the archived `A_h1` point next to the equal-parameter four-head configuration.
