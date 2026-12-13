# December 13 innovation experiment review

At a total projection width of 64, the single-head model scored higher than the four-head model at all three training seeds. Both models had 2,632,416 parameters. Subtracting single-head BLEU from four-head BLEU gave differences of -1.0524, -0.8319 and -0.2747 at seeds 11, 22 and 33, respectively. The mean difference was -0.7197 BLEU. See [paired scores](width64-paired-bleu.csv).

The descriptive 95% interval across training seeds was [-1.72, 0.28] BLEU. The paired sentence bootstrap interval reported in the artifact was [-1.11, -0.33] BLEU. The script uses bootstrap p-values. Reconcile the test with the planned paired randomization test before drawing an inference in the final report.

## Data checks

The source artifact was `innov-results.zip` from commit `f8a34663`. Its SHA-256 matched the digest published by GitHub. The five configurations each ran for 3,000 steps at seeds 11, 22 and 33. All 15 configuration-seed combinations were unique. Head counts, projection widths and parameter counts matched the design. Validation ID and data manifest hashes matched the archived runs. The 12 rows in [t3f.csv](t3f.csv) and three rows in [innov-base.csv](innov-base.csv) matched the corresponding tables in the artifact. [Source workflow run](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/49084000196)

## Figures

- [Figure 1](figure1-head-count.png) compares head counts at a fixed per-head width of 16. All points come from the innovation run. [Plot data](figure1-head-count.csv)
- [Figure 2](figure2-single-head-width.png) compares widths for one head. The brown square at width 128 comes from the archived A_h1 configuration. Error bars in both figures show the sample standard deviation across the three training seeds. [Plot data](figure2-single-head-width.csv)

## Independent rerun

The [checklist](independent-rerun-checklist.csv) lists 14 configurations at three seeds each. The independent-rerun BLEU column is blank pending receipt of the run record, commit SHA, runs.csv and per-run metrics. The width-128 comparison also requires aligned predictions, references and sentence IDs for A_h4 and A_h1. Once the rerun arrives, calculate the changes in mean BLEU and configuration rankings and update Figure 2.
