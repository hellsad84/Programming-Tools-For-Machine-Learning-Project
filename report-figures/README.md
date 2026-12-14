# Reproduce the Transformer figures

The script redraws the nine report analyses and six additional plots in black and white. Some layouts and annotations differ from the revised English PDF; the matching PDF figure images are preserved in [the report’s figure folder](../results/abcde/figures-en/). The included inputs are sufficient to draw the figures offline once Python and the two libraries are installed. No model training, GPU, repository checkout or access token is required.

## Run

Use Python 3.13 in this directory. The requirements pin the versions used for the supplied figures.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python plot_report.py --out figures --formats png pdf svg --extras
```

In Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. For the nine report PNGs alone, run `python plot_report.py`. All input paths resolve relative to the script. Output paths resolve relative to the current directory. Use a new output directory to retain older exports.

PNG files use 260 dpi. PDF keeps vector lines and embedded fonts. SVG keeps text editable. Line styles, shapes and fill distinguish series in grayscale. To change a plot, edit its function below. To change the typography across all figures, edit `style()`.

## Figure index

| Figure | Python function | Source in data/ | Interpretation |
|---|---|---|---|
| 1 | `schedule()` | abcde.json | Noam rates for widths 128 and 256, calculated from the settings |
| 2 | `paired_heads()` | early-gains.csv, early-rerun.csv, matrix.csv | Eight heads minus one per seed on 5,000 pairs |
| 3 | `latency()` | latency.csv | Seven measured sequence lengths, logarithmic axes |
| 4 | `tying()` | archive.csv, retest.csv | Five paired percentage changes in tokens/s per study and 95% t intervals |
| 5 | `heads()` | matrix.csv | Groups A and B, means ± sample SD |
| 6 | `capacity()` | matrix.csv | Depth and width, means ± sample SD |
| 7 | `partition()` | innovation.csv | Variable total width and the matched width-64 pair |
| 8 | `intervals()` | statistics.csv | Paired sentence and training-seed intervals, four heads minus one |
| 9 | `depth_gains()` | paired-runs.csv, matrix.csv | One layer minus three, separately by seed and batch |
| Supplement | `early_study()` | early-runs.csv | Week 4 pairs at both training sizes |
| Supplement | `single_width()` | matrix.csv, innovation.csv | Single-head widths 16, 64 and 128, plus four heads at width 64 |
| Supplement | `cost_chart()` | parameters.csv, cost.csv, archive.csv, retest.csv | Four plots of parameter counts, savings, GFLOPs and throughput |

## Data sources

The inputs come from [release v2.2](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/tree/v2.2). The supplemental plots redraw the underlying data in the report style. They do not require the earlier images.

| Local input | Release path |
|---|---|
| abcde.json | configs/abcde.json |
| matrix.csv, innovation.csv | results/abcde/runs.csv, results/innov/runs.csv |
| paired-runs.csv | results/abcde/independent-20261213/paired-runs.csv |
| statistics.csv | results/paired-randomization-review/paired-results.csv |
| early-gains.csv, early-runs.csv | results/week4/full/paired.csv, results/week4/full/runs.csv |
| early-rerun.csv | Six gains transcribed to four decimals from the [rerun log](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/week4/reproduction-log.md#paired-gains) |
| latency.csv | results/table1/measurements.csv |
| archive.csv, retest.csv | results/table2/benchmark_repeats.csv, results/table2/independent-20261213/benchmark_repeats.csv |
| parameters.csv, cost.csv | results/table2/params.csv, results/table2/cost.csv |

Figure 8 uses the final published intervals. The script checks both point estimates against the three paired gains. The width-128 inference used independent ABCDE #4, whose A scores match the archive. To rerun the bootstrap and randomization tests themselves, use the [original analysis script and prediction-artifact instructions](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/tree/v2.2/results/paired-randomization-review).
