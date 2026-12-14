# Transformer design at reduced scale

We revisited Tables 1–3 of [Attention Is All You Need](https://arxiv.org/pdf/1706.03762) using CPU benchmarks and English-to-German image captions from [Multi30k](https://aclanthology.org/W16-3210/). Our best configuration had **one encoder layer and one decoder layer**. It reached **22.08 validation BLEU** in the 42-run matrix and **22.04** in an independent retraining of all 42 models.

[English report (PDF)](results/abcde/report-en.pdf) · [Report source](results/abcde/report-en.md) · [Figure code and data](report-figures/README.md) · [中文报告](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/9349887c/results/abcde/report-v2.pdf) · [Release v2.2 (code and results)](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/releases/tag/v2.2)

**Scope.** This is a reduced-scale study of design choices. We did not train on WMT14, reproduce the paper’s headline translation scores or run its parsing experiments. Every project BLEU score below uses the same 1,014 validation sentences. The 1,000 test pairs remain reserved.

## Optimization and model improvements

[Section 8 of the report](results/abcde/report-en.md#8-additional-analyses-of-optimization-and-capacity) explains the optimizer, the controlled depth comparison and the design decision. With 3,000 updates and eight heads, reducing each stack from three layers to one raised validation BLEU by **4.00 points** and reduced the parameter count by **31.60%**. The rerun gained **3.96 points**. Mean training time fell from 363.89 to 108.43 seconds in the archive. Different jobs used separate CPU runners, so the timing difference is descriptive. The [plotting script](report-figures/plot_report.py) reproduces the paired gains in Figure 9.

## Results at a glance

| Experiment | Result | Evidence |
|---|---|---|
| Table 1. Layer complexity | At 1,024 tokens, global attention took 21.94 ms, recurrence 59.87 ms and convolution 2.45 ms. | [Measurements](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/table1/measurements.csv) |
| Table 2. Parameters and compute | Tying the reduced model’s weights saved 34.96% of parameters. The two timing studies did not establish a consistent speedup. | [Independent check](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/table2/independent-20261213/summary.md) |
| Table 3(A–E). Architecture | One layer per stack gained 4.00 BLEU over the three-layer base. Four heads led the fixed-width head sweep. | [42 records](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/abcde/runs.csv) · [Group tables](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/abcde/summary.md) |
| Independent reproduction | All 14 mean-score ranks matched. Predictions matched exactly in 24 of 42 pairs. | [Drift analysis](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/abcde/drift.md) |
| Extension F. Matched partitions | Four heads minus one gave −0.72 BLEU at width 64 and +0.11 at width 128. | [15 runs](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/innov/runs.csv) · [Final inference](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/paired-randomization-review/paired-results.csv) |

![Validation BLEU versus parameters for the depth and width comparisons](results/abcde/figures-en/capacity.png)

Each point is a mean over seeds 11, 22 and 33. Bars show one sample standard deviation. The wider three-layer model also changed feed-forward width, head width and the scheduled learning rate.

## Work completed on 12–14 December 2026

Dates use Macau time. The preceding two calendar days cover the expansion from the initial head-count study. The release and final documentation checks took place on 14 December.

### 12–13 December. Experiments and independent checks

- **Architecture and training.** The team added independent query/key and value widths, learned positions, configurable dropout and smoothing, a scaled Noam schedule, beam decoding, and separate experiment configurations. [Table 1 and Table 3 changes](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/pull/14) · [Table 2 changes](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/pull/12)
- **Matrix recovery.** ABCDE matrix #2 completed 42 training runs and produced six measurement artifacts in about 84 minutes. The final summary looked for metrics at the repository root while downloads were under `downloaded/`. [The path fix](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/commit/33c7f92) and a separate merge workflow recovered the original measurements. Recovery added zero training runs.
- **Workflow checks.** [PR #21](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/pull/21) isolated work directories by run and attempt. It added 25 regression tests covering incomplete groups, duplicate seeds, mismatched source IDs, altered metrics, incorrect validation order, decoder settings, and missing timing files. The checks run before long jobs. [Test cases](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/tests/test_abcde_summary.py)
- **Independent reproduction.** A fresh workflow repeated all 42 models and the layer benchmark. The review paired configuration and seed, checked manifest, validation and batch order, and rescored the 84 archived and rerun prediction sets. [PR #23](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/pull/23) · [Per-run comparison](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/abcde/independent-20261213/paired-runs.csv)
- **Cost audit.** [PR #22](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/pull/22) checked six parameter rows, two FLOP rows and 24 cost estimates, then measured five new pairs of tied and untied CPU runs.
- **Matched-head extension.** Four variants and an in-batch base ran at three seeds. The review checked all 15 records, parameter totals and corpus identifiers. [Implementation](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/pull/15) · [Tests](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/pull/16) · [Results](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/pull/17) · [Review](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/pull/18)

### 14 December. Statistical analysis and release

- [PR #24](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/pull/24) introduced sentence-level paired randomization and separate Holm corrections for two primary and seven secondary BLEU comparisons. The earlier [bootstrap analysis](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/tree/v2.2/results/innov/stats) is retained for history. Use the [final paired table](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/paired-randomization-review/paired-results.csv) for inference.
- [PR #26](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/pull/26) and [PR #27](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/pull/27) aligned the report, figure annotations, README, parameter counts and FLOP caveats. The original innovation plots show [head count at fixed head width](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/innov-review-1213/figure1-head-count.png) and [single-head width with a matched control](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/innov-review-1213/figure2-single-head-width.png). [Captions and data notes](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/innov-review-1213/figures-caption.md)
- [v2.2](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/tree/v2.2) points to `6f9b0927`. [The subsequent documentation changes through `9349887c`](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/compare/v2.2...9349887c) identify the width-128 source as independent matrix #4, correct the matched configuration count to eight and clarify that the two contrasts do not test an interaction. The experiment code and result CSVs are unchanged by these documentation revisions. This revision adds the English report, its figures and the figure-reproduction scripts. [v2.1](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/releases/tag/v2.1) preserves the earlier report.

### Run provenance

| Workflow | Revision | Contribution |
|---|---|---|
| [Transformer reproduction #3](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/46258735586) | [36132835](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/commit/36132835) | Earlier 12 models, 500 updates each |
| [ABCDE matrix #2](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/49011097150) | [1d4c70a0](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/commit/1d4c70a0069b733abb018b070b8b3af0b969bf37) | Original Table 1 timings and 42 models |
| [ABCDE merge #4](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/49110724788) | [2629be00](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/commit/2629be0023c006dcbdb6b297ff1a22434d08c56c) | Recovered outputs from matrix #2 |
| [ABCDE matrix #4](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/49110840470) | [2629be00](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/commit/2629be0023c006dcbdb6b297ff1a22434d08c56c) | Fresh Table 1 timings, 42 retrainings and width-128 predictions |
| [Innovation #2](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/49084000196) | [f8a34663](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/commit/f8a34663e909e2032005d697c72465308c39696a) | 15 models including three newly trained base controls |

The expanded work accounts for **99 model trainings** (42 + 42 + 15). The independent batch repeats the same seeds. It checks repeatability and does not double the number of independent training seeds. For the original 42-run matrix, archive training timers sum to 3.99 hours and decoding timers to 0.50 hours. The 84-minute workflow ran jobs concurrently.

## Experiment design

The [frozen package](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/week4/data-check.md) uses Task 1 revision `2cc0f2d`. Filtering removed one source overlap with held-out data and three duplicate pairs from 29,000 rows. We sampled 5,000 pairs with seed 11 and fitted a shared 4,000-piece SentencePiece BPE model. The smaller study used a fixed 2,500-pair subset in parent order with that same tokenizer.

| Setting | Weeks 2–5 | Expanded baseline |
|---|---|---|
| Encoder and decoder layers | 1 each | 3 each |
| Model / feed-forward width | 128 / 256 | 128 / 512 |
| Heads | 1 or 8 | 8, with 16 features per head |
| Parameters | 1,871,776 | 2,929,056 |
| Updates, batch | 500, 16 pairs | 3,000, 16 pairs |
| Adam β values, ε | 0.9 / 0.999, 10⁻⁸ | 0.9 / 0.98, 10⁻⁹ |
| Learning rate | Fixed 0.001 | Noam × 0.25, 400 warmup steps, peak ≈0.001105 |
| Dropout / label smoothing | 0.1 / 0 | 0.1 / 0.1 |
| Decoding | Greedy | Beam 4, length exponent 0.6 |
| Common settings | Pre-normalization, untied weights, gradient norm cap 1, 128 new tokens maximum | Same |

We evaluate unsmoothed token negative log-likelihood (NLL, lower is better) and corpus BLEU (higher is better). SacreBLEU signature is `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`. The reported differences use unrounded scores before display. [Model](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/week2/model_variants.py) · [Training](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/week2/train.py) · [Decoding](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/week2/decode.py) · [Evaluation](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/week2/evaluate.py)

### Table 1. Complexity and timing

We measured forward and backward time with width 128, batch one, four CPU threads, five warmups and 20 repetitions at each of seven lengths from 16 to 1,024. The convolution uses kernel 3. Local attention uses 16-query blocks with adjacent blocks as context. For consistent retests we refitted the last **three** lengths (256, 512, 1,024) on log axes. The archived script’s four-length fit also includes 128.

| Layer | Token-mixing work | Archive slope | Windows change | Actions #4 change |
|---|---|---:|---:|---:|
| Global attention | O(n²d) | 1.594 | −17.2% | +1.9% |
| Recurrent | O(nd²) | 0.923 | +2.2% | −1.2% |
| Convolution | O(knd²) | 0.555 | ≈0.0% | +10.7% |
| Local attention | O(rnd) | 1.030 | +2.4% | −6.5% |

Only [Windows global attention](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/table1/second-measurement/README.md) exceeded the 15% slope tolerance. Windows had 19 of 28 times within 30% of the archive. All four [Actions retest slopes](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/abcde/independent-20261213/table1-timings.csv) passed. Projection cost, parallelism and overhead affect elapsed time. The attention score matrix still grows quadratically.

### Table 2. Parameters and cost

| Model | Tied parameters | Untied parameters | Estimated GFLOPs per step |
|---|---:|---:|---:|
| Base | 63,121,544 | 101,009,544 | 195.299 |
| Big | 214,286,472 | 290,062,472 | 661.182 |
| Reduced | 1,905,056 | 2,929,056 | 6.027 |

Sharing removes two vocabulary matrices, saving 2 × 4,000 × 128 = 1,024,000 parameters. Base and Big were counted on the PyTorch meta device. Only the reduced models were timed. With batch 16 and 32 tokens per side, both reduced variants require the same major matrix products. Estimated FLOPs exclude optimizer updates. CPU times cannot be converted directly into P100 hours.

Five paired throughput changes averaged +2.15% in the archive (95% t interval −8.34% to +12.65%) and +0.78% in the two-thread retest (−1.90% to +3.46%). The latter measured 16,726 tied versus 16,600 untied tokens/s. [Counts](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/table2/params.csv) · [FLOPs](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/table2/flops.csv) · [Cost projections](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/table2/cost.csv) · [Retest](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/table2/independent-20261213/benchmark_repeats.csv)

### Table 3. All 14 configurations

| Group | Change from the three-layer baseline | Mean validation BLEU |
|---|---|---|
| Base | 8 heads, width 128, feed-forward width 512 | 18.08 |
| A | 1 / 4 / 16 heads | 18.90 / 19.01 / 16.68 |
| B | Query/key width 8 / 4 at 8 heads, value width 16 | 16.84 / 14.82 |
| C | 1 / 2 / 4 layers per stack | 22.08 / 20.23 / 16.56 |
| C | Model width 256 and feed-forward width 1,024 | 21.20 |
| D | Dropout 0 / 0.2 | 18.37 / 13.28 |
| D | Smoothing 0 | 17.53 |
| E | Learned positions | 18.25 |

Groups A and D plus base account for the **21 of 42** runs with 2,929,056 parameters. In A, increasing head count narrows each head. In B, narrowing queries and keys also reduces parameters. Depth hurt validation scores here, but the endpoints alone cannot diagnose overfitting. Disabling dropout raised BLEU by 0.29 while NLL worsened from 3.2453 to 3.6603. Removing smoothing cost 0.55 BLEU. Learned positions added 1.28M parameters for a 0.16-point gain. [Configurations](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/configs/abcde.json) · [Means, SDs and paired gains](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/abcde/summary.md)

The independent repeat preserved all 14 ranks (Spearman ρ = 1.000, acceptance ≥ 0.8). Base, A, D and E account for eight configurations with identical predictions at every seed. The 18 differences occurred in B and C. The largest single change was +0.593 BLEU for `C_w256` at seed 11. The largest mean change was +0.304 for `B_dk4`, within the one-point tolerance. [Configuration comparison](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/abcde/independent-20261213/configuration-comparison.csv)

### Extension F. Splitting the same projection

| Configuration | Heads × per-head width | Total width | Parameters | BLEU ± sample SD |
|---|---:|---:|---:|---:|
| `base` | 8 × 16 | 128 | 2,929,056 | 18.08 ± 0.46 |
| `F_h1_dk16` | 1 × 16 | 16 | 2,409,936 | 16.64 ± 1.48 |
| `F_h2_dk16` | 2 × 16 | 32 | 2,484,096 | 16.91 ± 2.51 |
| `F_h4_dk16` | 4 × 16 | 64 | 2,632,416 | 18.02 ± 0.32 |
| `F_h1_dk64` | 1 × 64 | 64 | 2,632,416 | 18.74 ± 0.51 |

The base matched the archive to six decimals at each seed. Only the final two rows form a matched pair at width 64. The width-128 comparison uses `A_h4` and `A_h1` from independent matrix #4. [Configuration](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/configs/innov.json) · [Parameter audit](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/innov/param_audit.csv) · [Independent review](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/innov-review-1213/README.md)

| Contrast | ΔBLEU | Sentence 95% CI | Descriptive seed 95% interval | Holm p |
|---|---:|---:|---:|---:|
| Width 64, four minus one | −0.72 | [−1.12, −0.30] | [−1.72, +0.28] | 0.0016 |
| Width 128, four minus one | +0.11 | [−0.26, +0.50] | [−2.80, +3.03] | 0.5613 |
| Secondary, single width 64 minus its base | +0.66 | [+0.22, +1.08] | [−1.04, +2.36] | 0.0046 |

![Four heads minus one, sentence and seed intervals at both widths](results/abcde/figures-en/intervals.png)

At width 64 the three differences were −1.05, −0.83 and −0.27. At width 128 they were +1.42, −0.85 and −0.24. The paired bootstrap resampled 1,014 IDs 1,000 times (seed 1213). Two-sided randomization used 9,999 sentence swaps of the full corpus (seed 1214), sharing each swap mask across seeds. Holm adjustment treated the two primary and seven secondary BLEU comparisons separately. The chrF changes of −0.70 and +0.10 are descriptive.

The sentence intervals condition on three fixed trained pairs. Training-seed intervals use mean ± 4.303 × SD / √3. The two individual width comparisons cannot establish an interaction. A direct difference-of-differences test would be needed. [Methods and all nine BLEU tests](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/tree/v2.2/results/paired-randomization-review)

## Reproduce the results

### Verify archived results without training

From the repository root, the following checks use the committed records. They do not require model checkpoints.

```bash
python3 scripts/check_report_gains.py results/week4/full
python3 -m unittest discover -s tests -p 'test_check_report_gains.py' -v
python3 -m unittest discover -s tests -p 'test_abcde_summary.py' -v
python3 -m experiments.table2_verify
```

The first command checks 12 archived metric files, six pairs and five CSVs. The next two suites cover three report checks and 25 matrix-summary regressions. The last command verifies the saved Table 2 tables and figures. Matrix and F `check` commands below require generated run directories.

### Redraw the report figures

Use the [plotting guide](report-figures/README.md) for figure names, source files and optional plots. The bundled CSVs and JSON support plotting without downloading predictions or training. Use a separate environment for these plotting dependencies.

```bash
python3 -m venv .venv-plots
source .venv-plots/bin/activate
python -m pip install -r report-figures/requirements.txt
python report-figures/plot_report.py --out figures --formats png pdf svg --extras
deactivate
```

The English report and `report-figures/` accompany this revision. To reproduce the original code exactly, use a separate clone of [v2.2](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/tree/v2.2). That tag predates these English files.

### Place the frozen data, and verify it

From a clean checkout, use Python 3.13 and the project’s [dependency pins](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/requirements-week2.txt). The experiment environment uses PyTorch 2.15.0, NumPy 2.5.4, SentencePiece 0.2.3 and SacreBLEU 2.6.0.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-week2.txt
python experiment_matrix.py restore
python -m week2.check_setup --full
python -m week2.data_pipeline --check --data-dir data/week2
python -m week2.model --check
python -m unittest discover -s tests -p 'test_week2*.py' -v
python -m unittest discover -s tests -p 'test_variants.py' -v
python -m unittest discover -s tests -p 'test_innov.py' -v
```

The restore command copies eight tracked files from `data/` into `data/week2/`. The setup check hashes the six entries listed in the manifest. Compare the printed manifest SHA-256 with the first value below. Rebuilding the tokenizer can change its bytes and invalidate the original evidence. The [Week 5 acceptance record](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/week4/week5-acceptance.md) documents the tracked-data exception.

<details>
<summary>Frozen package SHA-256 values</summary>

```text
b2d8da359415e5c094fb2ea7a96e63ef572d3550fca133bbe601f5908074e270  manifest.json
820d5b6dabd7ff3bd339558bbfe6f06f363c7ed98490305c603f732bc32f02db  audit.json
fe0bab93ed011fbc0f83e41282d9b210deab7d582b5d3c84871775b84360705f  train.jsonl
7b287e59544a7665fd18bbe22ed850f3420fa21212f34bfd34c0ba1dc89f18de  valid.jsonl
2b4027b0bff78527362a3d4fbd74a3c366314f9ed4b7adc14eb8be32f670f186  test.jsonl
2afa8fab7d32560607f267792125e0391680b13d0eb4f6440341db57fd08e1ad  tokenizer.model
3b1f6f1ec65db21fd16367ceec52ca6120f32cc87328e058922ace04bbb62ed6  tokenizer.vocab
bc01d1179b83616b1d2eb412d48581f9c117f66059694c581c02aa7313d87b61  tokenizer_input.txt
```

Validation ID digest for the expanded runs is `b517c42bb5b40909222ebec200df00a13c25590684cec2c4da6a7127d0497300`.
</details>

### Run new measurements

Use a fresh working copy for new measurements. The F and Table 2 scripts write into their own tracked results directories. Save the released CSVs separately before regenerating them.

| GitHub Actions workflow | Selection | Expected output |
|---|---|---|
| [ABCDE matrix](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/.github/workflows/abcde.yml) | `all`, `table1` or an A–E group | Full scope yields Table 1 and 42 models. Group A includes base. |
| [ABCDE merge](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/.github/workflows/abcde-merge.yml) | Original run ID and matching scope | Rebuild results from available artifacts without retraining |
| [Innovation (width-matched heads)](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/.github/workflows/innov.yml) | `checks` for smoke tests, `run` for measurement or `all` for both | Parameter audit, short runs, then three seed jobs with five models each |
| [Transformer reproduction](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/.github/workflows/reproduce-heads.yml) | Enable `include_extension` | Twelve 500-update models on both training pools |

For local execution, use the following commands after setup. `ABCDE_WORK_DIR` defaults to `abcde-work/` so that the A–E ledger and generated tables stay separate from archived results.

```bash
python table1_complexity.py --d 128 --ns 16,32,64,128,256,512,1024 --reps 20 --warmup 5 --threads 4 --out abcde-work/results/table1
python experiment_matrix.py run --exp all
python experiment_matrix.py merge --scope all
python experiment_matrix.py check --scope all

python innov_matrix.py audit
python innov_matrix.py run --seeds 11,22,33
python innov_matrix.py merge
python innov_matrix.py check
```

To rerun the size and cost checks separately, use the following module order. Timing measurements depend on the host. The synthetic workload does not train the full paper models.

```bash
python -m pip install matplotlib
python -m experiments.table2_params
python -m experiments.table2_flops
python -m experiments.table2_cost
python -m experiments.table2_benchmark_repeat
python -m experiments.table2_plot
python -m experiments.table2_verify
```

### Recompute paired statistics from predictions

The published result table is sufficient to redraw the confidence intervals. Recomputing them requires the actual aligned predictions, references, IDs and metrics for 27 models. If available, extract `innov-s11`, `innov-s22` and `innov-s33` from Innovation #2 into a common `runs/innov/` tree. Extract `abcde-A` from **matrix #4** into `runs/abcde/`. Keep each batch’s base in its own tree. Each configuration’s `eval/` directory must contain `metrics.json`, `valid.ids.txt`, `valid.ref.de` and `valid.pred.de`.

```bash
python results/paired-randomization-review/paired_randomization.py --innov runs/innov --abcde runs/abcde --out paired-recheck.csv
```

Compare the new output with [paired-results.csv](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/paired-randomization-review/paired-results.csv). If the original workflow artifacts expire, use fresh runs and identify them as a new reproduction. The older `paired_stats.py` outputs use a different analysis.

## Weeks 1–5 and the original claim

The [original README](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/README.md) retains the full setup instructions, responsibilities, sample commands and directory layouts. [v1.0](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/releases/tag/v1.0) is the historical head-count study.

| Stage | Work and findings |
|---|---|
| Week 1 | Built a 22-pair practice set, masks, vocabulary, model checks and two 200-update demos. The team recorded a 45-second workflow. The practice examples also served as training data. [Workflow](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/.github/workflows/week1-check.yml) |
| Week 2 | Completed 21 tests, short trials and a 500-update pilot. Seed 11 yielded 5.63 versus 6.40 BLEU and 4.1199 versus 4.0628 NLL for one versus eight heads. [Data](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/docs/week2_data.md) · [Model](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/docs/week2_model.md) · [Results](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/docs/week2_results.md) |
| Week 3 | Audited one detail in each of the first ten pilot translations. One head preserved 0/10 and eight heads preserved 1/10. This selected sample cannot estimate a general error rate. [Annotations](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/week3/week3_progress.md) |
| Week 4 | Extended the 5,000-pair study to three seeds, then trained both sizes in one run. The twelve models used the same tokenizer, 500 updates, and greedy decoding. [Run 3](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/week4/summary.md) · [Audit](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/week4/integration-check.md) |
| Week 5 | Repeated all twelve models on Linux x86-64 after the original Apple M1 run. Eight heads won all six comparisons again. Scores shifted by up to 0.83 BLEU. [Rerun](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/week4/reproduction-log.md) · [Prediction review](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/week4/t2-week5-review.md) |

### Verify the Week 4 report

| Eight minus one, BLEU | 5,000 pairs | 2,500 pairs | Smaller minus larger gain |
|---|---:|---:|---:|
| Run 3 | +1.56 ± 0.76 | +0.97 ± 0.76 | −0.60 |
| Independent rerun | +0.87 ± 0.73 | +1.25 ± 0.99 | +0.38 |

The direction of the smaller-pool effect remains unresolved. The fixed 500-update budget gave each example roughly twice as much exposure in the smaller pool. In the expanded 3,000-step comparison, eight minus one averaged **−0.81**. Depth, feed-forward width, optimization, regularization and decoding changed together. We cannot attribute the reversal to any single change.

[Historical report](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/week4/report.pdf) · [Paired scores](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/week4/full/paired.csv) · [Verifier](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/scripts/check_report_gains.py)

## Original code and license

The project adapts selected model and batch definitions from Harvard NLP’s [Annotated Transformer](https://github.com/harvardnlp/annotated-transformer/commit/debc9fd747bb2123160a98046ad1c2d4da44a567) in [starter_core.py](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/starter_core.py). The upstream revision is `debc9fd747bb2123160a98046ad1c2d4da44a567`. See the [starting-code record](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/docs/starting_code.md) and the [MIT license notice](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/LICENSE-upstream.txt).

The original division of work assigned data preparation to 黄天恩, model construction and decoding to 田锐, and training, evaluation and integration to 赵晟凯. The expanded work is documented through the pull requests, workflows and results linked above.
