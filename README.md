# Attention Is All You Need — Weeks 1–5 Progress

**Final submission:** [Revised English report (PDF)](results/abcde/report-en.pdf) | [Report source](results/abcde/report-en.md) · [Figure code and data](report-figures/README.md) · [Independent rerun](results/abcde/drift.md) · [Final paired statistics](results/paired-randomization-review/README.md).

本项目在缩小规模下复现 Table 1（复杂度）、Table 2（参数量与计算成本）和 Table 3(A–E)（设计消融），并补做同宽、同参的头数切分对照。GitHub [release `v2.2`](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/releases/tag/v2.2) 是实验数据和代码的证据快照，不含此英文终稿，[v2.1](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/releases/tag/v2.1) 为历史快照；英文终稿以上方链接为准；[较早的中文报告](results/abcde/report-v2.pdf)保留供查阅。最近三天（12–14 日）的具体新增内容见文末「最近三天新增」一节。

### Regenerate the report figures

From the repository root, use Python 3.13 in a separate virtual environment:

```bash
python -m pip install -r report-figures/requirements.txt
python report-figures/plot_report.py --out figures --formats png
```

This redraws the underlying plots from the bundled inputs without retraining. The final PDF uses revised layouts for some figures; see the matching PNGs in `results/abcde/figures-en/`.

**Weeks 1–5（历史记录，见 [release `v1.0`](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/releases/tag/v1.0)）：** The reduced-scale Table 3(A) experiment is complete. Eight heads scored higher than one head at all three seeds on both Multi30k training sets. The mean validation BLEU gain was +1.56 on 5,000 pairs and +0.97 on 2,500 pairs. [Full GitHub Actions run](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/46258735586) · [Result verification](results/week4/integration-check.md).

## Project purpose

Our project is based on [Attention Is All You Need (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762). We compare one attention head with eight attention heads in a small English-to-German Transformer, inspired by Table 3(A).

For Week 1, our goal was to set up the repository and get a small practice example working from data preparation to German prediction output.

For Week 2, our goal was to use a real translation dataset, prepare separate training and evaluation data, and run a fair comparison with the same data and training budget.

For Week 3, our goal was to review ten saved validation translations and check whether the one-head and eight-head models each preserved one selected detail from the English source in their German translations.

## What we completed in Week 1

- Set up the GitHub repository and divided the main coding tasks between three teammates.
- Added 22 hand-written English–German sentence pairs.
- Prepared the vocabulary, token IDs, padding and attention masks.
- Built and checked models with one and eight attention heads.
- Checked that each model can complete a training update.
- Added a demo that trains for 200 updates and prints predictions for all 22 pairs.
- Ran the practice successfully through GitHub Actions.

**Latest successful Week 1 workflow runtime: 45 seconds**, as recorded by the team. This is the workflow runtime, not the time for one sentence or one model. Future runs may take a different amount of time.

At the end of Week 1, this was a small training exercise. We had not yet used WMT14, evaluated unseen sentences or reproduced the paper's BLEU results. A successful workflow also does not automatically mean all 22 translations are correct.

## Week 1 files and team responsibilities

This table lists the files added or adapted for the Week 1 practice.

| File | Week 1 purpose or change | Responsibility |
| --- | --- | --- |
| `data_pipeline.py` | Added the 22 pairs, vocabulary, padded batches and data checks | 黄天恩 |
| `model.py` | Added a small model wrapper and checks for one/eight heads | 田锐 |
| `train.py` | Added a one-update training check and loss output | 赵晟凯 |
| `translation_demo.py` | Added repeated training and readable German predictions | Shared integration |
| `starter_core.py` | Extracted selected Transformer and batch definitions from the credited upstream code | Shared dependency |
| `.github/workflows/week1-check.yml` | Adapted a workflow template to install dependencies and run our scripts | Shared workflow |
| `README.md` | Documents progress and instructions | Documentation |
| `docs/starting_code.md` | Records the upstream source, commit and license | Documentation |
| `docs/starting-code.md` | Additional file currently containing a model-code example | Documentation |
| `.gitignore` | Excludes datasets, checkpoints and `.env` | Repository setup |
| `LICENSE-upstream.txt` | Preserves the original MIT license notice | Attribution |

The source record is `docs/starting_code.md` with an underscore; the similarly named file with a hyphen is separate.

## How to run the Week 1 practice

GitHub Actions sets up the environment automatically. No local installation or dataset download is needed for this method.

1. Open this repository and click **Actions**.
2. Select **Week 1 practice check**.
3. Click **Run workflow**, select `main`, then confirm **Run workflow**.
4. Open the new run and click the **practice** job.
5. Expand the steps to read their outputs.

After editing the code, start a new workflow run so it uses the updated files.

The Week 1 workflow uses **Python 3.13, PyTorch 2.5.1 (CPU), and NumPy 2.1.3** on an Ubuntu runner. It installs the dependencies with:

```bash
python -m pip install numpy==2.1.3
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
```

It then runs these commands from the repository's main folder:

```bash
python data_pipeline.py
python model.py
python train.py 1 11
python train.py 8 11
python translation_demo.py 1
python translation_demo.py 8
```

For `train.py`, the arguments are the head count and random seed. For `translation_demo.py`, the argument is the head count; the script uses seed 11 and 200 training updates. Each command starts a fresh model.

## What the Week 1 output shows

| Step | Expected output |
| --- | --- |
| Data preparation | 22 pairs, vocabulary size 83, source shape `(22, 6)`, and the reference pairs |
| Model checks | One-head and eight-head models both produce shape `(22, 5, 128)` |
| One-update training | Environment versions, loss and confirmation through checks that weights changed |
| Translation demos | Training losses, all 22 English sentences with German references and predictions, and an exact-match count |

To see the generated translations, expand **Show German predictions with one attention head** or **Show German predictions with eight attention heads** in the workflow logs.

Each prediction is printed alongside its English input and German reference. The final line has this format:

```text
Training-set exact matches: X/22
```

`X` is the number of predictions that exactly match the reference. These are the same sentences used for training, so this count checks learning of the practice examples. It does not measure translation of new sentences. The exact counts have not yet been recorded in this README.

Week 1 outputs are available in the Actions logs. The Week 1 scripts do not save trained models.

## What we completed in Week 2

- Used a real English–German translation dataset: Multi30k Task 1.
- Prepared 5,000 training pairs, 1,014 validation pairs and 1,000 reserved test pairs.
- Used one shared SentencePiece BPE tokenizer with a vocabulary of 4,000.
- Implemented data loading, model construction, greedy decoding, training and evaluation.
- Passed all 21 Week 2 tests before the measured experiments.
- Completed short trials for both head counts.
- Trained both models for 500 updates using the same data and settings.
- Evaluated both models on all 1,014 validation sentences.
- Saved checkpoints, training logs, predictions and measured results.

The test split remains reserved. These experiments use validation results.

### Week 2 responsibilities

| Teammate | Work completed |
| --- | --- |
| Teammate 1 | Data preparation, tokenizer, batching, data tests and data report |
| Teammate 2 | Model construction, decoding, model tests and model report |
| Teammate 3 / admin | Integration checks, training, evaluation, comparison summary, results report and README |

Each teammate owned their component. Peer review is planned for later weeks.

## Week 2 experiment settings

Both models used the same configuration except for the number of attention heads.

| Setting | Value |
| --- | --- |
| Translation direction | English to German |
| Dataset | Multi30k Task 1 |
| Training pairs | 5,000 |
| Validation pairs | 1,014 |
| Reserved test pairs | 1,000 |
| Tokenizer | Shared SentencePiece BPE |
| Vocabulary size | 4,000 |
| Encoder / decoder layers | 1 / 1 |
| Model width | 128 |
| Feed-forward width | 256 |
| Dropout | 0.1 |
| Attention heads | 1 or 8 |
| Parameters per model | 1,871,776 |
| Training updates | 500 |
| Batch size | 16 |
| Random seed | 11 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Device | CPU |
| CPU threads | 4 |
| Decoding | Greedy, at most 128 new tokens |

The recorded Week 2 environment used Python 3.13.15 and PyTorch 2.15.0 on macOS ARM64. The installed package versions are recorded in `requirements-week2.txt`.

Both runs processed 7,992 training examples, including repeated examples, and 138,671 non-padding target tokens. Data fingerprints, batch order and the remaining configuration settings matched.

## Week 2 measured results

| Heads | Updates | Validation NLL | BLEU | Training seconds | Decoding seconds |
| --- | --- | --- | --- | --- | --- |
| 1 | 500 | 4.1199 | 5.63 | 10.70 | 3.84 |
| 8 | 500 | 4.0628 | 6.40 | 12.38 | 14.59 |

Both evaluations used all **1,014 validation sentences**.

- Higher BLEU is better.
- Lower validation NLL is better.
- Eight heads scored **0.77 BLEU points higher** in this run.
- Eight heads also achieved slightly lower validation loss.

Training time covers batch retrieval and training updates. It excludes setup, checkpoint saving and evaluation. Decoding time covers translation generation, not the entire evaluation command. These values are not total terminal-command runtimes.

SacreBLEU signature:

```text
nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0
```

### Interpretation and limitations

Both models learned during training, but translation quality remains weak. The inspected predictions sometimes change actions or objects and repeat generic sentence patterns.

For example, the source sentence about a man sleeping in a green room on a couch was translated into sentences about a man playing or sitting on a table. Producing German-looking text does not mean the source meaning is preserved.

The eight-head model performed better on the aggregate metrics in this experiment. However, this comparison uses only one seed, a small dataset, a small model and 500 updates. It does not establish that eight heads always perform better.

This is a CPU pilot inspired by the paper. It does not reproduce the paper's WMT14 experiment or BLEU results.

### Detailed reports

- [Data preparation report](docs/week2_data.md)
- [Model and decoder report](docs/week2_model.md)
- [Full results, ten translation examples and limitations](docs/week2_results.md)
- [Measured comparison summary](results/week2/summary.md)

## How to run the Week 2 experiment

Run the commands from the repository root, where `starter_core.py`, `configs/` and `week2/` are located.

### 1. Prepare the environment

On macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-week2.txt
```

For later terminal sessions, activate the existing environment:

```bash
source .venv/bin/activate
```

### 2. Place the prepared dataset

Place the complete frozen data package under:

```text
data/week2/
```

The folder should contain:

```text
data/week2/
├── manifest.json
├── audit.json
├── train.jsonl
├── valid.jsonl
├── test.jsonl
├── tokenizer.model
├── tokenizer.vocab
└── tokenizer_input.txt
```

Keep every file listed in the manifest. Both head counts must use the same dataset and tokenizer.

#### Place the frozen data, and verify it

`data/week2/` is generated, not committed: `.gitignore` excludes `data/`. Build it once per clone by placing the tracked frozen package, which is byte-identical to the package the measured run used:

```bash
mkdir -p data/week2 && cp data/manifest.json data/audit.json data/train.jsonl data/valid.jsonl data/test.jsonl data/tokenizer.model data/tokenizer.vocab data/tokenizer_input.txt data/week2/
```

Every file in `data/` is the archived package, so the copy needs no network. `python -m week2.check_setup --full` then re-hashes all six recorded files against `data/week2/manifest.json`.

Expected SHA-256:

| File | SHA-256 |
| --- | --- |
| `manifest.json` | `b2d8da359415e5c094fb2ea7a96e63ef572d3550fca133bbe601f5908074e270` |
| `train.jsonl` | `fe0bab93ed011fbc0f83e41282d9b210deab7d582b5d3c84871775b84360705f` |
| `valid.jsonl` | `7b287e59544a7665fd18bbe22ed850f3420fa21212f34bfd34c0ba1dc89f18de` |
| `test.jsonl` | `2b4027b0bff78527362a3d4fbd74a3c366314f9ed4b7adc14eb8be32f670f186` |
| `tokenizer.model` | `2afa8fab7d32560607f267792125e0391680b13d0eb4f6440341db57fd08e1ad` |
| `tokenizer.vocab` | `3b1f6f1ec65db21fd16367ceec52ca6120f32cc87328e058922ace04bbb62ed6` |
| `audit.json` | `820d5b6dabd7ff3bd339558bbfe6f06f363c7ed98490305c603f732bc32f02db` |

`manifest.json` is the gate. `reproduce_heads.py` re-hashes it at the start of every command and aborts with `Different baseline manifest` unless it is exactly the value above, so a wrong or partial data folder is caught before any training starts.

#### Why not rebuild it with `prepare_data`?

`python -m week2.prepare_data --config configs/week2_data.json` does regenerate the package from the pinned revision, and it is the right command for producing a *new* package. It is not a byte-for-byte reproduction of this one: it re-trains the SentencePiece model, the tokenizer bytes depend on the SentencePiece build, and a rebuild that differs in `tokenizer.model` changes `manifest.json`. That trips the gate above and would invalidate the twelve scores. Rebuild only when you are deliberately producing new data; use the copy above when you need the measured numbers.

### 3. Run the checks

```bash
python -m week2.check_setup --full
python -m week2.data_pipeline --check --data-dir data/week2
python -m week2.model --check
python -m unittest discover -s tests -p 'test_week2*.py' -v
```

The test suite should finish with:

```text
Ran 21 tests ...
OK
```

### 4. Run short trials

Train each model for 20 updates and evaluate the first 50 validation sentences:

```bash
python -m week2.train --heads 1 --steps 20 --out runs/timing/h1
python -m week2.evaluate --checkpoint runs/timing/h1/final.pt --limit 50 --out runs/timing/h1/eval

python -m week2.train --heads 8 --steps 20 --out runs/timing/h8
python -m week2.evaluate --checkpoint runs/timing/h8/final.pt --limit 50 --out runs/timing/h8/eval
```

These are short workflow and timing checks. They are not the final comparison.

### 5. Run the measured experiments

Confirm that `configs/week2_cpu.json` uses 500 updates. Run the models sequentially on the same computer:

```bash
python -m week2.train --heads 1 --seed 11 --out runs/week2/h1_s11
python -m week2.train --heads 8 --seed 11 --out runs/week2/h8_s11
```

Keep the dataset and configuration unchanged between runs.

### 6. Evaluate the full validation set

```bash
python -m week2.evaluate --checkpoint runs/week2/h1_s11/final.pt --out runs/week2/h1_s11/eval
python -m week2.evaluate --checkpoint runs/week2/h8_s11/final.pt --out runs/week2/h8_s11/eval
```

Do not use `--limit` for these evaluations. Each model should evaluate all 1,014 validation sentences.

### 7. Generate the comparison

```bash
python -m week2.summarize
```

This checks that the paired runs are comparable and writes:

```text
results/week2/summary.md
```

Use fresh output directories for repeat runs. If a run or summary already exists, choose new paths and supply the corresponding `--one`, `--eight` and `--out` paths to the summary command.

## Where Week 2 outputs are saved

Each full run saves its outputs locally:

```text
runs/week2/
├── h1_s11/
│   ├── resolved_config.json
│   ├── environment.json
│   ├── train_log.csv
│   ├── final.pt
│   └── eval/
│       ├── metrics.json
│       ├── valid.src.en
│       ├── valid.ref.de
│       ├── valid.pred.de
│       └── valid.ids.txt
└── h8_s11/
    ├── resolved_config.json
    ├── environment.json
    ├── train_log.csv
    ├── final.pt
    └── eval/
        ├── metrics.json
        ├── valid.src.en
        ├── valid.ref.de
        ├── valid.pred.de
        └── valid.ids.txt
```

Additional intermediate checkpoints may also be present.

- `final.pt`: trained model checkpoint.
- `train_log.csv`: training progress and recorded timing.
- `metrics.json`: BLEU, validation loss and experiment details.
- `valid.src.en`: English inputs.
- `valid.ref.de`: reference German translations.
- `valid.pred.de`: generated German translations.
- `valid.ids.txt`: sentence IDs used to align the outputs.

Small result summaries and copies of supporting logs are stored under `results/week2/`. Keep the complete dataset, Python environment and model checkpoints out of ordinary Git commits.

The prepared `.gitignore` excludes `data/`, `runs/`, `.venv/`, `__pycache__/` and `*.pt`. Ignore rules do not remove files that Git already tracks.

## Original code and license

We use selected code from [Harvard NLP's Annotated Transformer](https://github.com/harvardnlp/annotated-transformer), credited to Alexander Rush and the upstream contributors.

- **Starting commit:** [`debc9fd747bb2123160a98046ad1c2d4da44a567`](https://github.com/harvardnlp/annotated-transformer/commit/debc9fd747bb2123160a98046ad1c2d4da44a567).
- **Original source file:** `the_annotated_transformer.py`.
- **Reused code:** selected model and batch definitions in `starter_core.py`, with imports limited to the practice dependencies.
- **License:** MIT; the copyright and permission notice is included in [LICENSE-upstream.txt](LICENSE-upstream.txt).

The reused Transformer implementation is credited to its original authors. Our practice scripts and file changes are listed above.

## Week 3 progress

We reviewed the first ten saved validation examples and checked one specified detail in each translation. The one-head model preserved 0 of 10 details. The eight-head model preserved 1 of 10, the bicycle in `valid-00009`. Both models retained a running dog in `valid-00006`, but both omitted the second dog it was chasing. These counts describe the ten selected details. [Week 3 report and both teammates’ annotations](week3/week3_progress.md)

## Week 4 progress

### Three-seed baseline on 5,000 training pairs

We tested whether the eight-head advantage from our Week 2 pilot repeated across training seeds. We trained all six models in one GitHub Actions job: one head and eight heads at seeds 11, 22, and 33. Each model used the same frozen Multi30k training set, model width of 128, and budget of 500 updates. We evaluated all models on the same 1,014 validation sentences using greedy decoding. [Measured GitHub Actions run](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/46128390884)

| Training seed | 1-head BLEU | 8-head BLEU | Gain with 8 heads |
|---:|---:|---:|---:|
| 11 | 5.69 | 6.75 | +1.06 |
| 22 | 3.73 | 6.17 | +2.44 |
| 33 | 5.97 | 7.17 | +1.19 |

Eight heads scored higher at **3 of 3 seeds**, with a mean paired gain of **1.56 BLEU** and a sample standard deviation of **0.76**. Validation loss also favored eight heads at every seed. The direction was consistent in this small experiment, while the size of the gain varied across seeds. We calculated the differences from the full-precision scores before rounding. [Detailed results and saved metrics](results/week4/summary.md) · [Paired evaluation checks](results/week4/pair-check.md)

### Full comparison across both training sizes

We trained twelve models in one GitHub Actions job. At each training size, we compared one head with eight heads using the same seeds (11, 22 and 33), 500 updates per model, and the same 1,014 validation sentences. The test split remained reserved. [Full run #3](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/46258735586) · [Data checks](results/week4/data-check.md)

| Distinct training pairs | Mean paired BLEU gain ± sample SD | Seeds favoring eight heads |
|---:|---:|---:|
| 5,000 | +1.56 ± 0.76 | 3/3 |
| 2,500 | +0.97 ± 0.76 | 3/3 |

In archived Run #3, the gain decreased at every seed on the smaller subset, by 0.60 BLEU on average before rounding. The [independent rerun](results/week4/reproduction-log.md) found a +0.38 BLEU change in the mean gain, so the direction of the smaller-pool effect remains unresolved. These results support the direction of the paper’s head-count comparison in our small English–German experiment. The fixed update budget also gave each caption more exposure on average in the smaller subset. [Experiment plan](results/week4/plan.md) · [Per-seed results](results/week4/pair-check.md) · [Artifact verification](results/week4/integration-check.md)

### Verify the Week 4 report

- [English report (PDF)](results/week4/report.pdf) · [Editable report](results/week4/report.md)
- [Complete results](results/week4/summary.md) · [BLEU figure](results/week4/full/validation_bleu.png) · [Per-run metrics index](results/week4/full/runs.csv)

Recalculate the report table from the twelve archived metrics files (Python 3, no additional packages):

```bash
python scripts/check_report_gains.py results/week4/full
python -m unittest discover -s tests -p 'test_check_report_gains.py' -v
```

```text
Verified 12 metrics files, 6 pairs, and all five published CSVs.
```

The checker validates all five published CSVs against the archived metrics. It does not train models or rescore predictions. For a fresh measured run, use **Actions → Transformer reproduction → Run workflow**, select the branch you want to reproduce, and enable the 2,500-pair option. See [Run #3](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/46258735586) for the run used in the report. Do not publish a new run's numbers without checking them against its artifacts. The script itself is [`scripts/check_report_gains.py`](scripts/check_report_gains.py).

## Week 5 progress

### Independent reproduction from a clean clone

T1 reran the whole measured workflow on a second machine — GitHub Codespaces, Linux x86-64, Python 3.14.2, PyTorch 2.15.0 — from a clean clone at `76da9a5`, using this README as the only instruction. The [execution record](results/week4/reproduction-log.md) records the commit, platform, commands in order, compute time, the twelve rows, the paired gains, and keeps three pieces of evidence apart: the setup check, the original Run #3 and this rerun.

| Reproduction check | Result |
| --- | --- |
| Setup check and all data hashes | pass |
| Twelve runs validated by `report all` | 12 / 12 |
| Eight heads above one head | 6 of 6 pairs, both training sizes |
| Exact BLEU match with Run #3 | no — up to 0.83 BLEU apart |
| "The advantage shrinks on 2,500 pairs" | no — it grew here (+0.38 vs −0.60) |

### Reading the smaller-pool comparison

Eight heads won all six matched pairs in both environments. The mean advantage changed by −0.60 BLEU in archived Run #3 and +0.38 in the Linux rerun. The direction of the smaller-pool effect did not reproduce. With three seeds and one fixed subset, we treat it as unresolved. The fixed update budget also changed how often examples were seen, and the rerun does not isolate which environment difference contributed to the score drift. See the [updated report](results/week4/report.md) and [T2’s audit of the exact archived predictions](results/week4/t2-week5-review.md).

### Where the evidence sits

| Question | File |
| --- | --- |
| What data, and how is it verified? | [results/week4/data-check.md](results/week4/data-check.md) |
| What were the twelve scores? | [results/week4/summary.md](results/week4/summary.md) |
| Can a second person reproduce them? | [results/week4/reproduction-log.md](results/week4/reproduction-log.md) |

## 复现结果：Table 1 / Table 2 / Table 3(A–E)

- 最终报告：[report-v2.pdf](results/abcde/report-v2.pdf)（源文件 [report-v2.md](results/abcde/report-v2.md)）· 历史版本：[report.pdf](results/abcde/report.pdf)
- 独立复核：[drift.md](results/abcde/drift.md)（42 对重训，排名 ρ=1.000，最大均值漂移 +0.304 BLEU）
- 汇总表：[summary.md](results/abcde/summary.md) · 明细：[runs.csv](results/abcde/runs.csv)
- Table 1：[measurements.csv](results/table1/measurements.csv) · [图](results/table1/table1_scaling.png)
- 实验入口：`experiment_matrix.py`（restore / run / merge / check）、`configs/abcde.json`
- 42 次实验（14 配置 × 3 seeds）：Actions run #2，墙钟 1h 24m（汇总步骤失败，表由 `ABCDE merge` #4 重建）
- 关键结论：d_model=128 下头数被每头维度 d_k 混杂（B 组 18.08 → 16.84 → 14.82）；等参切分在总宽 64 时 4 头比 1 头低 0.72 BLEU、在总宽 128 时无法区分；learned ≈ sinusoidal；去掉 label smoothing 掉 0.55 BLEU
- 范围外：WMT14 的 27.3/38.1、Table 4/5 句法分析
> 工程记录：Actions run #2 的 42 次训练与 6 个 artifact 全部成功，但最后的 `summary` 步骤
> 因按仓库根目录解析 `runs/abcde/*/metrics.json` 而失败（artifact 实际位于 `downloaded/` 下）。
> 表由后续 `ABCDE merge` workflow 从同一批 artifact 重建，路径解析已修复（commit 33c7f92）。

### 创新批次（等参切分）
- 配置：configs/innov.json（base + 四个 F）
- 入口：innov_matrix.py / .github/workflows/innov.yml / paired_stats.py
- 最终结果见[配对随机化分析](results/paired-randomization-review/README.md)：宽 64，−0.72 BLEU（Holm p = 0.0016）；宽 128，+0.11 BLEU（Holm p = 0.5613，区间跨零）。[原分析](results/innov/report.md)留作历史记录。
- 报告：results/abcde/report-v2.pdf（第 5.6 节）

## 最近三天新增（2026-12-12 → 12-14）

本节记录 12 月 12–14 日完成的工作。数字与 `results/paired-randomization-review/paired-results.csv`、`results/abcde/runs.csv` 同源，并与 `report-v2` 第 5.6 / 7 节保持一致。

### 1. Table 1 / 2 / 3(A–E) 收口

- **42 次矩阵**：14 配置 × 3 seeds，3,000 步、beam 4、全部 1,014 句。Actions run #2 墙钟 1 小时 24 分；`summary` 步骤因路径解析失败，表由 `ABCDE merge` 从同一批 artifact 重建（路径已修复）。
- **独立复核 42 对**（`ABCDE matrix` #4）：24 对预测与 BLEU 逐位一致；其余 18 对全部来自 B、C 组，单次最大差 0.593 BLEU，配置均值最大漂移 +0.304 BLEU，排名不变（Spearman ρ = 1.000）。见 [drift.md](results/abcde/drift.md)。
- **Table 1 第二次测量**：本机 Windows、4 线程、同一协议（d=128，n ∈ {16…1024}，reps=20，warmup=5）。按报告统一的三点口径（n=256/512/1024）复算：Windows 重测只有自注意力超出 15%（−17.2%），其余三项 ≤ 2.4%；GitHub Actions #4 重测四项均 ≤ 10.7%。28 个耗时点中 19 个落在 ±30% 内。见 [second-measurement/README.md](results/table1/second-measurement/README.md)。
- **Table 2 独立复核**：6 组参数量、2 组 FLOPs 与归档逐字节一致，24 行理论成本全部复核通过；另做五轮 CPU 配对计时，给出共享 / 不共享权重的吞吐量与区间。见 [summary.md](results/table2/independent-20261213/summary.md)。

### 2. 创新批次：等参切分（15 次）

固定总投影宽度与参数量，只改“把一个宽头切成几个窄头”。四个 F 配置加同批重训 base，各 3 seeds：

| 配置 | h | d_k = d_v | 总宽 | 参数量 | BLEU |
|---|---:|---:|---:|---:|---:|
| `base` | 8 | 16 | 128 | 2,929,056 | 18.08 |
| `F_h1_dk16` | 1 | 16 | 16 | 2,409,936 | 16.64 |
| `F_h2_dk16` | 2 | 16 | 32 | 2,484,096 | 16.91 |
| `F_h4_dk16` | 4 | 16 | 64 | 2,632,416 | 18.02 |
| `F_h1_dk64` | 1 | 64 | 64 | 2,632,416 | 18.74 |

- 主对照（同宽 64、同参数 2,632,416）：4 头比 1 头低 **0.72 BLEU**，三个种子 −1.05 / −0.83 / −0.27，方向一致。
- 宽 128 对照（独立复跑 #4，`A_h4` vs `A_h1`）：+0.11 BLEU，区间跨零，无法与零区分。
- 结论：两项比较分别在各自宽度内进行，未直接检验头数与总宽的交互作用。

### 3. 统计口径升级：配对随机化 + Holm

- 训练层：3 seeds 配对差，描述性 95% t 区间（df=2，t=4.303），只作描述。
- 语料层：同一 1,014 句 ID 上 1,000 次配对 bootstrap 出区间（seed 1213）；9,999 次配对随机化出 p 值（seed 1214）；家族内 Holm 校正（主对照 2 项、次要对 7 项分开处理）。
- 最终数字：

| 对照 | ΔBLEU | 语料层 95% CI | Holm 校正 p |
|---|---:|---|---:|
| 宽 64：4 头 − 1 头 | −0.72 | [−1.12, −0.30] | 0.0016 |
| 宽 128：4 头 − 1 头 | +0.11 | [−0.26, +0.50] | 0.5613 |
| 宽 64：单头 − base | +0.66 | [+0.22, +1.08] | 0.0046 |

- 复算入口：[paired_randomization.py](results/paired-randomization-review/paired_randomization.py)；结果表：[paired-results.csv](results/paired-randomization-review/paired-results.csv)。`results/innov/stats/` 保留早期 bootstrap 版本，只作历史记录。

### 4. 两张终稿图

- [图 1：固定每头宽度、改变头数](results/innov-review-1213/figure1-head-count.png) · [图 2：固定单头、加宽投影](results/innov-review-1213/figure2-single-head-width.png)
- 图注集中在 [figures-caption.md](results/innov-review-1213/figures-caption.md)；作图数据为 `figure1-head-count.csv` 与 `figure2-single-head-width.csv`。
- 图 2 的红色空心圈是 `F_h4_dk16`（与 `F_h1_dk64` 同宽同参），内嵌标注为最终值 −0.72 BLEU（[−1.12, −0.30]，Holm p = 0.0016）。

### 5. 工程与流程

- PR：#18 创新复核、#21 工作流加固（新增 25 个回归测试）、#22 Table 2 独立复核、#23 独立复现与漂移分析、#24 配对随机化与 Holm 校正、#26 报告与图注按最终统计收敛、#27 提交版 README 与 FLOPs 表述对齐。
- Release：[v2.2](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/releases/tag/v2.2) 为最终提交版（含本轮 README 与报告修订）；[v2.1](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/releases/tag/v2.1) 为历史快照。Week 1–5 记录归档于 [v1.0](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/releases/tag/v1.0)。
- 报告：`report-v2.pdf` 已按最终统计重导，§5.6 含图 1 与图 2（PR #26 / #27）。
- 复核说明：`results/innov-review-1213/README.md`（创新批次）与 `results/paired-randomization-review/README.md`（统计口径）。
