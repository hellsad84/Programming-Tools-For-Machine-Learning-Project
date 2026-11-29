# Model and paired evaluation checks

**Owner** Rui Tian (2260032786), Teammate 2. **Audit date** 29 November 2026, UTC+8.

Three head-count pairs from the earlier 5,000-pair run passed the checks below. The required single run covering both data sizes is pending. All six pairs, including the three baseline pairs, must be checked against that new run before the final study can be signed off.

## Run and provenance

| Record | Evidence |
|---|---|
| Earlier baseline run | [Run 46128390884](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/46128390884), attempt 1, launched by `zzk0212` (Teammate 1) |
| Measured commit | [`4ebac33e3816cf84a7251ae3e63aa558b5a94c57`](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/commit/4ebac33e3816cf84a7251ae3e63aa558b5a94c57) |
| GitHub artifact | `transformer-results-46128390884-1`, 88,527 bytes. Its downloaded SHA-256 matches [GitHub's artifact record](https://api.github.com/repos/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/artifacts/15256972164): `69d24cbc76ea6b5e7511629bc895f8e0754d23bff6f0347262883657243be082` |
| Measured baseline environment | macOS 15.8.2 (build 24H232), arm64, Apple M1 (Virtual), runner image `macos15 20261123.0558.1`, Python 3.13.15, PyTorch 2.15.0, SacreBLEU 2.6.0. Read from the artifact's `actions-results/environment/runner.txt` and `packages.txt` |
| T2 contributions already on GitHub | [Workflow change](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/pull/5), [earlier pair audit](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/commit/6a26883c54c96406985fce3ee9b87c9937a28d91), [report contribution](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/commit/3956e995dea98a56dc1eaba956d13c83091f7b72) |
| Full study | Pending T2 run URL, commit, attempt, environment, and comparison of the job summary with the two rows of the new artifact's `actions-results/full/gains.csv` |

## Model diagram

```mermaid
flowchart TB
    S["Source tokens"] --> E0["Source embedding and sinusoidal positions"]
    E0 --> E["Encoder: self-attention, then feed-forward"]
    T["Generated target prefix"] --> D0["Target embedding and sinusoidal positions"]
    D0 --> D["Decoder: masked self-attention, cross-attention, then feed-forward"]
    E -->|Encoder memory| D
    D --> G["Vocabulary projection and log-softmax"]
    G --> N["Greedy next token"]
```

The [model wrapper](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/4ebac33e3816cf84a7251ae3e63aa558b5a94c57/week2/model.py) uses one encoder layer and one decoder layer from the [credited Transformer core](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/4ebac33e3816cf84a7251ae3e63aa558b5a94c57/starter_core.py). Each attention module projects queries, keys and values to width 128. The model reshapes each projection into one head of width 128 or eight heads of width 16. Concatenating the head outputs gives width 128 in both cases. The three input projections and the output projection keep the same shapes. The six baseline models each report **1,871,776 parameters**.

Both use a feed-forward width of 256, dropout 0.1, sinusoidal positions and separate source embedding, target embedding and output weights for a 4,000-piece vocabulary. Training uses Adam at 0.001, batch size 16, 500 updates and four CPU threads. The [fixed configuration](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/4ebac33e3816cf84a7251ae3e63aa558b5a94c57/configs/week2_cpu.json) records the optimizer and decoding settings.

## Baseline observations

These values come from the earlier baseline artifact. BLEU was recomputed from the archived German predictions and the frozen German references for every model.

| Training pairs | Seed | 1-head BLEU | 8-head BLEU | Paired gain | Examples / target tokens per model | Evidence verdict |
|---:|---:|---:|---:|---:|---:|---|
| 5,000 | 11 | 5.6949 | 6.7522 | +1.0574 | 7,992 / 138,671 | Earlier baseline pair verified |
| 5,000 | 22 | 3.7283 | 6.1717 | +2.4434 | 7,992 / 138,654 | Earlier baseline pair verified |
| 5,000 | 33 | 5.9726 | 7.1667 | +1.1941 | 7,992 / 138,736 | Earlier baseline pair verified |
| 2,500 | 11 | Pending | Pending | Pending | Pending | No measured extension artifact |
| 2,500 | 22 | Pending | Pending | Pending | Pending | No measured extension artifact |
| 2,500 | 33 | Pending | Pending | Pending | Pending | No measured extension artifact |

The earlier baseline mean gain was **+1.5650 BLEU** (sample SD 0.7638). All three seeds favored eight heads. The values above are rounded for display. The baseline artifact's `paired.csv` and `gains.csv` retain full precision.

## Methods and evidence

- **Configuration and provenance.** For each model, the complete `resolved_config.json` matched the measured commit's CPU configuration after applying the expected seed, head count, CPU device and data directory. Within a seed the head count was the only configuration difference. All six `source.json` files matched the measured commit, helper hash and recorded source-file hashes. Each model's environment record agreed on the Python and PyTorch versions.
- **Training exposure.** For each seed, both models recorded the same batch-order digest, examples, target tokens and manifest digest. The final training-log counters agreed with the metrics at step 500. The [training loop](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/4ebac33e3816cf84a7251ae3e63aa558b5a94c57/week2/train.py) includes batch delimiters in the digest. The digest supports agreement of the order and boundaries recorded by the trainer. The artifact contains no full per-update training ID trace for independent replay.
- **Evaluation order.** All six models recorded `split=valid`, `evaluated_pairs=1014`, `timing_subset_only=false` and `max_new_tokens=128`. Each actual `valid.ids.txt` matched all 1,014 unique frozen IDs in order. Their SHA-256 was `b517c42bb5b40909222ebec200df00a13c25590684cec2c4da6a7127d0497300`. The recorded source/reference hashes matched the frozen English/German lines, and the prediction hashes matched the downloaded prediction files.
- **Decoding and scoring.** The [decoder](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/4ebac33e3816cf84a7251ae3e63aa558b5a94c57/week2/decode.py) encodes the source once. Starting at BOS, it greedily selects the highest-scoring permitted token with causal masking, suppresses PAD and BOS, and stops at EOS or 128 generated tokens. Evaluation mode disables dropout. German references enter BLEU and the separate teacher-forced, non-PAD-token-averaged validation NLL. SacreBLEU 2.6.0 with case sensitivity and 13a tokenization reproduced all six saved BLEU scores exactly. All six signatures were `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`. Recorded NLL values were finite and agreed with the CSV. Independent NLL recomputation would require checkpoints.
- **Cross-checks.** All six artifact metrics agreed with the six metrics published on `main`. The run, pair, aggregate and gain CSVs agreed with the metric values and recomputed arithmetic within `1e-12`.

| Baseline seed | Matching batch-order SHA-256 |
|---:|---|
| 11 | `2d22ebd72b842bbf270d6ee7673b61445bc107b0e2ff34c1e956a3b24972b1cc` |
| 22 | `e67c635ffc06e1f4aacfe44be6efa86809f31b8e988fc7a5eba346581fb1b933` |
| 33 | `585bdbf2ac3edd5a16881be24e827dce80f58b6994d39a53ebaaeece731b3d37` |

The baseline manifest SHA-256 was `b2d8da359415e5c094fb2ea7a96e63ef572d3550fca133bbe601f5908074e270` in all six metrics and in the measured commit. The hashes of the data files listed in that manifest were also checked.

## Extension audit

For each seed, compute the eight-head minus one-head BLEU gain separately at each data size. The change is the gain at 2,500 minus the gain at 5,000. Positive values mean the eight-head advantage grew on the smaller set. Read all three signed values from the new run's `actions-results/full/extension.csv`.

| Seed | Change in paired gain |
|---:|---|
| 11 | Pending full artifact |
| 22 | Pending full artifact |
| 33 | Pending full artifact |

## Handoff

The [workflow change](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/pull/5) appends the complete gains CSV inside a fenced code block after the full report succeeds. The supplied helper and original workflow came from the Week 4 kit. The [Transformer core](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/4ebac33e3816cf84a7251ae3e63aa558b5a94c57/starter_core.py) credits Harvard NLP's Annotated Transformer. See the [upstream license](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/4ebac33e3816cf84a7251ae3e63aa558b5a94c57/LICENSE-upstream.txt).

At the [inspected main commit](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/tree/3956e995dea98a56dc1eaba956d13c83091f7b72), the new summary step was still in the open PR, the decision note was absent at `results/week4/plan.md`, and the [subset workflow](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/3956e995dea98a56dc1eaba956d13c83091f7b72/.github/workflows/week4-subset-check.yml) still matched the kit version. The [trial run](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/46131208246) succeeded. Its success predates the requested explicit unique-ID and out-of-parent counts. T3 records the team's decision and reviews the setup. T1 supplies the revised trial and data note. After the setup reaches main and the gates pass, T2 launches the full job, compares its summary to the artifact, checks all six new pairs and sends the run and audit links to both teammates. T1 publishes the chart, results table and Extension interpretation. T3 records the agreed final verdict.
