# Model and paired evaluation checks

Owner: **Rui Tian (Student ID: 2260032786)**. Prepared: 2026-11-28 (UTC+8).

Status: **BASELINE METRICS PARTIALLY CHECKED; FULL 12-MODEL STUDY PENDING**. The six published 5,000-pair metrics were checked below. Complete resolved-config, ordered-ID and prediction checks remain pending; no pair is fully certified.

## Run and provenance

Review snapshot: [`0ff52d8`](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/commit/0ff52d8a29e36304a74bc2105dce026b1d8fd63f). This is the source snapshot inspected for this update, not the commit of a new measured job.

| Record | Evidence / current status |
|---|---|
| Existing baseline Actions run | [Transformer reproduction #1](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/46128390884); successful public run page; six baseline models only |
| Existing baseline run commit | [`4ebac33`](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/commit/4ebac33e3816cf84a7251ae3e63aa558b5a94c57) |
| Existing artifact listed by GitHub | `transformer-results-46128390884-1`; contents not downloaded for this audit; authenticated access required |
| New full-study Actions run / commit / attempt | PENDING; must contain all twelve fresh models in one job |
| Existing T2 contributions | [Initial audit upload](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/commit/b5e8014043b19a5a19255c11cf8bec79e6c49358) and [owner correction](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/commit/0ff52d8a29e36304a74bc2105dce026b1d8fd63f) |
| This update's T2 commit / review | PENDING; add the actual link after this update is submitted and reviewed |
| T3 decision / setup review gate | PENDING; `plan.md` was absent from the inspected main snapshot; record the real decision and review links |
| T1 data/trial gate | [Data note](data-check.md) reports a successful [subset trial](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/46131208246), but the revised explicit unique/out-of-parent ID-count addition is absent from the supplied subset workflow in this snapshot; T1 must complete and document it |
| Baseline environment stated in the team summary | macOS 15.8.2, Apple M1 ARM64, Python 3.13.15, PyTorch 2.15.0; REPORTED in [summary.md](summary.md), not independently verified from `runner.txt` / `packages.txt` here |
| New full-study observed OS / architecture / runner image / Python / packages | PENDING; copy the actual records from that run's `actions-results/environment/` |
| Summary versus full-study `gains.csv` | PENDING; compare its exact header and both complete data rows after the corrected workflow succeeds |
| Measured audit date | PENDING for the complete artifact audit; published-metric checks below prepared on 2026-11-28 |

The workflow requests `macos-15`, ARM64, Python `3.13.15` and pinned Week 2 dependencies. These are requested settings. The new summary code in this update is prepared but has not been run on GitHub.

## Model diagram

```mermaid
flowchart TB
    S["Source tokens"] --> SE["Embedding + sinusoidal positions"]
    SE --> E["Encoder x1: self-attention then FFN"]
    T["Generated target prefix"] --> TE["Embedding + sinusoidal positions"]
    TE --> D["Decoder x1: masked self-attention, cross-attention, FFN"]
    E -->|"memory: keys / values"| D
    D --> G["Linear + log-softmax; greedy next token"]
    W["Every attention module: width 128"] --> A["1 head x 128"]
    W --> B["8 heads x 16"]
    A --> C["Concatenate to 128; output projection 128 to 128"]
    B --> C
```

The [model wrapper](../../week2/model.py) calls [the credited core](../../starter_core.py). Width 128 is fixed: projected Q/K/V are reshaped into `h` heads of width `128/h`. Scaled dot-product attention acts per head; concatenation restores width 128. All four learned attention projections remain 128-to-128, so changing the head count does not enlarge them. Encoder self-attention, decoder masked self-attention and decoder cross-attention all use the selected head count. The core applies normalization before each residual sublayer, plus a final normalization per stack. Source/target embeddings and the generator have separate parameters; sinusoidal positions are buffers.

With a 4,000-token vocabulary, static parameter accounting gives `3 × (4000 × 128) + 4000 + 3 × 4 × (128 × 128 + 128) + 2 × (128 × 256 + 256 + 256 × 128 + 128) + 7 × (2 × 128) = 1,871,776`. This is an expected count from the implementation, **not a new model measurement**. Observed counts in the six published baseline metrics: **1,871,776 each**. Counts for the six new extension models and all twelve models of the planned single-job study remain **PENDING**. Confirm vocabulary size and every `parameter_count` in measured evidence.

## Fixed model, training and decoding settings

The reviewed [CPU configuration](../../configs/week2_cpu.json) specifies one encoder and one decoder layer, `d_model=128`, `d_ff=256`, dropout `0.1`, training/evaluation batch size `16`, `500` updates, four CPU threads and `max_new_tokens=128`. Adam uses learning rate `0.001`, betas `[0.9, 0.999]`, epsilon `1e-8`, weight decay `0`, and gradient clipping `1.0`. Compare every resolved setting within a pair except `heads`; the training seed is matched within each pair. The two data sizes use their respective data paths.

[Greedy decoding](../../week2/decode.py) uses evaluation mode and no gradients, source encoding once, a BOS prefix, a causal target mask, and argmax next-token selection. PAD and BOS are excluded from generation; a sequence ends at EOS or the 128-new-token cap. Completed sequences emit EOS while the batch finishes. German references are not inputs to translation generation. Teacher-forced validation NLL uses references separately in [evaluation](../../week2/evaluate.py).

## Six-pair evidence table

The 5,000-pair rows describe the existing six-model baseline run only. PARTIAL means some published metric fields match; it does not mean the complete pair audit passed. After the full twelve-model job, replace **all six rows**, including seed 11, with evidence from that same new job. Do not combine this baseline with a later separate extension run.

| Training pairs | Seed | Config except heads / parameters | Batch digest, examples and tokens | Manifest, validation IDs and scoring signature | Evaluated per model | Pair verdict | Metrics |
|---:|---:|---|---|---|---|---|---|
| 5000 | 11 | Config PENDING; parameters 1,871,776 each in metrics | MATCH in metrics; 7,992 examples, 138,671 tokens each | Manifest/signature MATCH; ordered IDs PENDING | 1,014 each; valid; full-split flag | PARTIAL: remaining artifact checks pending | [1](full/evidence/5000/h1_s11/metrics.json) · [8](full/evidence/5000/h8_s11/metrics.json) |
| 5000 | 22 | Config PENDING; parameters 1,871,776 each in metrics | MATCH in metrics; 7,992 examples, 138,654 tokens each | Manifest/signature MATCH; ordered IDs PENDING | 1,014 each; valid; full-split flag | PARTIAL: remaining artifact checks pending | [1](full/evidence/5000/h1_s22/metrics.json) · [8](full/evidence/5000/h8_s22/metrics.json) |
| 5000 | 33 | Config PENDING; parameters 1,871,776 each in metrics | MATCH in metrics; 7,992 examples, 138,736 tokens each | Manifest/signature MATCH; ordered IDs PENDING | 1,014 each; valid; full-split flag | PARTIAL: remaining artifact checks pending | [1](full/evidence/5000/h1_s33/metrics.json) · [8](full/evidence/5000/h8_s33/metrics.json) |
| 2500 | 11 | PENDING | PENDING | PENDING | PENDING (expect 1014 each) | PENDING: no measured evidence | [1](full/evidence/2500/h1_s11/metrics.json) · [8](full/evidence/2500/h8_s11/metrics.json) |
| 2500 | 22 | PENDING | PENDING | PENDING | PENDING (expect 1014 each) | PENDING: no measured evidence | [1](full/evidence/2500/h1_s22/metrics.json) · [8](full/evidence/2500/h8_s22/metrics.json) |
| 2500 | 33 | PENDING | PENDING | PENDING | PENDING (expect 1014 each) | PENDING: no measured evidence | [1](full/evidence/2500/h1_s33/metrics.json) · [8](full/evidence/2500/h8_s33/metrics.json) |

The six 5,000-pair metric links currently resolve. The six 2,500-pair links remain future destinations until T1 publishes evidence from the successful full study.

For each row, open both sibling evidence folders and record actual values, using these criteria:

| Evidence | Required comparison / observation |
|---|---|
| `resolved_config.json` | Entire objects equal after excluding `heads`; heads 1 versus 8, correct row seed, CPU, correct size path and all fixed settings above |
| `metrics.json` model and budget | Correct heads/seed; `parameter_count=1871776` each; `steps=500`; `max_new_tokens=128` |
| `metrics.json` training exposure | Identical `batch_order_sha256`, `examples_seen`, `tokens_seen` within this size/seed pair; retain observed counts and digest |
| `metrics.json` data | Identical `manifest_sha256` within the pair; use the correct size's verified manifest, not equality across sizes |
| `metrics.json` evaluation | Both `split="valid"`, `evaluated_pairs=1014`, `timing_subset_only=false`; finite BLEU/NLL; identical complete `signature` |
| `output_hashes.json` | Both `valid.ids.txt` digests present and equal; compare the actual ID files in `runs/presentation/<size>/h*_s*/eval/` with the same order |
| `source.json` / `environment.json` | Record available commit, source/helper hashes and per-run environment; resolve missing or inconsistent provenance before certifying |

Do not require equal batch order, token counts or manifest hashes across 5,000 and 2,500 pairs, or across different seeds. Do not require equal prediction hashes or BLEU between head counts.

## Baseline observations

Checks performed on the six published metrics on 2026-11-28:

- Every file has its expected head count and seed, `parameter_count=1871776`, `steps=500`, `max_new_tokens=128`, `split="valid"`, `evaluated_pairs=1014` and `timing_subset_only=false`. BLEU and validation NLL are finite.
- The two models within each seed have equal `batch_order_sha256`, `examples_seen`, `tokens_seen`, `manifest_sha256` and complete scoring `signature`.
- Every baseline manifest digest matches the SHA-256 of the tracked frozen `data/manifest.json` in the review snapshot: `b2d8da359415e5c094fb2ea7a96e63ef572d3550fca133bbe601f5908074e270`.
- All six recorded signatures are `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`. This verifies the saved text, not an independently installed scoring environment.

| Seed | Observed examples per model | Observed target tokens per model | Matching batch-order SHA-256 |
|---:|---:|---:|---|
| 11 | 7,992 | 138,671 | `2d22ebd72b842bbf270d6ee7673b61445bc107b0e2ff34c1e956a3b24972b1cc` |
| 22 | 7,992 | 138,654 | `e67c635ffc06e1f4aacfe44be6efa86809f31b8e988fc7a5eba346581fb1b933` |
| 33 | 7,992 | 138,736 | `585bdbf2ac3edd5a16881be24e827dce80f58b6994d39a53ebaaeece731b3d37` |

The existing baseline `runs.csv`, `paired.csv`, `summary.csv` and `gains.csv` were recomputed arithmetically from the published metrics and agree within `1e-12`. The baseline mean paired BLEU gain is `1.564957618546227`, with sample SD `0.7638359934631113`; three of three baseline seeds favor eight heads. This is a consistency check of reported numbers, **not a new training or BLEU evaluation**, and supplies no 2,500-pair result.

## Methods and scoring checks

Completed here: load the six published JSON metrics, match by size/seed/heads, check expected budget/evaluation fields and compare recorded batch digests, counts, manifests and signatures within each pair. Recalculate the existing CSV arithmetic from full-precision metric values. The [training loop](../../week2/train.py) hashes ordered IDs with batch delimiters, so equal recorded digests support matching batch order and boundaries. The actual saved IDs and configuration files were not available in the published evidence folders; those independent checks are still pending.

Remaining artifact procedure: compare complete `resolved_config.json` objects except `heads`; compare `output_hashes.json` and the actual ordered `valid.ids.txt` files against the frozen validation order; check source/runtime provenance and the decoder settings above. The supplied helper's `report all` independently recomputes case-sensitive, 13a-tokenized corpus SacreBLEU from predictions and frozen references, requiring agreement within `1e-8`, and checks validation ID/source/reference order. Verify its successful twelve-run log and inspect those artifacts before marking any row PASS. NLL is non-PAD target-token-averaged teacher-forced loss; no independent NLL recomputation was performed here.

### Outstanding evidence

- Complete `resolved_config.json`, ordered validation IDs/output hashes, source and environment checks: **PENDING**.
- Independent prediction/reference BLEU recomputation and full report log (`Validated runs: 12`): **PENDING**.
- New full-study summary header and both rows versus downloaded `full/gains.csv`: **PENDING**.
- Per-seed signed changes in the head-count gain: **PENDING**; no measured extension is present in the review snapshot.

## Extension audit

Define `gain(size, seed) = BLEU(8 heads) - BLEU(1 head)` and `change(seed) = gain(2500, seed) - gain(5000, seed)`.

| Seed | Observed `gain_change_small_minus_full` from `full/extension.csv` | Interpretation |
|---:|---|---|
| 11 | PENDING | PENDING |
| 22 | PENDING | PENDING |
| 33 | PENDING | PENDING |

Positive means the eight-head advantage grows on the smaller subset; negative means it shrinks; zero means no change. Report seed disagreements explicitly. Current extension finding: **PENDING, no measured values supplied**. Main result win counts, means and sample SDs must come from this run's CSVs; the old desktop seed-11 pair is only a separate portability comparison.

## Limitations and handoff

These checks concern matching inputs, exposure and scoring in a small Multi30k validation experiment. Digest agreement does not establish translation adequacy or generalization. Three seeds with a fixed 500-update budget provide limited evidence; no WMT reproduction or universal head-count claim follows. The existing baseline metrics support a reported positive direction on 5,000 pairs only. The full-study and extension claims remain unverified; matching recorded metrics alone does not complete the audit.

Current blockers: no recorded T3 decision in the snapshot, the revised T1 explicit ID-count addition is absent, and no twelve-model measured artifact is available here. Next owners: T3 for the decision/review, T1 for the added data check, then T2 for full dispatch and audit. No observed training failure is being asserted. Do not label an unrun check FAIL; use FAIL only for an observed mismatch. Send the completed audit's commit/PR and measured run links to T3, then verify the diagram and all twelve metric links after T1's evidence upload.

## Starting-code credit and review scope

`reproduce_heads.py` and the original measured workflow are supplied starting code from `Week-4-Team-Catch-Up-Kit.zip`. The helper is unchanged. The prepared T2 workflow addition appends the complete `actions-results/full/gains.csv` in a fenced CSV block to `GITHUB_STEP_SUMMARY`, after `report all` succeeds. Architecture/method descriptions were checked against the repository source on 2026-11-28; source retrieval does not identify the future measured commit. Recheck these source links at that commit before signing the audit. Core upstream credit: [Harvard NLP Annotated Transformer](https://github.com/harvardnlp/annotated-transformer), commit `debc9fd747bb2123160a98046ad1c2d4da44a567`; retain [the repository's upstream license](../../LICENSE-upstream.txt).
