# Model and paired evaluation checks

Owner: **PENDING: T2 full name and student ID**. Prepared: 2026-11-28 (UTC+8).

Status: **SOURCE REVIEW PREPARED; MEASURED EVIDENCE PENDING**. The supplied kit contains runners and note templates, not a successful 12-model results artifact. No measured pair is certified here.

## Run and provenance

| Record | Observed evidence |
|---|---|
| Successful full-study Actions run URL / attempt | PENDING |
| Measured commit SHA | PENDING; copy from `actions-results/environment/runner.txt` |
| T2 setup and audit PR/commit URLs | PENDING; add after committing from T2's account |
| T3 decision and setup review | PENDING; link `plan.md` and actual review |
| T1 successful subset trial and data note | PENDING; link actual run and `data-check.md` |
| Artifact name and download date | PENDING |
| OS version / architecture / runner image / Python | PENDING; `environment/runner.txt` |
| PyTorch / SacreBLEU installed versions | PENDING; `environment/packages.txt` |
| Job summary versus `full/gains.csv` | PENDING; compare the header and both complete data rows without rounding |
| Actual pair-audit date and reviewer | PENDING |

Environment paths above are relative to `actions-results/` in the downloaded measured artifact. The workflow targets `macos-15`, ARM64, Python `3.13.15`, and `requirements-week2.txt`; those are requested settings, not observations.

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

With a 4,000-token vocabulary, static parameter accounting gives `3 × (4000 × 128) + 4000 + 3 × 4 × (128 × 128 + 128) + 2 × (128 × 256 + 256 + 256 × 128 + 128) + 7 × (2 × 128) = 1,871,776`. This is an expected count from the implementation, **not a new model measurement**. Observed parameter counts for all 12 models: **PENDING**. Confirm vocabulary size and every `parameter_count` in measured evidence.

## Fixed model, training and decoding settings

The reviewed [CPU configuration](../../configs/week2_cpu.json) specifies one encoder and one decoder layer, `d_model=128`, `d_ff=256`, dropout `0.1`, training/evaluation batch size `16`, `500` updates, four CPU threads and `max_new_tokens=128`. Adam uses learning rate `0.001`, betas `[0.9, 0.999]`, epsilon `1e-8`, weight decay `0`, and gradient clipping `1.0`. Compare every resolved setting within a pair except `heads`; the training seed is matched within each pair. The two data sizes use their respective data paths.

[Greedy decoding](../../week2/decode.py) uses evaluation mode and no gradients, source encoding once, a BOS prefix, a causal target mask, and argmax next-token selection. PAD and BOS are excluded from generation; a sequence ends at EOS or the 128-new-token cap. Completed sequences emit EOS while the batch finishes. German references are not inputs to translation generation. Teacher-forced validation NLL uses references separately in [evaluation](../../week2/evaluate.py).

## Six-pair evidence table

PENDING means not yet observed, not passed. Every cell must be backed by this same full-study artifact. Links below become live after T1 publishes `results/week4/full/`.

| Training pairs | Seed | Config except heads / parameters | Batch digest, examples and tokens | Manifest, validation IDs and scoring signature | Evaluated per model | Pair verdict | Metrics |
|---:|---:|---|---|---|---|---|---|
| 5000 | 11 | PENDING | PENDING | PENDING | PENDING (expect 1014 each) | PENDING | [1](full/evidence/5000/h1_s11/metrics.json) · [8](full/evidence/5000/h8_s11/metrics.json) |
| 5000 | 22 | PENDING | PENDING | PENDING | PENDING (expect 1014 each) | PENDING | [1](full/evidence/5000/h1_s22/metrics.json) · [8](full/evidence/5000/h8_s22/metrics.json) |
| 5000 | 33 | PENDING | PENDING | PENDING | PENDING (expect 1014 each) | PENDING | [1](full/evidence/5000/h1_s33/metrics.json) · [8](full/evidence/5000/h8_s33/metrics.json) |
| 2500 | 11 | PENDING | PENDING | PENDING | PENDING (expect 1014 each) | PENDING | [1](full/evidence/2500/h1_s11/metrics.json) · [8](full/evidence/2500/h8_s11/metrics.json) |
| 2500 | 22 | PENDING | PENDING | PENDING | PENDING (expect 1014 each) | PENDING | [1](full/evidence/2500/h1_s22/metrics.json) · [8](full/evidence/2500/h8_s22/metrics.json) |
| 2500 | 33 | PENDING | PENDING | PENDING | PENDING (expect 1014 each) | PENDING | [1](full/evidence/2500/h1_s33/metrics.json) · [8](full/evidence/2500/h8_s33/metrics.json) |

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

## Methods and scoring checks

Audit procedure, **not yet executed on measured outputs**: match each one-head/eight-head pair by training size and seed, compare complete configurations excluding `heads`, then compare the saved batch-order SHA-256 and training exposure counts. The [training loop](../../week2/train.py) hashes ordered IDs with batch delimiters; matching digests support matching order and boundaries. Compare validation ID digests and actual ordered IDs, verify the decoder settings and implementation above, and check full-validation flags and scoring signatures. The supplied helper's `report all` independently recomputes case-sensitive, 13a-tokenized corpus SacreBLEU from predictions and frozen references, requires agreement within `1e-8`, and verifies ID/source/reference order. Its successful log plus manual evidence checks are required; source review alone establishes none of the six PASS verdicts. NLL is non-PAD target-token-averaged, teacher-forced loss; the helper checks finiteness but does not independently recompute NLL.

### Observations to add after the run

- Full report log (`Validated runs: 12`) and independent BLEU check: **PENDING**.
- Configuration/parameter discrepancies with exact path and both values: **PENDING**.
- Per-pair digest/count observations: **PENDING**; replace table cells or append size/seed-labelled evidence lines.
- Summary header + two rows versus downloaded `full/gains.csv`: **PENDING**.

## Extension audit

Define `gain(size, seed) = BLEU(8 heads) - BLEU(1 head)` and `change(seed) = gain(2500, seed) - gain(5000, seed)`.

| Seed | Observed `gain_change_small_minus_full` from `full/extension.csv` | Interpretation |
|---:|---|---|
| 11 | PENDING | PENDING |
| 22 | PENDING | PENDING |
| 33 | PENDING | PENDING |

Positive means the eight-head advantage grows on the smaller subset; negative means it shrinks; zero means no change. Report seed disagreements explicitly. Current extension finding: **PENDING, no measured values supplied**. Main result win counts, means and sample SDs must come from this run's CSVs; the old desktop seed-11 pair is only a separate portability comparison.

## Limitations and handoff

These checks concern matching inputs, exposure and scoring in a small Multi30k validation experiment. Digest agreement does not establish translation adequacy or generalization. Three seeds with a fixed 500-update budget provide limited evidence; no WMT reproduction or universal head-count claim follows. Until measured outputs arrive, no empirical claim about the direction of the head-count effect is supported here.

If blocked: failing step **PENDING**, run URL **PENDING**, exact file/field and first error **PENDING**, next owner **PENDING**. Do not label an unrun check FAIL; use FAIL only for an observed mismatch. Send the completed audit's commit/PR and measured run links to T3, then verify the diagram and all twelve metric links after T1's evidence upload.

## Starting-code credit and review scope

`reproduce_heads.py` and the original measured workflow are supplied starting code from `Week-4-Team-Catch-Up-Kit.zip`. The helper is unchanged. The prepared T2 workflow addition appends the complete `actions-results/full/gains.csv` in a fenced CSV block to `GITHUB_STEP_SUMMARY`, after `report all` succeeds. Architecture/method descriptions were checked against the repository source on 2026-11-28; source retrieval does not identify the future measured commit. Recheck these source links at that commit before signing the audit. Core upstream credit: [Harvard NLP Annotated Transformer](https://github.com/harvardnlp/annotated-transformer), commit `debc9fd747bb2123160a98046ad1c2d4da44a567`; retain [the repository's upstream license](../../LICENSE-upstream.txt).
