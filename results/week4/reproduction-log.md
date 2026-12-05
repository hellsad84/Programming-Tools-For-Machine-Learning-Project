# Week 5 independent reproduction

**Status:** `reproduced with drift` — all five commands completed and `report all` validated twelve runs with every internal check passing, but the scores differ from the archived run and the extension's sign does not reproduce. The core one-head versus eight-head direction does reproduce: eight heads won all six pairs.

## Three separate pieces of evidence

These are kept apart on purpose. A setup check is not a reproduction, and the original measured run is not independent evidence for itself.

| Evidence | What it establishes | Where it lives |
|---|---|---|
| Setup check in the fresh environment | The environment is complete and every data file matches the manifest | [Setup check output](#setup-check-output) below |
| Original measured run, Run #3 | The scores the report quotes | [Actions run 46258735586](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/46258735586) |
| This independent reproduction | A second person rebuilt the environment and reran the full workflow from the README alone | this file |

## Environment

| Item | Value |
|---|---|
| Commit reproduced | `76da9a52708743f5c9e069e725a053b73f4aa550` (`main`, 2026-12-05) |
| Where | GitHub Codespaces |
| Environment | `python3 -m venv .venv`, created for this run and used for nothing else |
| Python | 3.14.2 |
| PyTorch | 2.15.0 (pinned by `requirements-week2.txt`; `pip check` reported no broken requirements) |
| System and architecture | `Linux-6.8.0-1070-azure-x86_64-with-glibc2.39 \| x86_64` |
| CPU threads | 4 (set by `configs/week2_cpu.json`) |
| Data | copied from `data/` into `data/week2/`, gate-checked by `reproduce_heads.py` and by `check_setup --full` |

Python, PyTorch build and CPU architecture all differ from Run #3, which used macOS 15.8.2 on an Apple M1 with Python 3.13.15. That difference is the subject of the comparison below.

## Commands, in order

Run from the repository root.

```bash
git rev-parse HEAD

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-week2.txt
python -m pip check

rm -rf data/week2
mkdir -p data/week2 && cp data/manifest.json data/audit.json data/train.jsonl data/valid.jsonl data/test.jsonl data/tokenizer.model data/tokenizer.vocab data/tokenizer_input.txt data/week2/
python -m week2.check_setup --full

python reproduce_heads.py train 5000
python reproduce_heads.py report baseline actions-results/baseline
python reproduce_heads.py prepare
python reproduce_heads.py train 2500
python reproduce_heads.py report all actions-results/full
```

`pip check` printed `No broken requirements found.` The data step is the one the README documents as "Place the frozen data, and verify it": the tracked package under `data/` is copied into `data/week2/`, which `.gitignore` excludes. `python -m week2.prepare_data` is deliberately *not* used: it re-trains the SentencePiece model, its output is not byte-identical, and that trips the `Different baseline manifest` guard.

## Setup check output

```
b2d8da359415e5c094fb2ea7a96e63ef572d3550fca133bbe601f5908074e270  data/week2/manifest.json
Setup checks passed. Run your tests next; this does not prove training quality.
```

`reproduce_heads.py` independently re-checks that same manifest hash before every command, and every run recorded `manifest_sha256` in its `metrics.json`. The 5,000-pair models recorded `b2d8da35…e270` and the 2,500-pair models recorded `19e9a47f…c2ea`, so the data used here is provably the archived package, byte for byte.

## Result of this run

| Item | Value |
|---|---|
| Output directory | `actions-results/full/` |
| `runs.csv` | 12 data rows, one per model |
| `gains.csv` | 2 data rows, one per training size |
| Final line of `report all` | `Validated runs: 12  | Evidence and tables: actions-results/full` |
| Compute time, twelve models | 15.8 min (624 s training + 325 s decoding) |

The compute time is `train_seconds + decode_seconds` summed over the twelve `metrics.json` files. It is not the wall-clock time of the five commands: the shell wrapper meant to time them was pasted without its opening subshell and never ran, so no wall-clock figure exists and none is invented here.

## Comparison with Run #3

```
12 rows
max |dBLEU| 0.8322710744599924
max |dNLL|  0.016555584899736075
```

Twelve rows, so the workflow shape is right. The differences are about ten orders of magnitude larger than floating-point noise, so this is **not** an exact reproduction and is not reported as one.

### Per-model comparison

| pairs | seed | heads | archived BLEU | this run BLEU | delta |
|---:|---:|---:|---:|---:|---:|
| 5000 | 11 | 1 | 5.6949 | 6.4584 | +0.7636 |
| 5000 | 11 | 8 | 6.7522 | 6.6628 | -0.0894 |
| 5000 | 22 | 1 | 3.7283 | 4.5606 | +0.8323 |
| 5000 | 22 | 8 | 6.1717 | 6.2151 | +0.0433 |
| 5000 | 33 | 1 | 5.9726 | 6.1609 | +0.1883 |
| 5000 | 33 | 8 | 7.1667 | 6.9099 | -0.2568 |
| 2500 | 11 | 1 | 7.2411 | 7.0819 | -0.1593 |
| 2500 | 11 | 8 | 8.2164 | 8.4257 | +0.2093 |
| 2500 | 22 | 1 | 4.8732 | 4.5818 | -0.2914 |
| 2500 | 22 | 8 | 6.5917 | 6.7737 | +0.1820 |
| 2500 | 33 | 1 | 6.6213 | 6.6731 | +0.0518 |
| 2500 | 33 | 8 | 6.8230 | 6.8999 | +0.0769 |

The largest single move is the 5,000-pair one-head seed-22 model, +0.83 BLEU. The eight-head models move much less, by −0.26 to +0.21.

### Paired gains

| Training pairs | Archived mean ± SD | This run mean ± SD | Eight-win count |
|---|---|---|---|
| 5,000 | +1.5650 ± 0.7638 | +0.8693 ± 0.7325 | 3/3 (both) |
| 2,500 | +0.9652 ± 0.7584 | +1.2542 ± 0.9856 | 3/3 (both) |

Per seed, this run's gains are +0.2044 / +1.6545 / +0.7490 at 5,000 pairs and +1.3438 / +2.1920 / +0.2269 at 2,500 pairs.

**The directional claim does not reproduce.** The archived run has the eight-head advantage shrinking on the smaller subset, by −0.60 BLEU on average. This run has it growing, by +0.38. Per seed the change is +1.14 (11), +0.54 (22) and −0.52 (33), against −0.08, −0.72 and −0.99 in the archive.

### What was ruled out

The README asks for the four suspects to be checked in order, and three of them are closed by construction rather than by argument:

| Suspect | Status | How it was eliminated |
|---|---|---|
| Data hashes | identical | `reproduce_heads.py` refuses to run unless `data/week2/manifest.json` hashes to `b2d8da35…e270`, and each `metrics.json` records that same hash (or `19e9a47f…c2ea` for the subset) |
| Model configuration | identical | `report` compares every `resolved_config.json` against `configs/week2_cpu.json` plus seed, head count and `device: cpu`, and aborts on any mismatch; all twelve passed |
| Scoring signature | identical | `report` re-scores all twelve prediction files with SacreBLEU and requires `abs(score - metrics["bleu"]) < 1e-8` and an identical signature string; all twelve recorded `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0` |

Batch order and exposure also matched within every head-count pair: identical `batch_order_sha256`, `examples_seen` of 7,992 at 5,000 pairs and 7,964 at 2,500 pairs, and 1,871,776 parameters per model.

### What is left, and what it means

The remaining difference is the machine: Python 3.14.2 instead of 3.13.15, a different PyTorch wheel build, different BLAS kernels, and x86-64 instead of arm64. PyTorch does not promise bitwise reproducibility across platforms, and 500 Adam updates amplify an early floating-point difference. The absolute scores move by up to 0.83 BLEU, which is the expected size of that effect at this scale.

The gain *reversal* is a weaker signal than it looks, in either direction. With three seeds per condition, the seed-to-seed SD of a paired gain is about 0.73 to 0.99 BLEU, so the standard error of a three-seed mean is roughly 0.42 to 0.57. A shift of −0.60 in the archive and +0.38 here are therefore both inside the noise this design can resolve. The honest reading is that the extension's sign is not stable across machines, which is consistent with the archived summary's own warning that three seeds show a repeated direction rather than a stable effect size.

## What a reader should conclude

The README is sufficient to rebuild the environment and rerun the whole workflow from a clean clone on a different machine: twelve models train, every internal invariant holds, and the tables come out of the documented commands. The core result — eight heads above one head at every seed and both training sizes — reproduces, 6 of 6 pairs.

Two things do not reproduce. The exact scores are platform-specific, so the numbers quoted in the report remain attributable to Run #3. And the extension's "the advantage shrinks on the smaller pool" reverses sign here, at a magnitude that neither study can distinguish from seed noise. The report should therefore present that comparison as unresolved rather than as a 0.60-BLEU decrease.
