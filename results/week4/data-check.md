# Week 4 data check

Owner: 2260032281 赵晟凯. Check date: 2026/11/29. The reproduction-setup section was added on 2026/12/05 for the Week 5 clean-clone rerun.
Smoke run: https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/46240869050.
Commit: `aa43255ada72c0e5ddbf913737b46e64b16971fb`.

## Reproduction setup: the data both measured sizes use

A reader who clones `main` into an empty directory has this file and the README and nothing else. The settings below are fixed. They are the same for both training sizes unless a row says otherwise.

- **Corpus and direction.** Multi30k Task 1, English to German, pinned to upstream revision `2cc0f2d7c615b60e07e2d51bb5edc004444d7e0e` (`2cc0f2d`). The downloader composes every URL from that revision, so the raw files cannot drift silently.
- **Training pool.** 5,000 distinct English–German pairs.
- **2,500-pair subset.** A fixed subset of those same 5,000 pairs, drawn once. It is not a new sample and it is not re-drawn per seed.
- **Validation.** 1,014 pairs. This is the only split we score on, and the only split the reported BLEU uses.
- **Test.** 1,000 pairs, held out. No measured run evaluates on it, so it stays reserved.
- **Tokenizer.** One SentencePiece BPE model with a 4,000-token vocabulary, trained on the 5,000-pair training set. Both sizes load that same `tokenizer.model`, so the vocabulary is identical between the two conditions and only the number of distinct training pairs changes.

### Subset seed 11 is not a training seed

The two settings are easy to confuse, so they are kept apart in the configuration.

| Setting | Where it lives | What it controls | Values used |
|---|---|---|---|
| Subset sampling seed | `configs/week2_data.json` → `subset_seed` | Which 2,500 of the 5,000 training IDs are kept | `11`, drawn once, without replacement |
| Training seed | `--seed` per run / `configs/week2_cpu.json` → `seed` | Weight initialisation and batch shuffling for one model | `11`, `22`, `33` |

The subset seed fixes the data once. The training seeds vary the model inside that fixed data, and they are repeated at both sizes: six models per size, twelve in total. Changing a training seed does not change which pairs are in the subset. Changing the subset seed would invalidate the comparison, so it stays at 11 for every run.

### Expected data entry

The exact command, the expected per-file SHA-256 values and the reason `prepare_data` is not used for this are in the README section [Place the frozen data, and verify it](../../README.md#place-the-frozen-data-and-verify-it). The entry copies the tracked package into `data/week2/`, which `.gitignore` excludes, so the working copy never enters a commit. `python -m week2.check_setup --full` then re-checks every file against `data/week2/manifest.json`, and `reproduce_heads.py` additionally requires `manifest.json` to hash to `b2d8da35…e270` before it will run.

## Package hashes

| Item | 5,000-pair parent | 2,500-pair subset |
|---|---|---|
| Observed train / valid / test counts | 5,000 / 1,014 / 1,000 | 2,500 / 1,014 / 1,000 |
| Manifest SHA-256 | `b2d8da359415e5c094fb2ea7a96e63ef572d3550fca133bbe601f5908074e270` | `19e9a47fea8e3653aee34211751005c9deeaf3ca7f2ac3b0795ff1093e84c2ea` |
| tokenizer.model SHA-256 | `2afa8fab7d32560607f267792125e0391680b13d0eb4f6440341db57fd08e1ad` | `2afa8fab7d32560607f267792125e0391680b13d0eb4f6440341db57fd08e1ad` (identical) |
| valid.jsonl SHA-256 | `7b287e59544a7665fd18bbe22ed850f3420fa21212f34bfd34c0ba1dc89f18de` | `7b287e59544a7665fd18bbe22ed850f3420fa21212f34bfd34c0ba1dc89f18de` (identical) |
| test.jsonl SHA-256 | `2b4027b0bff78527362a3d4fbd74a3c366314f9ed4b7adc14eb8be32f670f186` | `2b4027b0bff78527362a3d4fbd74a3c366314f9ed4b7adc14eb8be32f670f186` (identical) |

## How the subset was built

Subset selection: the 5,000 training IDs of the Week 2 package are sorted, then 2,500 of them are taken without replacement with subset seed 11, and the rows are written back in their original parent order. Only train changes size. valid.jsonl (1,014 pairs) and test.jsonl (1,000 pairs) are the same files as in the parent, and tokenizer.model is still the one trained on the 5,000 pairs, so the vocabulary does not change between the two conditions. The training seeds used for the measured runs (11, 22, 33) are a separate setting from the subset seed.

## Smoke trials

Trials: 1 head, seed 11, 20 updates, 50 validation captions, evaluated_pairs = 50, timing_subset_only = true, BLEU 0.17, NLL 6.5576. 8 heads, same settings, BLEU 0.02, NLL 6.5689. Both jobs finished green: yes, in the same "Week 4 subset check" run (58 s). These 20-update scores are a smoke check only; they are not part of the measured results.

## ID check

ID check: the 2,500-pair package contains 2,500 distinct training IDs, and 0 of them come from outside the parent 5,000. The run prints these four values in `Prepare and verify the 2500-pair training subset` and stores them in `actions-results/data-check.json` under `id_check`. Observed: `subset_rows` 2500, `subset_unique_ids` 2500, `parent_unique_ids` 5000, `subset_ids_outside_parent` 0.

## Decision

Measured run may proceed: Yes. The full measured workflow has completed — run 46258735586, twelve models, 12 m 13 s, 2026-11-29 — and this note's trials on the 2,500-pair subset also passed.
