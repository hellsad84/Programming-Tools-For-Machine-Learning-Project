# Week 4 data check

Owner: 2260032281 赵晟凯. Check date: 2026/11/29.
Smoke run: https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/46240869050.
Commit: `aa43255ada72c0e5ddbf913737b46e64b16971fb`.

| Item | 5,000-pair parent | 2,500-pair subset |
|---|---|---|
| Observed train / valid / test counts | 5,000 / 1,014 / 1,000 | 2,500 / 1,014 / 1,000 |
| Manifest SHA-256 | `b2d8da359415e5c094fb2ea7a96e63ef572d3550fca133bbe601f5908074e270` | `19e9a47fea8e3653aee34211751005c9deeaf3ca7f2ac3b0795ff1093e84c2ea` |
| tokenizer.model SHA-256 | `2afa8fab7d32560607f267792125e0391680b13d0eb4f6440341db57fd08e1ad` | `2afa8fab7d32560607f267792125e0391680b13d0eb4f6440341db57fd08e1ad` (identical) |
| valid.jsonl SHA-256 | `7b287e59544a7665fd18bbe22ed850f3420fa21212f34bfd34c0ba1dc89f18de` | `7b287e59544a7665fd18bbe22ed850f3420fa21212f34bfd34c0ba1dc89f18de` (identical) |
| test.jsonl SHA-256 | `2b4027b0bff78527362a3d4fbd74a3c366314f9ed4b7adc14eb8be32f670f186` | `2b4027b0bff78527362a3d4fbd74a3c366314f9ed4b7adc14eb8be32f670f186` (identical) |

Subset selection: the 5,000 training IDs of the Week 2 package are sorted, then 2,500 of them are taken without replacement with subset seed 11, and the rows are written back in their original parent order. Only train changes size. valid.jsonl (1,014 pairs) and test.jsonl (1,000 pairs) are the same files as in the parent, and tokenizer.model is still the one trained on the 5,000 pairs, so the vocabulary does not change between the two conditions. The training seeds used for the measured runs (11, 22, 33) are a separate setting from the subset seed.

Trials: 1 head, seed 11, 20 updates, 50 validation captions, evaluated_pairs = 50, timing_subset_only = true, BLEU 0.17, NLL 6.5576. 8 heads, same settings, BLEU 0.02, NLL 6.5689. Both jobs finished green: yes, in the same "Week 4 subset check" run (58 s). These 20-update scores are a smoke check only; they are not part of the measured results.

ID check: the 2,500-pair package contains 2,500 distinct training IDs, and 0 of them come from outside the parent 5,000. The run prints these four values in `Prepare and verify the 2500-pair training subset` and stores them in `actions-results/data-check.json` under `id_check`. Observed: `subset_rows` 2500, `subset_unique_ids` 2500, `parent_unique_ids` 5000, `subset_ids_outside_parent` 0.

Measured run may proceed: Yes. The measured workflow has already completed — run 46128390884, six baseline models, 7 m 24 s, 2026-11-28 — and this note's trials on the 2,500-pair subset also passed.

