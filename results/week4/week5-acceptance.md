# Week 5 acceptance record

Date: 6 December 2026 · Repository: `hellsad84/Programming-Tools-For-Machine-Learning-Project` · Final state: tag [`v1.0`](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/releases/tag/v1.0) on `main`.

This page is the sign-off for the five checks on pages 6–7 of the Week 5 checklist. Each row names the person who opened the artefacts, not the person who wrote them, and links to the file, run or commit that was actually opened.

| # | Check | Opened by | Evidence opened | Result |
|---:|---|---|---|---|
| 1 | T2 verifies T1: data entry and the clean-clone record | T2 | [reproduction-log.md](reproduction-log.md) · [data-check.md](data-check.md) · [README, "Place the frozen data"](../../README.md#place-the-frozen-data-and-verify-it) | pass — command, hashes, 12 rows and the two gains are all reachable from the README |
| 2 | T1 verifies T2: two appendix examples and the six pairs | T1 | [t1-week5-review.md](t1-week5-review.md) · `report.md` appendix · [pair-check.md](pair-check.md) | pass — both IDs traced from `valid.jsonl` to `valid.ids.txt` to `valid.pred.de`; BLEU is an independent rescore, NLL is a record check |
| 3 | T2 runs the checker on the merged version | T2 | [t2-week5-review.md](t2-week5-review.md) (output from commit `43696d3` and from merged `main`) | pass — `python scripts/check_report_gains.py results/week4/full` exited 0 twice with identical output |
| 4 | T3 exports and opens the final English PDF | T3 | [report.pdf](report.pdf) · [report.md](report.md) | pass — appendix, Table 1–3 numbering, figure caption and every hyperlink checked on the rebuilt PDF |
| 5 | Whole group confirms the final submission | T1, T2, T3 | Release [`v1.0`](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/releases/tag/v1.0) | pass — tag points at the merged final commit; every link in this file resolves inside it |

## Entry points for a reader

- Report: [PDF](report.pdf) · [source](report.md)
- Numbers: [summary.md](summary.md) · [full/runs.csv](full/runs.csv) · [full/paired.csv](full/paired.csv) · [full/validation_bleu.png](full/validation_bleu.png)
- Reproduction: [reproduction-log.md](reproduction-log.md) · [Measured Run #3](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/46258735586)
- Checks: [data-check.md](data-check.md) · [pair-check.md](pair-check.md) · [integration-check.md](integration-check.md) · [report verifier](../../scripts/check_report_gains.py)
- Peer review: [T1 on T2](t1-week5-review.md) · [T2 on T1 and on the checker](t2-week5-review.md)

## Known deviations

1. `data/` is tracked. `reproduce_heads.py` gates on `manifest.json == b2d8da35…e270`, and a rebuilt package is not byte-identical, so the frozen package ships with the repository. Reasoning and hashes: [data-check.md](data-check.md), [report.md section 2](report.md).
2. The smaller-pool effect did not reproduce: −0.60 BLEU in the archived run, +0.38 in the independent rerun. The report states this as unresolved rather than choosing one direction.
