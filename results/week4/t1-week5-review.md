# Week 5 review of the paired results and the two appendix examples

2260032281 赵晟凯, 5 December 2026

This checks T2's deliverables against the source files, not against T2's own table. Four things were verified independently: the source and reference sentences, one published gain traced back to the archived metrics, the four prediction lines that go into the appendix, and the strength of the BLEU and NLL evidence.

## 1. Source and reference, read from the frozen data

`data/valid.jsonl` holds 1,014 rows. Reading it directly by ID:

| ID | File row | English source | German reference |
|---|---|---|---|
| `valid-00001` | 2 | A man sleeping in a green room on a couch. | Ein Mann schläft in einem grünen Raum auf einem Sofa. |
| `valid-00009` | 10 | A smiling woman in a peach tank top stands holding a mountain bike | Eine lächelnde Frau mit einem pfirsichfarbenen Trägershirt hält ein Mountainbike |

Both match T2's review word for word. The file row numbers also match the "line 2" and "line 10" convention T2 uses for the prediction files, because the predictions are written in the same frozen order.

## 2. One published gain traced back to the archived metrics

Row chosen from `results/week4/full/paired.csv`: **5,000 pairs, seed 22**.

| Step | Value |
|---|---|
| One head, `evidence/5000/h1_s22/metrics.json` | BLEU 3.728297439176667, NLL 4.142880907604415 |
| Eight heads, `evidence/5000/h8_s22/metrics.json` | BLEU 6.1717166118581375, NLL 4.067514926172407 |
| Recomputed gain (eight minus one) | 2.4434191726814705 |
| `paired.csv` says | 2.4434191726814705 |
| Recomputed NLL change | −0.07536598143200735 |
| `paired.csv` says | −0.07536598143200735 |

Both metrics files record 500 updates and 1,014 evaluated pairs. The row closes to the last digit, so the published gain is arithmetic on the archived metrics and not a hand-typed number.

## 3. The two appendix predictions, read from the Run #3 artifact

Artifact `transformer-results-46258735586-1` (ID 15308584003), files `runs/presentation/5000/h1_s11/eval/valid.pred.de` and `runs/presentation/5000/h8_s11/eval/valid.pred.de`, matched by `valid.ids.txt`.

| ID | Line | One head | Eight heads |
|---|---|---|---|
| `valid-00001` | 2 | Ein Mann in einem weißen Oberteil spielt auf einem Tisch. | Ein Mann in einem blauen Oberteil spielt auf einem Tisch. |
| `valid-00009` | 10 | Eine Frau in einem weißen Oberteil steht auf einem Tisch und einem Tisch. | Eine Frau in einem schwarzen Oberteil hält ein Mann in einem blauen Oberteil hält einen Gehweg. |

All four lines match T2's review character for character, and `valid-00001` sits at line 2 and `valid-00009` at line 10 of both prediction files, exactly as T2 states. The appendix can be quoted from the artifact without editing.

## 4. BLEU and NLL are checked at different strengths

The report's "Scope of the checks" paragraph says independent rescoring verifies BLEU, while NLL was checked against the saved metrics only. That is accurate and worth keeping:

- **BLEU** was recomputed independently. The Week 4 integration check rescored all twelve archived prediction sets with SacreBLEU against the frozen references, and `report all` repeats that check on every run.
- **NLL** has no independent recomputation anywhere in this repository. It is read from `metrics.json` and cross-checked against the training log, which is a consistency check, not a second measurement.

The two should not be described as equally verified.

## 5. The pilot examples and the Run #3 examples must not be mixed

T2's replacement paragraph is correct for Run #3, but two sentences already in the repository contradict it, and the artifact settles why:

| Claim in the repository | What the Run #3 artifact shows |
|---|---|
| `week3/week3_progress.md`: the eight-head prediction for `valid-00009` contains "Fahrrad" (bicycle) | no "Fahrrad", no "Mountainbike" — the line is `… hält ein Mann in einem blauen Oberteil hält einen Gehweg.` |
| `results/week4/report.md` section 4: the eight-head prediction for `valid-00001` uses "sitzt" (sits) | it uses "spielt" (plays): `Ein Mann in einem blauen Oberteil spielt auf einem Tisch.` |

Neither old sentence is wrong; both describe the earlier seed-11 pilot, and report.md section 4 already labels its examples as "from the earlier seed-11 pilot, not from the full-study predictions". What goes wrong is putting the pilot sentences and the Run #3 appendix side by side without saying which run each one describes: a reader then sees two different predictions attributed to the same model.

The fix is to replace both example sentences in report.md section 4 with T2's Run #3 versions and to keep an explicit "these come from Run #3's seed-11 5,000-pair models" label. `week3/week3_progress.md` stays as it is, because it is a correct record of the pilot.

[Run #3](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/46258735586) · [Frozen source and references](../../data/valid.jsonl) · [T2 review](t2-week5-review.md) · [Execution record](reproduction-log.md)
