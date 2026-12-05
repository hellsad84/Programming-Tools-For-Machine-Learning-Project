# Week 5 review of model results and translations

Rui Tian (2260032786), 5 December 2026

The command below ran successfully in two clean source snapshots: the [review commit](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/tree/43696d324b458ddc1951d1791f2b41d941e3105e) and the [merged main commit](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/tree/76da9a52708743f5c9e069e725a053b73f4aa550). Both exited with status 0 and produced identical output.

```text
$ python scripts/check_report_gains.py results/week4/full
Verified 12 metrics files, 6 pairs, and all five published CSVs.

| Seed | 5,000 pairs: ΔBLEU | 2,500 pairs: ΔBLEU | Change (2,500 − 5,000) |
|---:|---:|---:|---:|
| 11 | +1.06 | +0.98 | -0.08 |
| 22 | +2.44 | +1.72 | -0.72 |
| 33 | +1.19 | +0.20 | -0.99 |
| **Mean** | **+1.56** | **+0.97** | **-0.60** |
| Sample SD | 0.76 | 0.76 | — |
| 8-head wins | 3/3 | 3/3 | — |
```

All six gains, three changes, means, sample standard deviations and win counts match Table 1 of the report source and page 2 of the PDF. The audit uses the published metrics for the original run. Independent training with a replacement data preparation workflow still requires separate evidence.

## Report correction and appendix

Section 4 of results/week4/report.md (line 55) and page 3 of the reviewed PDF explicitly describe Week 3 pilot translations. Those descriptions fit the pilot. The Week 5 checklist calls for the full-study outputs. Replace the pilot paragraph with the following and use the examples below as the appendix.

In the 5,000-pair seed-11 models from run #3, both systems translated the action in valid-00001 as “spielt” (plays), although the reference says “schläft” (sleeps). For valid-00009 neither system mentioned the mountain bike. The eight-head output used “hält” (holds) but failed to identify the object being held. These two examples illustrate individual errors; the paired BLEU results use all 1,014 validation sentences.

### valid-00001

- Source: A man sleeping in a green room on a couch.
- Reference: Ein Mann schläft in einem grünen Raum auf einem Sofa.
- 1-head output, line 2: Ein Mann in einem weißen Oberteil spielt auf einem Tisch.
- 8-head output, line 2: Ein Mann in einem blauen Oberteil spielt auf einem Tisch.

### valid-00009

- Source: A smiling woman in a peach tank top stands holding a mountain bike
- Reference: Eine lächelnde Frau mit einem pfirsichfarbenen Trägershirt hält ein Mountainbike
- 1-head output, line 10: Eine Frau in einem weißen Oberteil steht auf einem Tisch und einem Tisch.
- 8-head output, line 10: Eine Frau in einem schwarzen Oberteil hält ein Mann in einem blauen Oberteil hält einen Gehweg.

[Run #3 artifact](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/46258735586) · [Frozen source and references](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/361328351209034c0e6dac370de5db302605badf/data/valid.jsonl). Matched each ID independently in runs/presentation/5000/h1_s11/eval/ and h8_s11/eval/ using valid.ids.txt and the corresponding line of valid.pred.de.
