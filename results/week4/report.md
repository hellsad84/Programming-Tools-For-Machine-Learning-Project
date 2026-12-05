---
title: "Does multi-head attention help at reduced scale?"
subtitle: "Reproducing Table 3(A) of Attention Is All You Need"
author: "Programming Tools for Machine Learning · T1, T2 and T3"
date: "December 2026"
geometry: margin=0.85in
fontsize: 11pt
---

## 1. Introduction and claims

We reproduce the one-head versus eight-head comparison in Table 3(A) of Vaswani et al. (2017) at reduced scale. The main question is whether eight attention heads improve English–German validation BLEU when model width and training budget are fixed. Our extension asks whether the advantage changes when we reduce the Multi30k training pool from 5,000 to 2,500 sentence pairs. The comparison is paired within training seed. Seed 11's pilot was known before the expanded comparison; the GitHub job trained a fresh pair for each seed and condition. See the [experiment decision](plan.md).

## 2. Reproduction setup

We use Multi30k task 1, English to German (revision 2cc0f2d), cut down to 5,000 training pairs so the run fits a CPU budget. Validation is 1,014 pairs and is the only split we score on. Test is 1,000 pairs and we do not score it. The extension keeps validation, test and the tokenizer fixed and reduces the number of distinct training pairs: the 5,000 training IDs are sorted, 2,500 of them are sampled without replacement with subset seed 11, and the rows keep their original parent order. The tokenizer is SentencePiece with a 4,000-token vocabulary trained on the original 5,000 pairs, so both data sizes use the same vocabulary and the same held-out split. See the [data check](data-check.md).

The eight data files are tracked in `data/` and copied into the ignored `data/week2/` directory before any run. Keeping the package in the repository instead of rebuilding it is a known deviation from the course guidance that data should be obtainable by script: the build step retrains the tokenizer, so a rebuild is not byte-identical and would fail the `manifest.json` gate that every reported score depends on. The command, the seven expected hashes and this reasoning are recorded in the [data check](data-check.md).

### Model, environment and evaluation

The [model diagram](pair-check.md#model-diagram) shows a one-layer encoder and decoder at width 128 and feed-forward width 256, with dropout 0.1. One head of width 128 and eight heads of width 16 both give width 128 after concatenation. All twelve models recorded 1,871,776 parameters. Training used Adam at 0.001, batch size 16 and 500 updates. The [single full run](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/46258735586) at commit `361328351209034c0e6dac370de5db302605badf` used macOS 15.8.2 arm64 on Apple M1 (Virtual), image macos15 20261123.0558.1, Python 3.13.15 and PyTorch 2.15.0.

Greedy decoding from BOS used a causal mask and stopped at EOS or 128 new tokens. All twelve models evaluated the same 1,014 validation captions in the frozen order. The [six-pair audit](pair-check.md#baseline-observations-and-extension-pairs) verified matching batch order, exposure, configs except heads, and scoring signatures. Case-sensitive SacreBLEU 2.6.0 with 13a tokenization exactly reproduced all twelve scores from archived predictions and frozen references.

The Transformer encodes the English sentence, then generates the German sentence autoregressively. Encoder self-attention relates English tokens; masked decoder self-attention uses only the available German prefix; cross-attention lets the decoder use the encoded source. A head produces its own query–key weighting of values. Splitting fixed width into eight heads changes the number and dimension of those weightings without changing the parameter count in this comparison. The reused implementation uses pre-normalization; the original paper normalizes after residual addition. Both of our head counts use the same implementation.

## 3. Results: archived Run #3

In archived Run #3, eight heads scored higher in each of the six matched comparisons and lowered validation negative log-likelihood (NLL) in each. For 5,000 sentence pairs, mean BLEU ± sample SD was **5.13 ± 1.22** for one head and **6.70 ± 0.50** for eight. At 2,500 pairs, it was **6.25 ± 1.23** and **7.21 ± 0.88**, respectively. The table uses the gain within each seed, not the difference of rounded group means.

| Seed | 5,000 pairs: ΔBLEU | 2,500 pairs: ΔBLEU | Change (2,500 − 5,000) |
|---:|---:|---:|---:|
| 11 | +1.06 | +0.98 | -0.08 |
| 22 | +2.44 | +1.72 | -0.72 |
| 33 | +1.19 | +0.20 | -0.99 |
| **Mean** | **+1.56** | **+0.97** | **-0.60** |
| Sample SD | 0.76 | 0.76 | — |
| 8-head wins | 3/3 | 3/3 | — |

: Table 1. Archived Run #3: eight-head minus one-head validation BLEU; the last column subtracts the 5,000-pair gain from the 2,500-pair gain. Calculations use unrounded metrics.

![Figure 1. Archived Run #3 validation BLEU on the 1,014-sentence Multi30k validation set, scored with case-sensitive SacreBLEU 13a, by training size, head count and training seed. Each bar is one model's greedy-decode score, so a seed's paired gain is the difference between the two bars that share that seed.](full/validation_bleu.png){width=94%}

Mean validation NLL for one and eight heads was **4.1145** and **4.0639** at 5,000 pairs, and **4.1800** and **4.1288** at 2,500. The [complete results](summary.md), [reported run metrics](full/runs.csv), [paired changes](full/paired.csv), and [integration check](integration-check.md) link the numbers to the saved evidence.

## 4. Analysis of discrepancies

On the WMT English–German development set (newstest2013), the paper reports 24.9 BLEU for one head and 25.8 for eight, a gain of 0.90. In archived Run #3, mean paired gains were 1.56 BLEU at 5,000 pairs and 0.97 at 2,500. At both sizes the sample standard deviation of the three paired gains was 0.76 BLEU. Seed 22 produced the largest gain at both sizes. Differences in corpus, model width and training budget limit direct comparison of the gain magnitudes. [Original paper, Table 3](https://arxiv.org/pdf/1706.03762#page=9) · [Per-seed results](summary.md)

| Corpus and evaluation set | 1 head | 8 heads | Paired gain |
|---|---:|---:|---:|
| WMT newstest2013 (paper, Table 3) | 24.9 | 25.8 | +0.90 |
| Multi30k valid, 5,000 pairs (ours) | 5.13 | 6.70 | +1.56 |
| Multi30k valid, 2,500 pairs (ours) | 6.25 | 7.21 | +0.97 |

: Table 2. Reported values side by side. The paper reports one decode per setting; our figures are the mean over seeds 11, 22 and 33, and the gain column is the mean of the three paired gains, not the difference of the two rounded means.

Against the paper's 0.90 gain, our mean gain is 0.66 BLEU higher at 5,000 pairs and 0.07 higher at 2,500. Using the paper's gain as the denominator, the descriptive relative difference is +74% and +7% respectively, calculated before display rounding. The distance is expected: the paper uses WMT data, a six-layer model and beam search, while we use Multi30k, one encoder and one decoder layer, greedy decoding and 500 updates, so these percentages describe how far our setting sits from theirs rather than an improvement on their model.

### Scope of the checks

Within each size and seed, the training digests and counts agree. A fixed step budget allows repeated exposures to a smaller pool of captions. The three seeds are limited evidence for a general claim about head count. Independent rescoring verifies BLEU, while NLL was checked against the saved metrics only.

The paper used far more training data and updates, a deeper model, and beam search. We use Multi30k, a one-layer model on each side, greedy decoding, and 500 updates. We reproduce the direction of the head-count result, not the original BLEU benchmark or a claim that eight is the optimal number of heads.

T2 reviewed two exact outputs from the 5,000-pair seed-11 models in archived Run #3. In `valid-00001`, both outputs use *spielt* (plays), while the reference uses *schläft* (sleeps). In `valid-00009`, neither mentions the mountain bike; the eight-head output uses *hält* (holds) but fails to identify the object. These examples illustrate errors in individual sentences, not a statistical comparison. See the appendix and the [T2 translation audit](t2-week5-review.md#report-correction-and-appendix).

## 5. Extension: smaller training pool

We repeated the matched comparison on one fixed 2,500-pair subset with the original tokenizer, identical validation set, common training seeds, and the same 500-update budget. In archived Run #3, the gain stayed positive at every seed but shrank by 0.08, 0.72, and 0.99 BLEU at seeds 11, 22, and 33, respectively. The average decrease was 0.60 BLEU before rounding. This is an empirical robustness check of the published head-count comparison, not a proposed change to the Transformer architecture.

The smaller pool also changed exposure. The logged counts were 7,992 examples at 5,000 pairs and 7,964 at 2,500, approximately **1.60** and **3.19** exposures per distinct pair on average. Thus the study cannot isolate the effect of fewer distinct examples from the effect of more repeat exposures under the fixed update budget. The increase in absolute BLEU for both head counts on the smaller subset does not establish either factor as the cause. The [extension audit](pair-check.md#extension-audit) and [per-seed extension data](full/extension.csv) support these comparisons.

### Independent clean-checkout rerun

T1 trained all 12 models in [GitHub Codespaces](reproduction-log.md) from commit `76da9a5` (Linux x86-64, Python 3.14.2), compared with archived Run #3 (macOS arm64, Python 3.13.15). The data manifests, model settings and SacreBLEU signature matched. Within each run, batch order and exposure matched across each head-count pair. Absolute scores did not reproduce exactly: the maximum per-model BLEU difference was 0.83. Platform, Python and the PyTorch build varied together, so this comparison does not isolate the source of the drift.

| Environment | 5,000 pairs: mean gain | 2,500 pairs: mean gain | Change (2,500 − 5,000) |
|---|---:|---:|---:|
| Archived Run #3, macOS | +1.5650 | +0.9652 | −0.60 |
| Independent rerun, Linux | +0.8693 | +1.2542 | +0.38 |

: Table 3. Mean paired BLEU gains (8 heads minus 1 head) in the two environments. Eight heads won 3/3 seeds at both sizes in both runs. Changes are calculated before display rounding.

In the independent rerun, the gain changed by +1.14, +0.54 and −0.52 BLEU across the three seeds. The mean change reversed sign between environments. With three seeds, one fixed smaller subset and no prespecified significance test, we report the direction of the smaller-pool effect as unresolved.

## 6. Conclusion

Eight heads outscored one head in all six matched comparisons in both runs, reproducing the direction of the paper’s one-versus-eight-head result at our reduced scale. Halving the training pool changed the mean eight-head advantage by −0.60 BLEU in archived Run #3 and +0.38 BLEU in the independent rerun. The direction of the smaller-pool effect did not reproduce. This comparison is limited to three training seeds and one fixed subset. A larger follow-up could compare more seeds in a controlled environment and vary distinct training examples and exposure separately.

## Contributions and disclosure

- **T1:** Documented the training data and tokenizer, prepared and checked the smaller subset, and independently reran all 12 models from a clean checkout. [Rerun log](reproduction-log.md). [Data checks](data-check.md) · [Results](summary.md).
- **T2:** Documented the model and evaluation, ran the measured workflow, and audited the matched pairs and exact Run #3 translations. [Translation audit](t2-week5-review.md). [Model and pair audit](pair-check.md) · [Measured workflow](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/46258735586).
- **T3:** Documented the study decision, checked the archived results against the reported gains, and integrated the report and repository documentation. [Decision note](plan.md) · [Integration check](integration-check.md) · [Report verifier](../../scripts/check_report_gains.py).

**AI assistance:** ChatGPT helped draft and edit the report and implement and test the verification script. Training results come from the archived GitHub Actions run and T1’s independent rerun. The team is responsible for reviewing the text, code, citations and final submission.

## References and reproducibility

1. Vaswani, A. et al. (2017). [*Attention Is All You Need*, Table 3(A)](https://arxiv.org/abs/1706.03762). NeurIPS.
2. Elliott, D. et al. (2016). [*Multi30K: Multilingual English-German Image Descriptions*](https://aclanthology.org/W16-3210/). Workshop on Vision and Language.
3. Post, M. (2018). [*A Call for Clarity in Reporting BLEU Scores*](https://aclanthology.org/W18-6319/). WMT.
4. Rush, A. [*The Annotated Transformer*](https://github.com/harvardnlp/annotated-transformer). See the repository’s [upstream attribution and license](../../README.md#original-code-and-license).
5. [Measured GitHub Actions run #3](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/46258735586) and the repository’s [reproduction entry point](../../README.md#verify-the-week-4-report).

## Appendix: archived Run #3 translation examples

These are the exact saved 5,000-pair, seed-11 predictions documented in [T2’s audit](t2-week5-review.md#report-correction-and-appendix).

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
