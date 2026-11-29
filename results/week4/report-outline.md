# Week 4 report outline

## Introduction and claims

We study the one-head and eight-head settings from Table 3(A) of Vaswani et al. (2017). With model width and training budget fixed, do eight heads give higher English–German validation BLEU across three training seeds? We test this on 5,000 Multi30k sentence pairs, then repeat the comparison on a fixed subset of 2,500 to see how the advantage changes. [Experiment plan](plan.md)

T1: 2260032281
T2: 2260032786
T3: 2260032323

## Reproduction setup

T1: We use Multi30k task 1, English to German (revision 2cc0f2d), cut down to 5,000 training pairs so the run fits a CPU budget. Validation is 1,014 pairs and is the only split we score on. Test is 1,000 pairs and we do not score it. The extension keeps validation, test and the tokenizer fixed and changes only the number of distinct training pairs: the 5,000 training IDs are sorted, 2,500 of them are sampled without replacement with subset seed 11, and the rows keep their original parent order. The tokenizer is SentencePiece with a 4,000-token vocabulary trained on the original 5,000 pairs, so both data sizes use the same vocabulary and the same held-out split. See the [data check](data-check.md).

### T2: model, environment and evaluation

The [model diagram](pair-check.md#model-diagram) shows a one-layer encoder and decoder at width 128 and feed-forward width 256, with dropout 0.1. One head of width 128 and eight heads of width 16 both give width 128 after concatenation. All twelve models recorded 1,871,776 parameters. Training used Adam at 0.001, batch size 16 and 500 updates. The [single full run](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/46258735586) at commit `361328351209034c0e6dac370de5db302605badf` used macOS 15.8.2 arm64 on Apple M1 (Virtual), image macos15 20261123.0558.1, Python 3.13.15 and PyTorch 2.15.0.

Greedy decoding from BOS used a causal mask and stopped at EOS or 128 new tokens. All twelve models evaluated the same 1,014 validation captions in the frozen order. The [six-pair audit](pair-check.md#baseline-observations-and-extension-pairs) verified matching batch order, exposure, configs except heads, and scoring signatures. Case-sensitive SacreBLEU 2.6.0 with 13a tokenization exactly reproduced all twelve scores from archived predictions and frozen references.

## Results

Twelve runs finished one after another in a single job on one machine, six at each data size. Eight heads scored higher on all six pairs. At 5,000 pairs, BLEU was 6.70 ± 0.50 against 5.13 ± 1.22 and validation NLL 4.0639 ± 0.0040 against 4.1145 ± 0.0251. At 2,500 pairs, BLEU was 7.21 ± 0.88 against 6.25 ± 1.23 and validation NLL 4.1288 ± 0.0110 against 4.1800 ± 0.0177. The mean paired gain fell from 1.56 to 0.97 BLEU. The twelve rows, the seed averages and the per-seed gains are in [summary.md](summary.md), and the [figure](full/validation_bleu.png) shows the BLEU comparison.

## Analysis of discrepancies

On the WMT English–German development set (newstest2013), the paper reports 24.9 BLEU for one head and 25.8 for eight, a gain of 0.90. Our mean paired gains were 1.56 BLEU at 5,000 pairs and 0.97 at 2,500. At both sizes the sample standard deviation of the three paired gains was 0.76 BLEU. Seed 22 produced the largest gain at both sizes. Differences in corpus, model width and training budget limit direct comparison of the gain magnitudes. [Original paper, Table 3](https://arxiv.org/pdf/1706.03762#page=9) · [Per-seed results](summary.md)

### T2: audit-supported limitation

Within each size and seed, the training digests and counts agree. A fixed step budget allows repeated exposures to a smaller pool of captions. The three seeds are limited evidence for a general claim about head count. Independent rescoring verifies BLEU, while NLL was checked against the saved metrics only.

## Extension

T2 audit: All three signed changes were negative (seeds 11, 22 and 33). See the [measured extension audit](pair-check.md#extension-audit) for the values.

T1: At 500 updates with a nominal batch size of 16, each model saw 7,992 examples in the 5,000-pair condition and 7,964 in the 2,500-pair condition. That amounts to about 1.60 and 3.19 passes over each training pool, respectively. Average validation BLEU rose for both models on the smaller subset, while the advantage of eight heads fell. The paired gain changed by −0.08, −0.72 and −0.99 BLEU at seeds 11, 22 and 33, a mean decrease of 0.60. The design changes both the number of distinct captions and their average exposure, so their individual effects remain uncertain.

## Conclusion

Eight heads gave higher validation BLEU and lower validation NLL in all six matched comparisons. This reproduces the direction of the paper’s one-head versus eight-head result under our reduced-scale conditions. Halving the training pool reduced the BLEU advantage at every seed, by 0.60 BLEU on average. This extension covers three training seeds and one fixed subset. [Integration check](integration-check.md)

### T3: experiment verification and reporting

After the 5,000-pair baseline was available, T3 documented the decision to compare one head with eight heads at both training sizes. T3 checked the archived metrics against the job log and results table and verified the paired BLEU gains. At seed 11, the saved eight-head BLEU scores matched the reported values of 6.7522 for 5,000 pairs and 8.2164 for 2,500 pairs. T3 updated the README with the results and compared them with the original paper in this report. [Experiment decision](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/commit/767c320e2795cef073ceb1b2708ebecc04218405) · [Integration check](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/commit/449087d65039274a379f7f1908b62870927b6d59) · [README update](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/commit/6b5a7f783bb4f7689c9d8d69af1bc12f6330580f)
