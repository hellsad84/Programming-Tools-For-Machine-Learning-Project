# Week 4 report outline

## Introduction and claims

We repeat one row of Table 3(A) in Vaswani et al. (2017): with model width, data and update budget fixed, does eight attention heads translate better than one? Our version is much smaller than the paper's, so the question is whether the direction of the difference survives a change of seed, not whether its size matches the paper.

## Reproduction setup

T1: We use Multi30k task 1, English to German (revision 2cc0f2d), cut down to 5,000 training pairs so the run fits a CPU budget. Validation is 1,014 pairs and is the only split we score on. Test is 1,000 pairs and we do not score it. The extension keeps validation, test and the tokenizer fixed and changes only the number of distinct training pairs: the 5,000 training IDs are sorted, 2,500 of them are sampled without replacement with subset seed 11, and the rows keep their original parent order. The tokenizer is SentencePiece with a 4,000-token vocabulary trained on the original 5,000 pairs, so both data sizes use the same vocabulary and the same held-out split. See the [data check](data-check.md).

### T2: model, environment and evaluation

We used an encoder-decoder Transformer with one layer per side, model width 128, feed-forward width 256 and dropout 0.1. Each attention module used one head of width 128 or eight heads of width 16. Both concatenate to width 128. All six baseline models recorded 1,871,776 parameters. Training used Adam at 0.001, batch size 16, 500 updates and four CPU threads. The [model diagram](pair-check.md#model-diagram) shows the attention paths.

The [earlier baseline job](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/46128390884) ran on macOS 15.8.2, arm64, Apple M1 (Virtual), image `macos15 20261123.0558.1`, with Python 3.13.15 and PyTorch 2.15.0. These values and the [measured commit](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/commit/4ebac33e3816cf84a7251ae3e63aa558b5a94c57) were checked in its downloaded artifact. The full two-size job and its environment record are pending.

Evaluation used greedy decoding from BOS with a causal mask, EOS stopping and a 128-token cap. German references were used for scoring and teacher-forced NLL. Each model evaluated all 1,014 validation captions in matching order. An independent calculation using the archived predictions and frozen references reproduced all six baseline BLEU scores exactly with case-sensitive SacreBLEU 2.6.0 and 13a tokenization. The [paired audit](pair-check.md#baseline-observations) records the comparisons and their scope.

## Results

Six runs finished one after another in a single job on one machine. At 5,000 pairs, eight heads scored higher on all three seeds: BLEU 6.70 ± 0.50 against 5.13 ± 1.22, validation NLL 4.0639 ± 0.0040 against 4.1145 ± 0.0251. The six rows, the seed averages and the per-seed gains are in [summary.md](summary.md).

## Analysis of discrepancies

The paper reports +0.90 BLEU for eight heads on WMT14 English-German. Our mean paired gain is +1.56. The two numbers are not comparable: the paper's model is full size, trained far longer, scored on a different test set and averaged over a different number of runs. Our spread is also wide, with a sample SD of 0.76 and per-seed gains between 1.06 and 2.44, and most of that spread comes from one weak one-head run at seed 22. The direction repeated in our runs; the size did not settle.

### T2: audit-supported limitation

The six baseline metrics and final training logs each report 7,992 examples over 500 updates. Multiplying the nominal batch size by the step budget gives 8,000 slots, so a repetition estimate must use the observed count for each condition. Batch digests match within all three baseline seeds, but the artifact does not include the full per-update training ID trace. The observed baseline gains span +1.06 to +2.44 BLEU across three seeds. The effect of reducing the training set to 2,500 pairs remains unmeasured in the required full run.

## Extension

T2 audit status: The three signed changes in paired gain will come from the same full run's `extension.csv`. All three are pending. See the [extension audit](pair-check.md#extension-audit).

T1: At 500 updates with batch size 16 the model draws 8,000 examples. With 5,000 distinct pairs that is 1.6 passes over the data, with 2,500 pairs it is 3.2 passes, so each caption in the smaller subset comes up about twice as often in the same number of updates. The 2,500-pair run is not only using fewer distinct pairs, it also repeats them more, which gives the model more chances to fit the same sentences.

## Conclusion

In this setup eight heads beat one head on all three seeds and on both metrics, but the size of the gain is not pinned down well enough to compare with the paper's figure.
