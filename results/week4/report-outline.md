# Week 4 report outline

## Introduction and claims

We repeat one row of Table 3(A) in Vaswani et al. (2017): with model width, data and update budget fixed, does eight attention heads translate better than one? Our version is much smaller than the paper's, so the question is whether the direction of the difference survives a change of seed, not whether its size matches the paper.

## Reproduction setup

T1: We use Multi30k task 1, English to German (revision 2cc0f2d), cut down to 5,000 training pairs so the run fits a CPU budget. Validation is 1,014 pairs and is the only split we score on. Test is 1,000 pairs and we do not score it. The extension keeps validation, test and the tokenizer fixed and changes only the number of distinct training pairs: the 5,000 training IDs are sorted, 2,500 of them are sampled without replacement with subset seed 11, and the rows keep their original parent order. The tokenizer is SentencePiece with a 4,000-token vocabulary trained on the original 5,000 pairs, so both data sizes use the same vocabulary and the same held-out split. See the [data check](data-check.md).

### T2: model, environment and evaluation

Both models use one encoder layer and one decoder layer at width 128, feed-forward width 256 and dropout 0.1. The shared 4,000-piece vocabulary does not imply shared embedding weights. One head has width 128; eight heads each have width 16, with concatenation restoring width 128. See the [model diagram](pair-check.md#model-diagram). All six published baseline metrics record 1,871,776 parameters. Training uses Adam at 0.001, 500 updates, batch size 16 and four CPU threads; the [fixed configuration](../../configs/week2_cpu.json) records the remaining optimizer settings.

The [existing baseline run #1](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/46128390884), commit `4ebac33e3816cf84a7251ae3e63aa558b5a94c57`, trained six 5,000-pair models. The team [summary](summary.md) reports macOS 15.8.2, Apple M1 ARM64, Python 3.13.15 and PyTorch 2.15.0; those environment statements have not been independently checked against `runner.txt` and `packages.txt` in this audit. The [workflow](../../.github/workflows/reproduce-heads.yml) requests macOS 15 ARM64 and Python 3.13.15. The planned complete study must train both sizes in one job; its run URL, commit, exact runner image and installed package records are **PENDING**.

Decoding is greedy in evaluation mode, with a causal target mask, BOS initialization, EOS stopping and at most 128 new tokens. PAD and BOS cannot be emitted as next tokens. German references are used for scoring and teacher-forced NLL, not generation inputs. BLEU is case-sensitive corpus SacreBLEU with 13a tokenization; the six saved signatures agree. Validation NLL is averaged over non-PAD target tokens. Every published baseline metric records all 1,014 validation captions, `split=valid` and `timing_subset_only=false`.

The [partial pair audit](pair-check.md#baseline-observations) confirms matching recorded training batch digests, example/token counts, manifests and scoring signatures within each existing baseline seed. It also verifies CSV arithmetic against those published metrics. Complete resolved configurations, actual validation ID order and independent prediction rescoring remain **PENDING**. The six old baseline models must not be combined with a separate later extension job; the final table must use all twelve fresh models from one successful full-study job.

## Results

Six runs finished one after another in a single job on one machine. At 5,000 pairs, eight heads scored higher on all three seeds: BLEU 6.70 ± 0.50 against 5.13 ± 1.22, validation NLL 4.0639 ± 0.0040 against 4.1145 ± 0.0251. The six rows, the seed averages and the per-seed gains are in [summary.md](summary.md).

## Analysis of discrepancies

The paper reports +0.90 BLEU for eight heads on WMT14 English-German. Our mean paired gain is +1.56. The two numbers are not comparable: the paper's model is full size, trained far longer, scored on a different test set and averaged over a different number of runs. Our spread is also wide, with a sample SD of 0.76 and per-seed gains between 1.06 and 2.44, and most of that spread comes from one weak one-head run at seed 22. The direction repeated in our runs; the size did not settle.

### T2: audit-supported limitation

The available evidence establishes agreement of recorded metric fields, not independent confirmation of the actual batch contents, validation order or predictions. Config/ID/output-hash artifacts and independent BLEU rescoring are still required. Three seeds and 500 updates in this small Multi30k validation setup support only a limited claim; they do not establish a general advantage or reproduce WMT conditions. The published baseline counters record 7,992 examples per model, so `500 x 16 = 8,000` is a nominal budget rather than an exact observed exposure count; the Extension repetition figures need T1 to reconcile them with actual counters. The 2,500-pair formal run and the three extension gain changes remain pending.

## Extension

T2 audit status: The three per-seed extension gain changes are **PENDING** until `extension.csv` from the complete same-job study is available. See the [extension audit](pair-check.md#extension-audit). T1 authors the final Extension result and data-size interpretation under the revised brief.

T1: At 500 updates with batch size 16 the model draws 8,000 examples. With 5,000 distinct pairs that is 1.6 passes over the data, with 2,500 pairs it is 3.2 passes, so each caption in the smaller subset comes up about twice as often in the same number of updates. The 2,500-pair run is not only using fewer distinct pairs, it also repeats them more, which gives the model more chances to fit the same sentences.

## Conclusion

In this setup eight heads beat one head on all three seeds and on both metrics, but the size of the gain is not pinned down well enough to compare with the paper's figure.
