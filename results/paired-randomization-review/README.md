# Paired randomization and Holm-adjusted BLEU results

Use the three seed artifacts from [Innovation #2](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/49084000196) and the abcde-A artifact from [independent ABCDE matrix #4](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/49110840470). Extract the three innovation seed directories into one runs/innov directory. Keep the base models in their original batches. With NumPy and sacrebleu==2.6.0 installed, run:

    python paired_randomization.py --innov runs/innov --abcde runs/abcde --out paired-results.csv

The script verifies all 27 input runs against the recorded corpus BLEU, shared sentence IDs, references, manifest, seeds, update budget and beam width. BLEU differences are system minus reference, averaged over the three fixed training seeds. For each randomization, independently swap the two systems' translations for each sentence with probability 0.5, using the same swap across seeds. Recompute corpus BLEU from sentence-level sufficient statistics. Use 9,999 swaps of the full corpus (RNG seed 1214) and the two-sided Monte Carlo p-value (1 + number of absolute randomized differences at least as large as the absolute observed difference) / 10,000.

Apply Holm to the two primary BLEU contrasts together and separately to the seven secondary BLEU contrasts together. Primary chrF rows are descriptive direction checks. Corpus intervals use 1,000 paired sentence bootstrap samples shared across seeds (RNG seed 1213); seed intervals use three paired differences and t=4.303. These intervals summarize different sources of variability.

Suggested report wording: At total width 64, four heads scored 0.72 BLEU below one head on average (paired sentence bootstrap 95% CI [-1.12, -0.30]; Holm-adjusted randomization p = 0.0016). At total width 128, the mean four-head advantage was 0.11 BLEU (95% CI [-0.26, 0.50]; adjusted p = 0.5613). The descriptive seed-level interval at width 64 included zero. The two within-width tests do not directly test a head-count-by-width interaction.
