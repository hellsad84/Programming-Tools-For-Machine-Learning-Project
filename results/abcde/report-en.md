# Which Transformer design choices improve translation at reduced scale?

A reduced-scale reproduction of Tables 1–3 in Attention Is All You Need<br>
赵晟凯<br>
田锐<br>
黄天恩<br>
14 December 2026

## Abstract

Reduced scale is not a neutral convenience: it can reverse the ranking of design choices. We reproduce the complexity, parameter, and architecture claims behind Tables 1–3 of Attention Is All You Need using English–German Multi30K captions, CPU training, and three seeds. The qualitative complexity ordering and parameter counts reproduce, but the 8-head advantage is budget-dependent: eight heads win all six comparisons in the 500-update pilot, whereas a 3,000-update matrix favors one layer and gives 18.90 BLEU for one head versus 18.08 for eight. A width-matched extension is suggestive at total width 64 (four heads minus one: −0.72 BLEU; sentence interval [−1.12, −0.30]; training-seed interval [−1.72, +0.28]) and inconclusive at width 128. Overall, the paper is partially reproduced. The repository provides the 123 training runs (24 pilot, 99 expanded), frozen data, and the per-exhibit verification paths indexed in Table 14.

## 1 Introduction and claims

We assess three claims from the paper. C1 is the per-layer length-complexity ordering in paper Table 1: self-attention has steeper per-layer growth than recurrence and convolution. C2 is that the paper's parameter and training-cost accounting is reproducible at reduced scale, including the parameter saving from weight sharing (paper §3.4, Table 2, and the parameter column of Table 3). C3 is that the attention, regularization, and positional choices in paper Table 3 (rows A, B, D, and E) change development BLEU in the reported directions.

Sections 3–4 test C1 and C2 with timing and cost measurements; Section 5 tests C3 with the matrix rows that correspond to paper Table 3, and its depth/width series are additional. The width-matched head experiment in Section 6 is our primary extension. The depth and capacity analyses in Section 8 are additional, not a second extension. Table 12 gives the claim-level verdicts. [1, 4–11]

In our 500-update pilot, eight attention heads beat one in all six paired comparisons (two pool sizes × three seeds), and a clean rerun on another machine repeated the pattern. When we expanded the training budget and changed the model, decoder, and optimizer, one head scored 18.90 BLEU and eight scored 18.08. Higher BLEU means greater overlap with reference translations. [4–6]

The evidence base contains 24 pilot training runs (12 models in Run 3 and 12 in the clean rerun) and 99 expanded runs: 42 matrix runs, 42 independent matrix retrainings, and 15 extension runs. All translation scores use the same validation data and the same three seeds. [4–10]

The highest mean BLEU came from a model with one encoder layer and one decoder layer. It scored 22.08 in the matrix and 22.04 in the independent rerun. For the width-matched extension, the four-minus-one contrast at total width 64 is −0.72 BLEU; the sentence interval [−1.12, −0.30] excludes zero, but the descriptive training-seed interval [−1.72, +0.28] includes zero. At width 128 the contrast is +0.11 and inconclusive. Section 8.3 compares one and three layers. [6, 9–11]

## 2 Reproduction setup

The data are Multi30K Task 1 at revision 2cc0f2d. We removed one training source that also appears in held-out data and three duplicate pairs from 29,000 training rows, leaving 28,996. We sampled 5,000 pairs with seed 11; the 2,500-pair pilot subset keeps parent order. A shared SentencePiece BPE tokenizer with 4,000 pieces was fitted once on the 5,000-pair sample and reused everywhere. Every model was evaluated on the same 1,014 validation pairs; the 1,000 test pairs remain unused. No pretrained weights were used: all models were initialized from scratch. [2, 4]

The 500-update pilot and the 3,000-update matrix both pair models by seed and share validation IDs; we compare changes within each study. The paper used WMT newstest2013 for its development results. Its WMT test scores, full-scale GPU training and parsing experiments are outside our scope, so the paper row in Table 2 is a full-scale reference only; we compare effect directions and relative effects, not absolute BLEU levels. The paper's Table 3 ablations used one checkpoint, as did ours; its headline Table 2 averaged checkpoints. [1, 4]

### Starting code and execution

We adapted selected model and batch definitions from Harvard NLP's MIT-licensed Annotated Transformer, upstream commit debc9fd. The adapted module is starter_core.py. Principal modified or added files are week2/data_pipeline.py, week2/model_variants.py, week2/train.py, week2/decode.py, week2/evaluate.py, experiment_matrix.py, innov_matrix.py, and the reporting scripts under report-figures/. The evidence base is the project repository at https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project, release v2.2 (6f9b0927), with provenance corrections on main at 9349887c. The MIT notice and the starting-code record docs/starting_code.md are retained. [2, 3, 5, 6]

The pilot ran on a virtual Apple M1 under macOS with Python 3.13.15; its clean rerun ran on Linux x86-64 in GitHub Codespaces with Python 3.14.2. Both used PyTorch 2.15.0. The 42-run matrix ran on Ubuntu CPU GitHub Actions runners with four threads per job; timing used four threads, and the two-thread throughput retest used two. The pinned environment is PyTorch 2.15.0, NumPy 2.5.4, SentencePiece 0.2.3, and SacreBLEU 2.6.0. No GPU was used. Training runs used seeds 11, 22 and 33; the sample used seed 11, and sentence inference used seeds 1213 and 1214. [4–8]

**Pilot.** The 500-update head-count study used two head counts × two training pools × three seeds = 12 models per environment, originally Run 3 on the M1 machine, for 24 training runs across the two environments. **Matrix.** The 3,000-update, 14-configuration study at seeds 11, 22 and 33 (42 runs; archive 1d4c70a0) was independently repeated in full as matrix #4 (42 runs; 2629be00). **Extension F.** The width-matched head experiment contains five configurations × three seeds = 15 runs (f8a34663). **Benchmarks.** Timing and cost measurements are labelled separately. The expanded evidence base therefore contains 42 + 42 + 15 = 99 training runs; with the pilot it contains 123. The independent matrix repeats the same seeds and adds no new seed values. Table 1 records the setting deviations and their reasons. [4, 6, 9, 10]

Sections 3–5 report the main reproduction, Section 6 isolates the primary extension, and Sections 7–8 provide metric definitions and additional controlled analyses.

### 2.1 Transformer architecture and optimization

### From English words to German predictions

We split each caption into subword tokens and add a position signal to each embedding. The encoder lets every source token attend to other source tokens. In the decoder, a causal mask hides future German tokens. Cross-attention then uses the German prefix to retrieve information from the English sentence. A feed-forward layer transforms each position separately. [1, 3, 5]

$$
A(Q,K,V) = \operatorname{softmax}(\frac{Q{K}^{T}}{\sqrt{{d}_{k}}} + M)V
$$

Each query Q scores the available keys K. Dividing by the square root of the key width keeps larger dot products from overwhelming softmax. The mask M suppresses blocked positions. Each row of weights mixes the value vectors V. Separate heads can learn different weightings.

$$
{H}_{i} = A(Q{{W}_{i}}^{Q}, K{{W}_{i}}^{K}, V{{W}_{i}}^{V})\qquad Y = \operatorname{Concat}({H}_{1}, \ldots , {H}_{h}){W}^{O}
$$

For h heads of value width dᵥ, concatenation has width h × dᵥ. The output projection maps it back to the residual stream. At width 128, eight heads each carry 16 values. Four carry 32. This changes the partition even when the parameter count stays fixed.

### Optimization and regularization

We normalize inputs before each residual sublayer. Adam adapts each weight’s update using running gradient moments (β₁ = 0.9, β₂ = 0.98, ε = 10⁻⁹). We clip the gradient norm at 1. The learning rate rises for 400 steps and then decays, so early updates start small. [5] Figure 1 plots this schedule.

$$
\eta (t) = 0.25 {d}^{-1/2} \min({t}^{-1/2}, t \times  {400}^{-3/2})
$$

![schedule](figures-en/schedule.png)

**Figure 1.** Configured Noam schedule for steps 1–3,000. The peak falls from 0.001105 to 0.000781 when model width d doubles. [5]

Dropout randomly removes activations during training. Label smoothing assigns 90% of the target mass to the correct token and spreads the other 10% uniformly across all 4,000 entries. This reduces the incentive to assign near certainty to a single reference word.

### **2.2 Experimental settings and 500-update pilot results**

Table 1. Experiment settings and deviations. Layer counts apply to both encoder and decoder; the final column gives the reason for each deviation. [1, 4, 5]

| **Setting** | **Paper base** | **Pilot (500 updates)** | **Matrix (3,000 updates)** | **Reason for deviation** |
| --- | --- | --- | --- | --- |
| Data | WMT 2014 EN–DE, ≈4.5M pairs | Multi30K train, 5,000 or 2,500 | Multi30K train, 5,000 | CPU budget; public small corpus |
| Tokenizer | shared BPE, ≈37k | shared BPE, 4,000 | same | vocabulary fit to sampled pool |
| Validation / test | newstest2013 / newstest2014 | 1,014 validation; 1,000 test reserved | same | shared evaluation; test unused |
| Normalization | post-norm | pre-norm | pre-norm | implementation choice |
| Layers / width / FFN | 6 / 512 / 2,048 | 1 / 128 / 256 | 3 / 128 / 512 | sized to CPU budget |
| Adam β₂ / ε | 0.98 / 10⁻⁹ | 0.999 / 10⁻⁸ | 0.98 / 10⁻⁹ | pilot defaults; matrix matches paper |
| Updates / batch | 100k / ≈25k tokens | 500 / 16 pairs | 3,000 / 16 pairs | fixed-step budget, two scales |
| Learning rate | 4,000 warmup steps | fixed 0.001 | 400 Noam warmup | pilot simplification; matrix follows paper |
| Smoothing / dropout | 0.1 / 0.1 | 0 / 0.1 | 0.1 / 0.1 | pilot isolates head count |
| Decoder | beam 4 | greedy | beam 4 | pilot simplification; matrix matches paper |
| Parameters | ≈65M, tied | 1,871,776, untied | 2,929,056, untied | weight tying benchmarked separately |
| Hardware | 8 × P100 GPUs | virtual Apple M1; Linux CPU | Ubuntu CPU runners | no GPU budget |

Table 2. Development BLEU by head count in the 500-update pilot. The paper row is a full-scale WMT newstest2013 reference and is not an absolute-level comparison with our reduced Multi30K setting. Project values show mean ± sample SD over seeds 11, 22 and 33; the final column uses paired differences before rounding. [1, 4]

| **Experiment and training pool** | **1 head** | **8 heads** | **8 − 1 gain** |
| --- | --- | --- | --- |
| Paper, WMT newstest2013 | 24.9 | 25.8 | +0.90 |
| Pilot, 5,000 pairs | 5.13 ± 1.22 | 6.70 ± 0.50 | +1.56 ± 0.76 |
| Pilot, 2,500 pairs | 6.25 ± 1.23 | 7.21 ± 0.88 | +0.97 ± 0.76 |
| Pilot rerun, 5,000 pairs | 5.73 ± 1.02 | 6.60 ± 0.35 | +0.87 ± 0.73 |
| Pilot rerun, 2,500 pairs | 6.11 ± 1.34 | 7.37 ± 0.92 | +1.25 ± 0.99 |

![paired heads](figures-en/paired-heads.png)

**Figure 2.** Paired gains on 5,000 pairs. Above zero favors eight heads. At seed 22, the archived 500-step gain was 6.1717 − 3.7283 = 2.4434 BLEU. The expanded comparison reversed at two seeds. [4, 6]

In the pilot, all six paired comparisons favored eight heads in each environment (Table 2; Figure 2). The smaller-pool minus larger-pool effect changed sign across environments, from −0.60 to +0.38.

We sampled the subset once and kept the original tokenizer. With 500 updates, average exposure rose from 7,992/5,000 ≈ 1.60 to 7,964/2,500 ≈ 3.19 passes. Pool size and repetition changed together. The two pilot environments also differed in processor, software build and Python version.

## 3. Results: sequence length and computational complexity

In a recurrent layer, each position waits for the previous hidden state. Global self-attention scores every pair of positions in parallel. Doubling the sequence length therefore quadruples the number of scores, even though any two tokens can communicate in one layer. These two properties explain why operation counts alone cannot predict elapsed time. [1, 7]

![latency](figures-en/latency.png)

**Figure 3.** Forward and backward time per layer on the archived Ubuntu CPU runner. Both axes use logarithmic scales. Each point is the median of 20 measurements after five warmups. Batch size was one, with width 128 and four threads. [7]

Table 3. Measured time slopes on the same three lengths, 256, 512 and 1,024 tokens. [7]

| **Layer** | **Leading work** | **Archive** | **Windows** | **Actions #4** |
| --- | --- | --- | --- | --- |
| Global attention | O(n²d) | 1.594 | 1.319 (−17.2%) | 1.624 (+1.9%) |
| Recurrent | O(nd²) | 0.923 | 0.943 (+2.2%) | 0.912 (−1.2%) |
| Convolution | O(knd²) | 0.555 | 0.555 (≈0.0%) | 0.614 (+10.7%) |
| Local attention | O(rnd) | 1.030 | 1.055 (+2.4%) | 0.963 (−6.5%) |

Here n is length and d is width. The convolution used kernel k = 3. Local attention processed blocks of r = 16 queries, attending to the current and adjacent blocks. The attention terms describe token mixing. The timed layers also include projections of order nd².

### Interpretation of the observed slopes

$$
b = \frac{\log T(1024) - \log T(256)}{\log 4}\qquad T(2n) / T(n) \approx  {2}^{b}
$$

The three lengths are equally spaced on the log axis. Figure 3 plots all seven lengths; Table 3 reports fits on the last three. The fitted slope implies roughly 3.02 times the elapsed time per doubling for global attention. At 1,024 tokens, recurrence took 2.73 times as long as attention. Convolution was fastest at all seven lengths.

The acceptance rule was an absolute relative slope change below 15%. All four Actions retests passed. Windows missed it for global attention, and 19 of 28 Windows times were within 30% of the archive. The original four-point plot includes length 128. We refit the CSVs consistently.

## 4. Results: parameter counts and computational cost

The encoder input, decoder input and vocabulary classifier each use a vocabulary-by-width matrix. Reusing one matrix for all three removes two copies. The classifier still scores every vocabulary entry, so a lower parameter count need not make each update faster. [1, 8]

### Counting the weights

Let N denote layers per stack, d model width, f feed-forward width and V vocabulary size. At full projection width, one attention module has 4d² + 4d parameters and one feed-forward module has 2df + f + d. Each encoder–decoder layer pair contains three attention modules, two feed-forward modules and five normalization layers.

$$
B = N(12{d}^{2} + 4df + 24d + 2f)
$$

$$
{P}_{tied} = B + Vd + V + 4d\qquad {P}_{untied} = {P}_{tied} + 2Vd
$$

Table 4. Counts include biases and final normalization. Only reduced models were timed. [8]

| **Model** | **N / d / f** | **Tied** | **Untied** | **GFLOPs/step** |
| --- | --- | --- | --- | --- |
| Base | 6 / 512 / 2,048 | 63,121,544 | 101,009,544 | 195.299 |
| Big | 6 / 1,024 / 4,096 | 214,286,472 | 290,062,472 | 661.182 |
| **Reduced** | **3 / 128 / 512** | **1,905,056** | **2,929,056** | **6.027** |

At V = 37,000, the tied counts differ from the paper’s rounded 65M and 213M by −2.89% and +0.60%. At V = 4,000, sharing saves 34.96%. We trained the expanded baseline untied. Exactly 21 of 42 runs used 2,929,056 parameters across the baseline and groups A and D.

### Measuring speed separately

![tying](figures-en/tying.png)

**Figure 4.** Dots show five paired throughput changes per study. Diamonds and whiskers show the mean and 95% t interval. Archive +2.15% [−8.34, +12.65]. Retest +0.78% [−1.90, +3.46]. [8]

The retest averaged 16,726 tied versus 16,600 untied tokens/s on two CPU threads. Each pair used synthetic 32-token inputs and targets, a batch of 16, five warmups and 20 timed updates. The gain averages within-pair ratios. Both intervals allow a slowdown. Figure 4 plots the five paired throughput changes per study; Table 4 reports the counts and FLOPs.

At batch one, the counted forward and backward matrix operations totaled 376,700,928 FLOPs in both cases. Table 4 scales this workload to batch 16 and excludes optimizer updates. The repeat check matched six parameter rows, two FLOP rows and all 24 cost projections. [8]

The rough estimate 6 × parameters × tokens gives about 0.98 × 10¹⁸ operations for 65M weights and 2.5 billion tokens on one side. The paper estimated 3.3 × 10¹⁸ from accelerator time and sustained throughput. These methods count work differently. Our timings cannot partition that gap. [1, 8]

## 5. Results: model variations and translation quality

We trained each of 14 configurations from scratch at seeds 11, 22 and 33. Each run used 3,000 updates, about 9.6 passes through the training pool. The decoder retained four candidate prefixes and ranked final scores by accumulated log probability divided by length raised to 0.6. We capped generation at 128 new tokens. [5, 6]

### 5.1 Head count and key width (A–B)

![heads](figures-en/heads.png)

**Figure 5.** Three-seed means and sample standard deviations. Open squares mark the eight-head baseline. Panel A changes the head partition. Panel B narrows only the query and key projections. [6]

Table 5. Validation scores and parameter counts for groups A and B. Δ is the mean paired difference from base, calculated before rounding. [6]

| **Model** | **h / key / value** | **BLEU ± SD** | **ΔBLEU** | **NLL** | **Parameters** |
| --- | --- | --- | --- | --- | --- |
| A_h1 | 1 / 128 / 128 | 18.90 ± 1.05 | +0.81 | 3.2091 | 2,929,056 |
| A_h4 | 4 / 32 / 32 | 19.01 ± 0.20 | +0.93 | 3.2134 | 2,929,056 |
| **base** | **8 / 16 / 16** | **18.08 ± 0.46** | **—** | **3.2453** | **2,929,056** |
| A_h16 | 16 / 8 / 8 | 16.68 ± 0.28 | −1.41 | 3.3057 | 2,929,056 |
| B_dk8 | 8 / 8 / 16 | 16.84 ± 1.06 | −1.25 | 3.3011 | 2,780,448 |
| B_dk4 | 8 / 4 / 16 | 14.82 ± 0.65 | −3.26 | 3.4039 | 2,706,144 |

### Comparison with the original study

Table 5 and Figure 5 report the group A and B results. The paper’s one-, four-, eight- and sixteen-head scores were 24.9, 25.5, 25.8 and 25.8. Our four-head model had the highest mean in A. Eight minus one fell from +1.56 in the 500-update pilot to −0.81 here. Training length, depth, feed-forward width, optimizer settings and decoding all changed. We cannot identify which change reversed the mean. [1, 4–6]

One head beat eight by 2.10 and 1.17 BLEU at seeds 22 and 33. At seed 11, eight heads won by 0.83. The resulting one-minus-eight gain of 0.81 has a sample SD of 1.50. Even a positive mean can conceal a reversal across seeds.

In B, reducing key width from 16 to 8 to 4 lowered BLEU at every seed relative to base. Narrower keys provide fewer coordinates to score a match, but they also require fewer parameters. This result motivates the matched comparisons in Section 6.

### 5.2 Depth, width and regularization (C–E)

With the same number of updates, shallower models consistently translated better in group C. Table 6 and Figure 6 report the series. One layer per stack used 31.6% fewer parameters than three and led at all three seeds. The independent run retained the same ordering. [6, 10]

![capacity](figures-en/capacity.png)

**Figure 6.** Depth and width at 3,000 updates. Points show mean BLEU ± one sample SD. The wider model doubles both model and feed-forward width. Its attention heads also double in width. [6]

Table 6. All remaining variations against the same three-layer baseline. [6]

| **Model** | **Change** | **BLEU ± SD** | **ΔBLEU** | **NLL** | **Parameters** |
| --- | --- | --- | --- | --- | --- |
| **C_N1** | **1 layer** | **22.08 ± 0.31** | **+4.00** | **3.0930** | **2,003,360** |
| C_N2 | 2 layers | 20.23 ± 0.31 | +2.15 | 3.1520 | 2,466,208 |
| **base** | **3 layers** | **18.08 ± 0.46** | **—** | **3.2453** | **2,929,056** |
| C_N4 | 4 layers | 16.56 ± 0.57 | −1.52 | 3.3176 | 3,391,904 |
| C_w256 | 256 / 1,024 | 21.20 ± 0.71 | +3.12 | 3.0787 | 8,606,624 |
| D_p0 | Dropout 0 | 18.37 ± 0.05 | +0.29 | 3.6603 | 2,929,056 |
| D_p02 | Dropout 0.2 | 13.28 ± 1.08 | −4.80 | 3.4457 | 2,929,056 |
| D_ls0 | Smoothing 0 | 17.53 ± 0.61 | −0.55 | 3.2585 | 2,929,056 |
| E_learned | Learned position | 18.25 ± 0.33 | +0.16 | 3.3821 | 4,209,056 |

**Capacity.** The one-layer model gained 4.00 BLEU over base. Widening gained 3.12 and gave the lowest negative log-likelihood (NLL). It also lowered the scheduled learning rate. The depth pattern could reflect overfitting or difficulty optimizing deeper models. Validation endpoints alone cannot distinguish them.

**Regularization.** Disabling dropout raised BLEU by 0.29 but worsened NLL by 0.415. Dropout 0.2 reduced BLEU by 4.80. Removing smoothing cost 0.55 BLEU, with losses at all three seeds. We would retain 0.1 for both settings in a follow-up.

**Position encoding.** Learned positions added two 5,000 × 128 tables, or 1.28M parameters, for a +0.16 BLEU change and worse NLL. Sinusoidal positions remain the economical choice. Three seeds do not establish equivalence.

## 6. Extension: width-matched attention head (F)

A head count alone leaves an important question unanswered. The paper's Table 3A kept the total projection width at 512 while varying head count; it did not ask what happens at much smaller total widths. If we have room for 64 projected features, should one attention map use all 64, or should four maps use 16 each? For each width comparison, we held model width at 128 and compared partitions at the same total projection width and parameter count. This is our primary extension: it changes only the head partition, holding seeds 11/22/33, the 3,000-update budget, and the matched parameter count fixed. The split still changes the width of each head. [1, 5, 9]

### A separate 15-run experiment

We trained four additional configurations and a fresh baseline for each of the same three seeds. All five models used the expanded training and decoding settings. Each baseline score matched the archive to six decimals. This gives every new configuration an in-batch control. Table 7 lists the five configurations and Figure 7 plots their BLEU.

Table 7. In Extension F, each head uses equal key and value widths. The two bold rows match total width and parameter count. [9]

| **Configuration** | **Split** | **Width** | **Parameters** | **BLEU ± SD** | **NLL** |
| --- | --- | --- | --- | --- | --- |
| base | 8 × 16 | 128 | 2,929,056 | 18.08 ± 0.46 | 3.2453 |
| F_h1_dk16 | 1 × 16 | 16 | 2,409,936 | 16.64 ± 1.48 | 3.2971 |
| F_h2_dk16 | 2 × 16 | 32 | 2,484,096 | 16.91 ± 2.51 | 3.2854 |
| **F_h4_dk16** | **4 × 16** | **64** | **2,632,416** | **18.02 ± 0.32** | **3.2361** |
| **F_h1_dk64** | **1 × 64** | **64** | **2,632,416** | **18.74 ± 0.51** | **3.1894** |

![partition](figures-en/partition.png)

**Figure 7.** Left, each additional head increases total projection width and parameter count. Right, the two models each have 2,632,416 parameters. Error bars show one sample SD across three seeds. [9]

### Results for each projection width

**Width 64.** The single head scored 18.74 versus 18.02 for four heads. Every seed favored the single head. A single attention map can combine all 64 coordinates before assigning weights. Four heads compute separate weights on smaller subspaces. This mechanism suggests a hypothesis, but the scores do not reveal what the heads actually learned. The three seed-level differences are all negative, but the training-seed interval includes zero (Section 6.1), so we treat this contrast as suggestive.

**Width 128.** For 4 × 32 versus 1 × 128, the corresponding scores were 19.01 and 18.90. This comparison comes from independent matrix #4, group A. Both models have 2,929,056 parameters. Only one seed favored four heads. [10, 11]

### **6.1 Paired inference and uncertainty**

We computed corpus BLEU separately for each seed and subtracted the matched one-head score from the four-head score. Averaging the three paired differences keeps the comparison within seed. We then asked how the answer varies across sentences and across training seeds. [11] We treat the training-seed interval as primary evidence for a general architecture claim; sentence resampling is conditional on the three fitted models. Table 8 reports the two primary contrasts.

Table 8. Primary contrasts, four heads minus one. The final column uses two-sided randomized tests with Holm correction across these two comparisons. [11]

| **Width** | **Seed 11** | **Seed 22** | **Seed 33** | **Mean** | **Sentence 95% CI** | **Holm p** |
| --- | --- | --- | --- | --- | --- | --- |
| 64 | −1.05 | −0.83 | −0.27 | −0.72 | [−1.12, −0.30] | 0.0016 |
| 128 | +1.42 | −0.85 | −0.24 | +0.11 | [−0.26, +0.50] | 0.5613 |

![intervals](figures-en/intervals.png)

**Figure 8.** Two sources of uncertainty for the same estimates. The dashed line indicates no average difference. The width-64 sentence interval excludes zero. Its three-seed interval spans zero. [11]

### Sentence resampling holds the trained models fixed

We drew 1,000 paired bootstrap samples of 1,014 sentence IDs with replacement, using the same draws across seeds (random seed 1213). The middle 95% of these BLEU differences gives the sentence interval. A separate test randomly swapped the two outputs for each sentence with probability ½, sharing swaps across seeds. We repeated this 9,999 times (seed 1214).

$$
p = \frac{1 + B}{10,000}
$$

B counts randomized gaps at least as large in magnitude as the observed gap. At width 64, B = 7. The raw p was 0.0008. Holm doubled the smaller of two primary p-values to 0.0016. The width-128 result is inconclusive. Different outcomes of two separate tests cannot establish a head-count-by-width interaction.

### Training variability remains substantial

For three paired differences we used a descriptive interval of mean ± 4.303 × SD / √3. It spans [−1.72, +0.28] at width 64 and [−2.80, +3.03] at width 128. Character-level chrF differences were −0.70 and +0.10 respectively. We use chrF only to check direction. [11] Figure 8 plots both interval types. Because only three seeds were trained, the wide seed intervals are the more conservative evidence for architecture claims.

## 7. Evaluation metrics and translation examples

We scored the entire validation corpus using case-sensitive SacreBLEU 2.6.0, 13a tokenization, one German reference and exponential smoothing. BLEU rewards matching sequences of words. Its brevity penalty reduces the score for overly short translations. [4–6, 12]

$$
BLEU = 100 \min(1, {e}^{1-r/c}) \exp(\frac{1}{4} \sum_{n=1}^{4} \log {p}_{n})
$$

Here c and r are total candidate and reference lengths. Each precision pₙ counts candidate n-grams clipped to their reference counts. We compute these totals across the corpus before taking the geometric mean. A four-word match carries information that isolated word matches miss.

$$
NLL = -\frac{1}{T}\sum_{t=1}^{T} \log p({y}_{t} \mid  {y}_{<t}, x)\qquad PPL = {e}^{NLL}
$$

NLL uses T non-padding target tokens, source x and the correct prefix at each step. Perplexity (PPL) exponentiates that average loss. Lower is better for both. A model can assign lower probability to a reference token while generating a sequence with better overlap. Group D shows this trade-off.

$$
{l}_{\epsilon }(y) = -(1 - \epsilon ) \log p(y) - \frac{\epsilon }{V}\sum_{j=1}^{V} \log p(j)
$$

During training, the smoothed loss above mixes the observed token with a uniform distribution over V choices. We exclude padded targets. Evaluation uses ε = 0, even for models trained with ε = 0.1. [5]

### Two captions from the archived models

Table 9. Exact seed-11 outputs from ABCDE #2. Both examples use the same eight-head setting. The only configured change is the number of layers per stack. [6]

| **Record** | **valid-00001** | **valid-00002** |
| --- | --- | --- |
| Source | A man sleeping in a green room on a couch. | A boy wearing headphones sits on a woman’s shoulders. |
| Reference | Ein Mann schläft in einem grünen Raum auf einem Sofa. | Ein Junge mit Kopfhörern sitzt auf den Schultern einer Frau. |
| Base, 3 layers | Ein Mann, der in einem grünen Oberteil fährt auf einem Stuhl. | Ein Junge mit Hut sitzt auf einer Bank. |
| C_N1, 1 layer | Ein Mann schläft in einem grünen Raum auf einem Sofa. | Ein Junge mit Kopfhörern sitzt auf dem Boden. |

Table 9 shows two illustrative outputs from the archived models. The shallow model translates the first caption exactly. On the second it recovers Kopfhörern (headphones), yet places the boy on the floor instead of on a woman’s shoulders. The three-layer model substitutes a hat and a bench. A higher corpus score can coexist with a major spatial error.

These are two illustrative captions from one seed. Estimating how often a system preserves objects or spatial relationships would require a larger, independently selected sample.

## 8. Additional analyses of optimization and capacity

As an additional analysis, we asked which tested change raised validation BLEU without adding parameters or exceeding 3,000 updates. The strongest change was to reduce both stacks from three layers to one. We first explain the training procedure shared by the two models, then compare the results at matched seeds. [5, 6]

### 8.1 Training optimization

For each batch, we differentiate the smoothed loss in Section 7 and clip the global gradient norm to 1. A gradient with norm 4 is scaled to a quarter of its original size. This limits the influence of a single batch on Adam’s running estimates while preserving the gradient direction. [5, 13]

Let g denote the clipped gradient at update t. Adam tracks its average direction in m and the average of its elementwise squares in v. Both estimates start at zero. With the coefficients in our configuration, each new batch contributes 10% of the first estimate and 2% of the second.

$$
{m}_{t} = 0.9{m}_{t-1} + 0.1{g}_{t}\qquad {v}_{t} = 0.98{v}_{t-1} + 0.02{{g}_{t}}^{2}
$$

Starting from zero biases both estimates toward zero early in training. Dividing each by the fraction of accumulated weight corrects this bias. We denote the corrected estimates by M and V.

$$
{M}_{t} = \frac{{m}_{t}}{1 - {0.9}^{t}}\qquad {V}_{t} = \frac{{v}_{t}}{1 - {0.98}^{t}}
$$

$$
{\theta }_{t} = {\theta }_{t-1} - {\eta }_{t} \frac{{M}_{t}}{\sqrt{{V}_{t}} + {10}^{-9}}
$$

For a given M, parameters with larger recent squared gradients receive smaller updates. The small constant keeps the denominator positive. The Noam schedule sets the overall step size η. At width 128, the rate rises to 0.001105 at schedule step 400 and falls to 0.000403 at step 3,000 (Figure 1). Both depths use the same schedule.

### 8.2 Which changes did the experiments support?

Removing label smoothing cost 0.55 BLEU across three seeds. Removing dropout instead gained 0.29 BLEU but raised NLL from 3.2453 to 3.6603. We kept both at 0.1 in the selected model. Group D tested these choices at three layers, so their individual effects at one layer remain unknown. [6]

**Head allocation.** At total width 64, one wide head outscored four narrow heads by 0.72 BLEU. That comparison used three layers. The single-layer winner used eight heads at width 128. Combining the two results would require a new experiment. [9, 11] The comparison is conditional on the trained models: the sentence interval excludes zero but the training-seed interval includes zero.

**Depth.** Each extra layer adds transformations that must learn from the same 5,000 caption pairs. A shallower network may fit the task with fewer updates or be less prone to memorizing the training captions. To separate these explanations, we would compare training and validation losses throughout both runs.

The earlier 500-update study also changed depth, decoding and regularization. It cannot isolate the effect of Adam’s coefficients or warmup. Section 8.3 keeps those settings fixed.

### **8.3 Reducing depth at fixed training budget**

We compared the expanded baseline with C_N1. Both used 5,000 training pairs, width 128, feed-forward width 512, eight heads, separate embedding and output matrices, and beam size four. Only the layer count changed. We compared the models within each seed. [5, 6]

Table 10. Three-seed means from the original matrix. Relative changes use unrounded values and the three-layer baseline as the denominator. [6]

| **Metric** | **Three layers** | **One layer** | **Change** | **Relative** |
| --- | --- | --- | --- | --- |
| **Validation BLEU** | **18.08** | **22.08** | **+4.00** | **+22.12%** |
| Validation NLL | 3.2453 | 3.0930 | −0.1523 | −4.69% |
| Perplexity | 25.67 | 22.04 | −3.63 | −14.13% |
| Parameters | 2,929,056 | 2,003,360 | −925,696 | −31.60% |
| Training time (s) | 363.89 | 108.43 | −255.46 | −70.20% |
| Decoding time (s) | 39.63 | 11.84 | −27.79 | −70.12% |

The primary result is a gain of 4.00 BLEU points. The relative gain of 22.12% refers to BLEU. Sentence accuracy is a separate measure. Timing differences are descriptive because groups ran on separate CPU runners. Table 10 reports the comparison and Figure 9 plots the three-seed gains.

![depth gains](figures-en/depth-gains.png)

**Figure 9.** One layer minus three at each seed. Mean gains were +4.00 BLEU in the original matrix and +3.96 in the independent rerun. Both batches used the same three seeds. [6, 10]

### Why reducing depth saves parameters

Each removed encoder–decoder layer pair eliminates three attention modules and two feed-forward blocks, including their normalization terms. Substituting d = 128 and f = 512 in the formula from Section 4 gives 462,848 parameters per pair.

$$
{P}_{3} - {P}_{1} = (3 - 1) \times  462,848 = 925,696
$$

The embedding and output matrices stay fixed, so removing two thirds of the layers saves 31.60% of all weights. Weight tying would save 1,024,000 parameters in the separate cost benchmark. We did not tie the weights in C_N1 or add the two savings together. [8]

The wider model reached a slightly lower NLL (3.0787) but used 8.61 million weights and scored 21.20 BLEU. C_N1 achieved the highest mean BLEU while using fewer parameters than the baseline. This exploratory comparison used validation data only.

## 9. Independent reproduction and model selection

### Recovery and retraining answer different questions

The first 42 models trained successfully in about 84 minutes of parallel workflow time. A path error in the final summary was fixed by merge #4, which recovered six measurement artifacts without adding training; matrix #4 then independently retrained all 42 models. Summing the original training timers gives 3.99 hours, plus 0.50 hours of decoding; parallel jobs overlap. [6, 10]

Table 11. All six configurations with changed predictions. The other eight configurations matched at all three seeds. Δ is the rerun mean minus the archive mean. [10]

| **Configuration** | **Archive BLEU** | **Rerun BLEU** | **ΔBLEU** | **Rank in both** |
| --- | --- | --- | --- | --- |
| C_N1 | 22.081 | 22.043 | −0.038 | 1 |
| C_w256 | 21.200 | 21.373 | +0.173 | 2 |
| C_N2 | 20.227 | 20.271 | +0.044 | 3 |
| B_dk8 | 16.836 | 16.692 | −0.144 | 10 |
| C_N4 | 16.564 | 16.273 | −0.291 | 12 |
| B_dk4 | 14.822 | 15.126 | +0.304 | 13 |

Table 11 reports the six configurations whose predictions changed. The two batches agreed on all 14 ranks (Spearman ρ = 1.000). Of 42 matched pairs, 24 had identical predictions and 18 differed. The largest single change was +0.593 BLEU for C_w256 at seed 11. All configuration means stayed within the project’s one-point tolerance. Matching data, seeds and batch order did not guarantee identical predictions.

### Model selection under a fixed budget

For this caption task and budget, we would start with one layer per stack, width 128, eight heads, sinusoidal positions, dropout 0.1 and smoothing 0.1. This exact configuration led the archive at 22.08 BLEU and the rerun at 22.04. It reduced the parameter count by 31.60% and lowered validation NLL. Table 10 gives the complete cost comparison. [6, 10]

The original eight-head advantage held across two machines in the 500-update pilot. In the expanded matrix, four heads led the head sweep, and splitting width 64 hurt the fixed models’ average BLEU. No single head count won throughout. In particular, the matched comparison used three-layer models. Combining its winner with the shallow model would create an untested configuration. The two width-specific contrasts do not test an interaction.

## 10. Analysis of discrepancies

### 10.1 Claim verdicts

Table 12. Claim-level verdicts for C1–C3. Gaps compare effect sizes or derived quantities because full-scale and reduced absolute levels are not numerically comparable. [1, 4–11]

| **Claim (paper location)** | **Evidence from this reproduction** | **Gap from paper** | **Verdict** |
| --- | --- | --- | --- |
| C1. Per-layer length complexity grows more steeply for self-attention than for recurrence or convolution (paper Table 1). | Measured slopes: global 1.594, local 1.030, recurrent 0.923, convolution 0.555. At 1,024 tokens, attention 21.94 ms, recurrence 59.87 ms, convolution 2.45 ms. The attention slope implies about 3.02× time per doubling. | Global attention slope 1.594 vs quadratic exponent 2 (−0.406, −20.3%). Projections and overheads lower the effective slope; the paper reports only leading-order complexity. | Supported |
| C2. Weight sharing reduces parameters, and the paper’s parameter and training-cost accounting is reproducible (paper §3.4; Table 2; Table 3 parameter counts). | Tying removes 1,024,000 of 2,929,056 reduced-model parameters (34.96%). Tied counts are 63,121,544 (base) and 214,286,472 (big); reduced FLOPs are 6.027 per step at batch 16. Tied throughput is +0.78% [−1.90, +3.46]. | Counts differ from the paper’s rounded 65M and 213M by −2.89% and +0.60%. A runtime gain is not established: both 95% throughput intervals include zero. | Partially supported |
| C3. The attention, regularization, and positional choices in paper Table 3 (rows A, B, D, E) change dev BLEU in the reported directions. | Pilot: 8 heads win all six comparisons per environment; the four study-cell means range +0.87 to +1.56. Matrix at width 128: 8−1 = −0.81; 4 heads lead at 19.01. Key width 8/4: 16.84/14.82 vs 18.08. Dropout 0/0.2: 18.37/13.28. No smoothing: 17.53. Learned positions: 18.25 with 1.28M more parameters. | Paper 8−1 = +0.90 vs matrix −0.81. Paper dropout removal lowers BLEU; ours raises BLEU by 0.29 but worsens NLL by 0.415. Learned positions remain near neutral and costly. The expansion changes depth, width, optimizer, regularization, and decoding together. | Partially supported |

Table 12 gives the claim-level verdicts. C1 is supported as a qualitative account of per-layer length scaling: the measured slopes preserve the predicted ordering, and the attention layer is faster than recurrence in wall-clock time at every measured length, although the fitted exponent is below two because projections and overheads contribute. C2 is only partially supported: parameter sharing saves 34.96% of the reduced model’s weights and the counts lie within 3% of the paper’s rounded base and big totals, but the throughput comparison does not establish a runtime gain. C3 is partially supported: narrower keys, dropout 0.2, and removal of label smoothing all lower BLEU, while removing dropout raises BLEU but worsens NLL. The eight-head advantage flips between pilot and matrix. Because the matrix changed depth, width, optimizer, regularization, and decoding together, the reversal is not evidence that any single factor refuted the paper’s full-scale result; it shows that the paper’s ranking is not invariant to our reduced budget. The absolute gap between paper and project BLEU is not interpretable and we do not use it as a discrepancy measure. [1, 4–11]

### 10.2 Limitations

The matrix used a shared validation set for comparison and selection. Its top score may overstate performance on unseen captions. We also sampled only one training pool. The independent matrix repeats the same 14 configurations and three seeds; it checks computational repeatability and adds no independent seed values. The expanded matrix changes depth, width, optimizer, regularization, and decoding together, so the head-count reversal cannot be attributed to one factor. The paper’s absolute WMT14 BLEU, GPU training cost, and parsing results remain untested at our scale. The 1,000 reserved test pairs were not used in this report.

## 11. Conclusion

### 11.1 Overall verdict and lessons

**Overall verdict:** the paper is partially reproduced, because our qualitative complexity ordering and parameter-count accounting agree with its claims, while the central 8-head advantage and some regularization results do not reproduce consistently under the 3,000-update matrix. We have not reproduced the WMT14 headline BLEU, 8×P100 training cost, or parsing results; those remain outside scope.

**Training budget is a condition.** The sign of the head-count effect changed between 500 and 3,000 updates; a reduced-scale reproduction that fixes only data and width can still obtain the opposite ranking.

**Rank stability is not output stability.** All 14 mean-score ranks repeated (ρ = 1.000), but only 24 of 42 prediction sets were identical.

**Inference must match the claim.** Sentence resampling describes variability over validation sentences for fixed models; training-seed intervals describe architecture-level generalisation. With three seeds, the latter are wide and should be reported as primary for architecture claims.

### 11.2 Further work

We would add training seeds, record training and validation curves at fixed intervals, and use a direct difference-of-differences test to estimate the head-count × width interaction. We would vary depth and head partition in one matched experiment and freeze the selected configuration before scoring the 1,000 reserved test pairs.

## 12. Declarations

**Contribution statement.** The original division of work assigned data preparation, tokenization, and translation analysis to 黄天恩, model construction and decoding to 田锐, and training, evaluation, integration, and release verification to 赵晟凯. The expanded experiments and analyses are recorded in the repository’s pull requests, workflows, and result records. All authors reviewed the final manuscript and are responsible for its content.

**AI usage statement.** Generative AI assistants were used for code and documentation support, language editing, and report structuring, including the final revision’s claim-verdict, artifact-index, and declarations sections. All experiments were run through the project workflows, and every numerical result, citation, and claim was checked by the authors against the archived records. The authors take full responsibility for the final content.

**Code and data availability.** Code, the frozen Multi30K package, and per-run records are available at https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project, release v2.2 (6f9b0927), with documentation corrections at 9349887c. The repository README contains restore, verification, and figure-regeneration commands; the 1,000 test pairs remain reserved.

## Appendix Secondary results and evidence

Table 13. Differences from each batch’s own eight-head baseline. The seven secondary BLEU tests form a separate Holm family. Intervals resample sentences with the three seeds fixed. [11]

| **Batch** | **System** | **ΔBLEU** | **Sentence 95% CI** | **Raw p** | **Holm p** |
| --- | --- | --- | --- | --- | --- |
| F | F_h1_dk16 | −1.44 | [−1.89, −0.99] | 0.0001 | 0.0007 |
| F | F_h2_dk16 | −1.17 | [−1.59, −0.77] | 0.0001 | 0.0007 |
| F | F_h4_dk16 | −0.06 | [−0.49, +0.37] | 0.7666 | 0.7666 |
| F | F_h1_dk64 | +0.66 | [+0.22, +1.08] | 0.0023 | 0.0046 |
| A | A_h1 | +0.81 | [+0.36, +1.28] | 0.0007 | 0.0021 |
| A | A_h4 | +0.93 | [+0.51, +1.35] | 0.0001 | 0.0007 |
| A | A_h16 | −1.41 | [−1.80, −1.00] | 0.0001 | 0.0007 |

Table 13 reports the seven secondary tests. The single 64-wide head beat its own baseline by 0.66 BLEU, with a seed interval of [−1.04, +2.36]. This comparison changes total width, parameter count and head count together. It answers a different question from the two matched tests in Table 8.

Table 14. Artifact index for the report’s primary exhibits. Paths are relative to the release tree (v2.2, 6f9b0927); documentation-only corrections are at 9349887c. [4–11]

| **Exhibits** | **Tracked evidence (relative to the v2.2 tree)** | **Verification surface** |
| --- | --- | --- |
| Tables 1–2; Figure 2 | results/week4/data-check.md; results/week4/summary.md; results/week4/full/paired.csv | scripts/check_report_gains.py |
| Table 3; Figure 3 | results/table1/measurements.csv; results/table1/second-measurement/measurements.csv; results/abcde/independent-20261213/table1-timings.csv | table1_complexity.py |
| Table 4; Figure 4 | results/table2/params.csv; results/table2/flops.csv; results/table2/cost.csv; results/table2/independent-20261213/ | experiments/table2_verify.py |
| Tables 5–6; Figures 5–6 | results/abcde/runs.csv; results/abcde/summary.md; configs/abcde.json | experiment_matrix.py check |
| Tables 7–8; Figures 7–8 | results/innov/runs.csv; results/innov/param_audit.csv; configs/innov.json; results/paired-randomization-review/paired-results.csv | innov_matrix.py check |
| Table 9 | Archived ABCDE #2 predictions for valid-00001 and valid-00002 | results/abcde/runs.csv |
| Tables 10–11; Figure 9 | results/abcde/summary.md; results/abcde/runs.csv; results/abcde/independent-20261213/paired-runs.csv; results/abcde/drift.md | scripts/check_report_gains.py |
| Table 13 | results/paired-randomization-review/paired-results.csv | paired_randomization.py |

Table 14 maps each primary exhibit to its evidence. All paths resolve in the public v2.2 tree. The archived-only checks are python3 scripts/check_report_gains.py results/week4/full and python3 -m experiments.table2_verify; the README lists the full matrix, extension, restore, and re-plot commands.

Entries [1]–[3] and [12]–[13] are published sources; [4]–[11] are commit-level project records. All URLs were accessed on 14 December 2026.

### References and replication records

**[1]** A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, and I. Polosukhin. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). In Advances in Neural Information Processing Systems 30 (NeurIPS 2017). arXiv:1706.03762.

**[2]** D. Elliott, S. Frank, K. Sima’an, and L. Specia. (2016). [Multi30K: Multilingual English-German Image Descriptions](https://aclanthology.org/W16-3210/). In Proceedings of the 5th Workshop on Vision and Language (VL 2016), pages 70–74. ACL Anthology W16-3210. Dataset: [commit 2cc0f2d](https://github.com/multi30k/dataset/tree/2cc0f2d7c615b60e07e2d51bb5edc004444d7e0e).

**[3]** Harvard NLP. [The Annotated Transformer](https://github.com/harvardnlp/annotated-transformer/tree/debc9fd747bb2123160a98046ad1c2d4da44a567). GitHub repository, upstream commit debc9fd. [MIT license notice](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/LICENSE-upstream.txt).

**[4]** Project team. (2026). Pilot records. Project records at v2.2: [data and subset](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/week4/data-check.md); [Run 3](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/week4/summary.md); [Codespaces rerun](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/week4/reproduction-log.md).

**[5]** Project team. (2026). Implementation records. Project records at v2.2: [matrix settings](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/configs/abcde.json); [training](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/week2/train.py); [decoding](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/week2/decode.py); [extension F settings](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/configs/innov.json).

**[6]** Project team. (2026). Matrix records. Project records at v2.2: [matrix #2 (1d4c70a0)](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/49011097150); [merge #4 (2629be00)](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/49110724788); [42 runs](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/abcde/runs.csv).

**[7]** Project team. (2026). Complexity records. Project records at v2.2: [protocol](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/table1_complexity.py); [archive](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/table1/measurements.csv); [Windows](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/table1/second-measurement/measurements.csv); [Actions retest](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/abcde/independent-20261213/table1-timings.csv).

**[8]** Project team. (2026). Scale and cost records. Project records at v2.2: [counts](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/table2/params.csv); [cost model](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/table2/cost.csv); [independent verification](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/table2/independent-20261213/summary.md).

**[9]** Project team. (2026). Matched-head extension records. Project records at v2.2: [Innovation #2 (f8a34663)](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/49084000196); [15 runs](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/innov/runs.csv); [parameter audit](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/innov/param_audit.csv).

**[10]** Project team. (2026). Independent matrix records. Project records at v2.2: [matrix #4 (2629be00)](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/49110840470); [drift analysis](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/abcde/drift.md); [42 pairs](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/abcde/independent-20261213/paired-runs.csv).

**[11]** Project team. (2026). Final paired analysis records. Project records at v2.2: [methods](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/paired-randomization-review/README.md); [statistics](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/paired-randomization-review/paired-results.csv); [recalculation script](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/paired-randomization-review/paired_randomization.py).

**[12]** M. Post. (2018). [A Call for Clarity in Reporting BLEU Scores](https://aclanthology.org/W18-6319/). In Proceedings of the Third Conference on Machine Translation: Research Papers (WMT 2018), pages 186–191. ACL Anthology W18-6319. DOI 10.18653/v1/W18-6319.

**[13]** D. P. Kingma and J. Ba. (2015). [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980). In International Conference on Learning Representations (ICLR 2015). arXiv:1412.6980.

### Version and scope

Repository: https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project. The evidence package is release v2.2 (6f9b0927), with provenance corrections on main at 9349887c. The frozen data package is tracked in Git; retraining its tokenizer can change the manifest. The README gives restore, verification, and figure-regeneration commands. This revision adds no new experiments: it restructures the same evidence base and adds claim-level verdicts, setup records, and artifact paths.
