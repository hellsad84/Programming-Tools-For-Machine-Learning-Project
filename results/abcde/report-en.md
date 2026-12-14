# Which Transformer design choices improve translation at reduced scale?

A reproduction of Tables 1–3 in Attention Is All You Need

MIAE01 project team, 14 December 2026

## 1   Introduction and claims

Eight attention heads beat one in all six comparisons in our original translation study. We repeated the study on another machine and saw the same pattern. When we expanded the training budget and changed the model and decoder, one head scored 18.90 BLEU and eight scored 18.08. Higher BLEU means greater overlap with reference translations. [4–6]

We tested how Transformer layers scale with sentence length, how weight sharing affects cost, and which model choices improve English-to-German translation. The expanded study comprised 42 training runs, 42 independent retrainings and 15 further runs comparing how heads divide an attention projection. All translation scores use validation data. [5–9]

The highest mean BLEU came from a model with one encoder layer and one decoder layer. It scored 22.08 in the original matrix and 22.04 in the independent rerun. At a fixed total attention width of 64, a single head outscored four heads by 0.72 BLEU. With width 128, we could not distinguish the two partitions. Section 8 compares both depths. [6, 9–11]

## 2   Reproduction setup

We removed one source overlap with held-out data and three duplicate pairs from 29,000 Multi30k training rows. From the 28,996 remaining rows, we sampled 5,000 with seed 11. A shared SentencePiece BPE tokenizer learned 4,000 pieces from that pool. We evaluated every model on the same 1,014 validation pairs and kept all 1,000 test pairs sealed. [2, 4]

The original study and the expanded study both pair models by seed and use the same validation IDs. We compare changes within each study. The paper used WMT newstest2013 for its development results. Its WMT test scores, full-scale GPU training and parsing experiments are outside our scope. [1, 4]

### Starting code and execution

We adapted the MIT-licensed Annotated Transformer from Harvard NLP. The team implemented data preparation, model variants, training, decoding and evaluation. GitHub Actions ran the expanded matrix on Ubuntu CPUs with four threads per job. We used the pinned Multi30k revision 2cc0f2d and release v2.2 as the evidence base. [2, 3, 5, 6]

## 2.1   Transformer architecture and optimization

### From English words to German predictions

We split each caption into subword tokens and add a position signal to each embedding. The encoder lets every source token attend to other source tokens. In the decoder, a causal mask hides future German tokens. Cross-attention then uses the German prefix to retrieve information from the English sentence. A feed-forward layer transforms each position separately. [1, 3, 5]

$$
A(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V
$$

Each query Q scores the available keys K. Dividing by the square root of the key width keeps larger dot products from overwhelming softmax. The mask M suppresses blocked positions. Each row of weights mixes the value vectors V. Separate heads can learn different weightings.

$$
H_i=A(QW_i^Q,KW_i^K,VW_i^V),\qquad Y=\operatorname{Concat}(H_1,\ldots,H_h)W^O
$$

For h heads of value width dᵥ, concatenation has width h × dᵥ. The output projection maps it back to the residual stream. At width 128, eight heads each carry 16 values. Four carry 32. This changes the partition even when the parameter count stays fixed.

### Optimization and regularization

We normalize inputs before each residual sublayer. Adam adapts each weight’s update using running gradient moments (β₁ = 0.9, β₂ = 0.98, ε = 10⁻⁹). We clip the gradient norm at 1. The learning rate rises for 400 steps and then decays, so early updates start small. [5]

$$
\eta(t)=0.25\,d^{-1/2}\min(t^{-1/2},\ t\,400^{-3/2})
$$

![Configured Noam schedule for steps 1–3,000](figures-en/schedule.png)

**Figure 1.** Configured Noam schedule for steps 1–3,000. The peak falls from 0.001105 to 0.000781 when model width d doubles. [5]

Dropout randomly removes activations during training. Label smoothing assigns 90% of the target mass to the correct token and spreads the other 10% uniformly across all 4,000 entries. This reduces the incentive to assign near certainty to a single reference word.

## 2.2   Experimental settings and original results

**Table 1.** Experiment settings. Layer counts apply to both encoder and decoder. [1, 4, 5]

| Setting | Paper base | Original study | Expanded base |
| --- | --- | --- | --- |
| Training pairs | ≈4.5 million | 5,000 or 2,500 | 5,000 |
| Layers / width / FFN | 6 / 512 / 2,048 | 1 / 128 / 256 | 3 / 128 / 512 |
| Updates / batch | 100k / ≈25k tokens¹ | 500 / 16 pairs | 3,000 / 16 pairs |
| Learning rate | 4,000 warmup steps | Fixed 0.001 | 400 warmup steps |
| Smoothing / dropout | 0.1 / 0.1 | 0 / 0.1 | 0.1 / 0.1 |
| Decoder | Beam 4 | Greedy | Beam 4 |
| Parameters | ≈65M, tied | 1,871,776, untied | 2,929,056, untied |

¹ Approximately 25,000 tokens per language. The paper used post-normalization and a roughly 37k vocabulary. Its Table 3 ablations used a single checkpoint, as did ours. The paper averaged checkpoints for the headline Table 2 results. [1]

**Table 2.** Development BLEU by head count. Project values show mean ± sample SD over seeds 11, 22 and 33. The final column uses paired differences before rounding. [1, 4]

| Experiment and training pool | 1 head | 8 heads | 8 − 1 gain |
| --- | ---: | ---: | ---: |
| Paper, WMT newstest2013 | 24.9 | 25.8 | +0.90 |
| Run 3, 5,000 pairs | 5.13 ± 1.22 | 6.70 ± 0.50 | +1.56 ± 0.76 |
| Run 3, 2,500 pairs | 6.25 ± 1.23 | 7.21 ± 0.88 | +0.97 ± 0.76 |
| Rerun, 5,000 pairs | 5.73 ± 1.02 | 6.60 ± 0.35 | +0.87 ± 0.73 |
| Rerun, 2,500 pairs | 6.11 ± 1.34 | 7.37 ± 0.92 | +1.25 ± 0.99 |

![Paired gains on 5,000 pairs](figures-en/paired-heads.png)

**Figure 2.** Paired gains on 5,000 pairs. Above zero favors eight heads. At seed 22, the archived 500-step gain was 6.1717 − 3.7283 = 2.4434 BLEU. The expanded comparison reversed at two seeds. [4, 6]

Run 3 used a virtual Apple M1 running macOS with Python 3.13.15. The clean rerun used Linux x86-64 in Codespaces with Python 3.14.2. Both used PyTorch 2.15.0. [4]

All six pairs favored eight heads in each environment. The change after halving the pool reversed from −0.60 to +0.38.

We sampled the subset once and kept the original tokenizer. With 500 updates, average exposure rose from 7,992/5,000 ≈ 1.60 to 7,964/2,500 ≈ 3.19 passes. Pool size and repetition changed together. The two environments also differed in processor, software build and Python version.

## 3   Sequence length and computational complexity

In a recurrent layer, each position waits for the previous hidden state. Global self-attention scores every pair of positions in parallel. Doubling the sequence length therefore quadruples the number of scores, even though any two tokens can communicate in one layer. These two properties explain why operation counts alone cannot predict elapsed time. [1, 7]

![Forward and backward time per layer on the archived Ubuntu CPU runner](figures-en/latency.png)

**Figure 3.** Forward and backward time per layer on the archived Ubuntu CPU runner. Both axes use logarithmic scales. Each point is the median of 20 measurements after five warmups. Batch size was one, with width 128 and four threads. [7]

**Table 3.** Measured time slopes on the same three lengths, 256, 512 and 1,024 tokens. [7]

| Layer | Leading work | Archive | Windows | Actions #4 |
| --- | --- | ---: | ---: | ---: |
| Global attention | O(n²d) | 1.594 | 1.319 (−17.2%) | 1.624 (+1.9%) |
| Recurrent | O(nd²) | 0.923 | 0.943 (+2.2%) | 0.912 (−1.2%) |
| Convolution | O(knd²) | 0.555 | 0.555 (≈0.0%) | 0.614 (+10.7%) |
| Local attention | O(rnd) | 1.030 | 1.055 (+2.4%) | 0.963 (−6.5%) |

Here n is length and d is width. The convolution used kernel k = 3. Local attention processed blocks of r = 16 queries, attending to the current and adjacent blocks. The attention terms describe token mixing. The timed layers also include projections of order nd².

### Interpretation of the observed slopes

$$
\hat b=\frac{\log T(1024)-\log T(256)}{\log 4},\qquad T(2n)/T(n)\approx 2^{\hat b}
$$

The three lengths are equally spaced on the log axis. The fitted slope implies roughly 3.02 times the elapsed time per doubling for global attention. At 1,024 tokens, recurrence took 2.73 times as long as attention. Convolution was fastest at all seven lengths.

The acceptance rule was an absolute relative slope change below 15%. All four Actions retests passed. Windows missed it for global attention, and 19 of 28 Windows times were within 30% of the archive. The original four-point plot includes length 128. We refit the CSVs consistently.

## 4   Parameter counts and computational cost

The encoder input, decoder input and vocabulary classifier each use a vocabulary-by-width matrix. Reusing one matrix for all three removes two copies. The classifier still scores every vocabulary entry, so a lower parameter count need not make each update faster. [1, 8]

### Counting the weights

Let N denote layers per stack, d model width, f feed-forward width and V vocabulary size. At full projection width, one attention module has 4d² + 4d parameters and one feed-forward module has 2df + f + d. Each encoder–decoder layer pair contains three attention modules, two feed-forward modules and five normalization layers.

$$
B=N(12d^2+4df+24d+2f)
$$

$$
P_{\rm tied}=B+Vd+V+4d,\quad P_{\rm untied}=P_{\rm tied}+2Vd
$$

**Table 4.** Counts include biases and final normalization. Only reduced models were timed. [8]

| Model | N / d / f | Tied | Untied | GFLOPs/step |
| --- | --- | ---: | ---: | ---: |
| Base | 6 / 512 / 2,048 | 63,121,544 | 101,009,544 | 195.299 |
| Big | 6 / 1,024 / 4,096 | 214,286,472 | 290,062,472 | 661.182 |
| **Reduced** | **3 / 128 / 512** | **1,905,056** | **2,929,056** | **6.027** |

At V = 37,000, the tied counts differ from the paper’s rounded 65M and 213M by −2.89% and +0.60%. At V = 4,000, sharing saves 34.96%. We trained the expanded baseline untied. Exactly 21 of 42 runs used 2,929,056 parameters across the baseline and groups A and D.

### Measuring speed separately

![Dots show five paired throughput changes per study](figures-en/tying.png)

**Figure 4.** Dots show five paired throughput changes per study. Diamonds and whiskers show the mean and 95% t interval. Archive +2.15% [−8.34, +12.65]. Retest +0.78% [−1.90, +3.46]. [8]

The retest averaged 16,726 tied versus 16,600 untied tokens/s on two CPU threads. Each pair used synthetic 32-token inputs and targets, a batch of 16, five warmups and 20 timed updates. The gain averages within-pair ratios. Both intervals allow a slowdown.

At batch one, the counted forward and backward matrix operations totaled 376,700,928 FLOPs in both cases. Table 4 scales this workload to batch 16 and excludes optimizer updates. The repeat check matched six parameter rows, two FLOP rows and all 24 cost projections. [8]

The rough estimate 6 × parameters × tokens gives about 0.98 × 10¹⁸ operations for 65M weights and 2.5 billion tokens on one side. The paper estimated 3.3 × 10¹⁸ from accelerator time and sustained throughput. These methods count work differently. Our timings cannot partition that gap. [1, 8]

## 5   Model variations and translation quality

We trained each of 14 configurations from scratch at seeds 11, 22 and 33. Each run used 3,000 updates, about 9.6 passes through the training pool. The decoder retained four candidate prefixes and ranked final scores by accumulated log probability divided by length raised to 0.6. We capped generation at 128 new tokens. [5, 6]

### 5.1   Head count and key width (A–B)

![Three-seed means and sample standard deviations](figures-en/heads.png)

**Figure 5.** Three-seed means and sample standard deviations. Open squares mark the eight-head baseline. Panel A changes the head partition. Panel B narrows only the query and key projections. [6]

**Table 5.** Validation scores and parameter counts for groups A and B. Δ is the mean paired difference from base, calculated before rounding. [6]

| Model | h / key / value | BLEU ± SD | ΔBLEU | NLL | Parameters |
| --- | --- | ---: | ---: | ---: | ---: |
| A_h1 | 1 / 128 / 128 | 18.90 ± 1.05 | +0.81 | 3.2091 | 2,929,056 |
| A_h4 | 4 / 32 / 32 | 19.01 ± 0.20 | +0.93 | 3.2134 | 2,929,056 |
| **base** | **8 / 16 / 16** | **18.08 ± 0.46** | **—** | **3.2453** | **2,929,056** |
| A_h16 | 16 / 8 / 8 | 16.68 ± 0.28 | −1.41 | 3.3057 | 2,929,056 |
| B_dk8 | 8 / 8 / 16 | 16.84 ± 1.06 | −1.25 | 3.3011 | 2,780,448 |
| B_dk4 | 8 / 4 / 16 | 14.82 ± 0.65 | −3.26 | 3.4039 | 2,706,144 |

### Comparison with the original study

The paper’s one-, four-, eight- and sixteen-head scores were 24.9, 25.5, 25.8 and 25.8. Our four-head model had the highest mean in A. Eight minus one fell from +1.56 in Run 3 to −0.81 here. Training length, depth, feed-forward width, optimizer settings and decoding all changed. We cannot identify which change reversed the mean. [1, 4–6]

One head beat eight by 2.10 and 1.17 BLEU at seeds 22 and 33. At seed 11, eight heads won by 0.83. The resulting one-minus-eight gain of 0.81 has a sample SD of 1.50. Even a positive mean can conceal a reversal across seeds.

In B, reducing key width from 16 to 8 to 4 lowered BLEU at every seed relative to base. Narrower keys provide fewer coordinates to score a match, but they also require fewer parameters. This result motivates the matched comparisons in Section 6.

## 5.2   Depth, width and regularization (C–E)

With the same number of updates, shallower models consistently translated better in group C. One layer per stack used 31.6% fewer parameters than three and led at all three seeds. The independent run retained the same ordering. [6, 10]

![Depth and width at 3,000 updates](figures-en/capacity.png)

**Figure 6.** Depth and width at 3,000 updates. Points show mean BLEU ± one sample SD. The wider model doubles both model and feed-forward width. Its attention heads also double in width. [6]

**Table 6.** All remaining variations against the same three-layer baseline. [6]

| Model | Change | BLEU ± SD | ΔBLEU | NLL | Parameters |
| --- | --- | ---: | ---: | ---: | ---: |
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

## 6   Width-matched attention heads (F)

A head count alone leaves an important question unanswered. If we have room for 64 projected features, should one attention map use all 64, or should four maps use 16 each? We held model width at 128 and compared partitions at the same total projection width and parameter count. The split still changes the width of each head. [5, 9]

### A separate 15-run experiment

We trained four additional configurations and a fresh baseline for each of the same three seeds. All five models used the expanded training and decoding settings. Each baseline score matched the archive to six decimals. This gives every new configuration an in-batch control.

**Table 7.** In group F, each head uses equal key and value widths. The two bold rows match total width and parameter count. [9]

| Configuration | Split | Width | Parameters | BLEU ± SD | NLL |
| --- | --- | ---: | ---: | ---: | ---: |
| base | 8 × 16 | 128 | 2,929,056 | 18.08 ± 0.46 | 3.2453 |
| F_h1_dk16 | 1 × 16 | 16 | 2,409,936 | 16.64 ± 1.48 | 3.2971 |
| F_h2_dk16 | 2 × 16 | 32 | 2,484,096 | 16.91 ± 2.51 | 3.2854 |
| **F_h4_dk16** | **4 × 16** | **64** | **2,632,416** | **18.02 ± 0.32** | **3.2361** |
| **F_h1_dk64** | **1 × 64** | **64** | **2,632,416** | **18.74 ± 0.51** | **3.1894** |

![Left, each additional head increases total projection width and parameter count](figures-en/partition.png)

**Figure 7.** Left, each additional head increases total projection width and parameter count. Right, the two models each have 2,632,416 parameters. Error bars show one sample SD across three seeds. [9]

### Results for each projection width

**Width 64.** The single head scored 18.74 versus 18.02 for four heads. Every seed favored the single head. A single attention map can combine all 64 coordinates before assigning weights. Four heads compute separate weights on smaller subspaces. This mechanism suggests a hypothesis, but the scores do not reveal what the heads actually learned.

**Width 128.** For 4 × 32 versus 1 × 128, the corresponding scores were 19.01 and 18.90. This comparison comes from independent matrix #4, group A. Both models have 2,929,056 parameters. Only one seed favored four heads. [10, 11]

## 6.1   Paired inference and uncertainty

We computed corpus BLEU separately for each seed and subtracted the matched one-head score from the four-head score. Averaging the three paired differences keeps the comparison within seed. We then asked how the answer varies across sentences and across training seeds. [11]

**Table 8.** Primary contrasts, four heads minus one. The final column uses two-sided randomized tests with Holm correction across these two comparisons. [11]

| Width | Seed 11 | Seed 22 | Seed 33 | Mean | Sentence 95% CI | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | −1.05 | −0.83 | −0.27 | −0.72 | [−1.12, −0.30] | 0.0016 |
| 128 | +1.42 | −0.85 | −0.24 | +0.11 | [−0.26, +0.50] | 0.5613 |

![Two sources of uncertainty for the same estimates](figures-en/intervals.png)

**Figure 8.** Two sources of uncertainty for the same estimates. The dashed line indicates no average difference. The width-64 sentence interval excludes zero. Its three-seed interval spans zero. [11]

### Sentence resampling holds the trained models fixed

We drew 1,000 paired bootstrap samples of 1,014 sentence IDs with replacement, using the same draws across seeds (random seed 1213). The middle 95% of these BLEU differences gives the sentence interval. A separate test randomly swapped the two outputs for each sentence with probability ½, sharing swaps across seeds. We repeated this 9,999 times (seed 1214).

$$
p=\frac{1+\#\{b:|\Delta_b|\geq|\Delta_{obs}|\}}{10{,}000}
$$

B counts randomized gaps at least as large in magnitude as the observed gap. At width 64, B = 7. The raw p was 0.0008. Holm doubled the smaller of two primary p-values to 0.0016. The width-128 result is inconclusive. Different outcomes of two separate tests cannot establish a head-count-by-width interaction.

### Training variability remains substantial

For three paired differences we used a descriptive interval of mean ± 4.303 × SD / √3. It spans [−1.72, +0.28] at width 64 and [−2.80, +3.03] at width 128. Character-level chrF differences were −0.70 and +0.10 respectively. We use chrF only to check direction. [11]

## 7   Evaluation metrics and translation examples

We scored the entire validation corpus using case-sensitive SacreBLEU 2.6.0, 13a tokenization, one German reference and exponential smoothing. BLEU rewards matching sequences of words. Its brevity penalty reduces the score for overly short translations. [4–6, 12]

$$
\mathrm{BLEU}=100\min(1,e^{1-r/c})\exp\!\left(\tfrac{1}{4}\sum_{n=1}^4\log p_n\right)
$$

Here c and r are total candidate and reference lengths. Each precision pₙ counts candidate n-grams clipped to their reference counts. We compute these totals across the corpus before taking the geometric mean. A four-word match carries information that isolated word matches miss.

$$
\mathrm{NLL}=-\frac{1}{T}\sum_{t=1}^T\log p(y_t\mid y_{<t},x),\qquad \mathrm{PPL}=e^{\mathrm{NLL}}
$$

NLL uses T non-padding target tokens, source x and the correct prefix at each step. Perplexity (PPL) exponentiates that average loss. Lower is better for both. A model can assign lower probability to a reference token while generating a sequence with better overlap. Group D shows this trade-off.

$$
\ell_{\epsilon}(y)=-(1-\epsilon)\log p(y)-\frac{\epsilon}{V}\sum_{j=1}^V\log p(j)
$$

During training, the smoothed loss above mixes the observed token with a uniform distribution over V choices. We exclude padded targets. Evaluation uses ε = 0, even for models trained with ε = 0.1. [5]

### Two captions from the archived models

**Table 9.** Exact seed-11 outputs from ABCDE #2. Both examples use the same eight-head setting. The only configured change is the number of layers per stack. [6]

| Record | valid-00001 | valid-00002 |
| --- | --- | --- |
| Source | A man sleeping in a green room on a couch. | A boy wearing headphones sits on a woman’s shoulders. |
| Reference | Ein Mann schläft in einem grünen Raum auf einem Sofa. | Ein Junge mit Kopfhörern sitzt auf den Schultern einer Frau. |
| Base, 3 layers | Ein Mann, der in einem grünen Oberteil fährt auf einem Stuhl. | Ein Junge mit Hut sitzt auf einer Bank. |
| C_N1, 1 layer | Ein Mann schläft in einem grünen Raum auf einem Sofa. | Ein Junge mit Kopfhörern sitzt auf dem Boden. |

The shallow model translates the first caption exactly. On the second it recovers Kopfhörern (headphones), yet places the boy on the floor instead of on a woman’s shoulders. The three-layer model substitutes a hat and a bench. A higher corpus score can coexist with a major spatial error.

These are two illustrative captions from one seed. Estimating how often a system preserves objects or spatial relationships would require a larger, independently selected sample.

<a id="optimization"></a>

## 8   Optimization and model improvements

Which tested change raised validation BLEU without adding parameters or exceeding 3,000 updates? The strongest change was to reduce both stacks from three layers to one. We first explain the training procedure shared by the two models, then compare the results at matched seeds. [5, 6]

### 8.1   Training optimization

For each batch, we differentiate the smoothed loss in Section 7 and clip the global gradient norm to 1. A gradient with norm 4 is scaled to a quarter of its original size. This limits the influence of a single batch on Adam’s running estimates while preserving the gradient direction. [5, 13]

Let g denote the clipped gradient at update t. Adam tracks its average direction in m and the average of its elementwise squares in v. Both estimates start at zero. With the coefficients in our configuration, each new batch contributes 10% of the first estimate and 2% of the second.

$$
m_t=0.9m_{t-1}+0.1g_t,\qquad v_t=0.98v_{t-1}+0.02g_t^2
$$

Starting from zero biases both estimates toward zero early in training. Dividing each by the fraction of accumulated weight corrects this bias. We denote the corrected estimates by M and V.

$$
M_t=\frac{m_t}{1-0.9^t},\qquad V_t=\frac{v_t}{1-0.98^t}
$$

$$
\theta_t=\theta_{t-1}-\eta_t\frac{M_t}{\sqrt{V_t}+10^{-9}}
$$

For a given M, parameters with larger recent squared gradients receive smaller updates. The small constant keeps the denominator positive. The Noam schedule sets the overall step size η. At width 128, the rate rises to 0.001105 at schedule step 400 and falls to 0.000403 at step 3,000 (Figure 1). Both depths use the same schedule.

### 8.2   Which changes did the experiments support?

Removing label smoothing cost 0.55 BLEU across three seeds. Removing dropout instead gained 0.29 BLEU but raised NLL from 3.2453 to 3.6603. We kept both at 0.1 in the selected model. Group D tested these choices at three layers, so their individual effects at one layer remain unknown. [6]

**Head allocation.** At total width 64, one wide head outscored four narrow heads by 0.72 BLEU. That comparison used three layers. The single-layer winner used eight heads at width 128. Combining the two results would require a new experiment. [9, 11]

**Depth.** Each extra layer adds transformations that must learn from the same 5,000 caption pairs. A shallower network may fit the task with fewer updates or be less prone to memorizing the training captions. To separate these explanations, we would compare training and validation losses throughout both runs.

The earlier 500-update study also changed depth, decoding and regularization. It cannot isolate the effect of Adam’s coefficients or warmup. Section 8.3 keeps those settings fixed.

## 8.3   Reducing depth at fixed training budget

We compared the expanded baseline with C_N1. Both used 5,000 training pairs, width 128, feed-forward width 512, eight heads, separate embedding and output matrices, and beam size four. Only the layer count changed. We compared the models within each seed. [5, 6]

**Table 10.** Three-seed means from the original matrix. Relative changes use unrounded values and the three-layer baseline as the denominator. [6]

| Metric | Three layers | One layer | Change | Relative |
| --- | ---: | ---: | ---: | ---: |
| **Validation BLEU** | **18.08** | **22.08** | **+4.00** | **+22.12%** |
| Validation NLL | 3.2453 | 3.0930 | −0.1523 | −4.69% |
| Perplexity | 25.67 | 22.04 | −3.63 | −14.13% |
| Parameters | 2,929,056 | 2,003,360 | −925,696 | −31.60% |
| Training time (s) | 363.89 | 108.43 | −255.46 | −70.20% |
| Decoding time (s) | 39.63 | 11.84 | −27.79 | −70.12% |

The primary result is a gain of 4.00 BLEU points. The relative gain of 22.12% refers to BLEU. Sentence accuracy is a separate measure. Timing differences are descriptive because groups ran on separate CPU runners.

![One layer minus three at each seed](figures-en/depth-gains.png)

**Figure 9.** One layer minus three at each seed. Mean gains were +4.00 BLEU in the original matrix and +3.96 in the independent rerun. Both batches used the same three seeds. [6, 10]

### Why reducing depth saves parameters

Each removed encoder–decoder layer pair eliminates three attention modules and two feed-forward blocks, including their normalization terms. Substituting d = 128 and f = 512 in the formula from Section 4 gives 462,848 parameters per pair.

$$
P_3-P_1=(3-1)\times462{,}848=925{,}696
$$

The embedding and output matrices stay fixed, so removing two thirds of the layers saves 31.60% of all weights. Weight tying would save 1,024,000 parameters in the separate cost benchmark. We did not tie the weights in C_N1 or add the two savings together. [8]

The wider model reached a slightly lower NLL (3.0787) but used 8.61 million weights and scored 21.20 BLEU. C_N1 achieved the highest mean BLEU while using fewer parameters than the baseline. This exploratory comparison used validation data only.

## 9   Independent reproduction and conclusions

### Recovery and retraining answer different questions

The first 42 models trained successfully in about 84 minutes of parallel workflow time. The final summary searched the wrong directory. Merge #4 recovered the six existing artifacts without training. Matrix #4 then independently trained all 42 models. Summing the original training timers gives 3.99 hours, plus 0.50 hours of decoding. Parallel jobs overlap. [6, 10]

**Table 11.** All six configurations with changed predictions. The other eight configurations matched at all three seeds. Δ is the rerun mean minus the archive mean. [10]

| Configuration | Archive BLEU | Rerun BLEU | ΔBLEU | Rank in both |
| --- | ---: | ---: | ---: | ---: |
| **C_N1** | **22.081** | **22.043** | **−0.038** | **1** |
| C_w256 | 21.200 | 21.373 | +0.173 | 2 |
| C_N2 | 20.227 | 20.271 | +0.044 | 3 |
| B_dk8 | 16.836 | 16.692 | −0.144 | 10 |
| C_N4 | 16.564 | 16.273 | −0.291 | 12 |
| B_dk4 | 14.822 | 15.126 | +0.304 | 13 |

The two batches agreed on all 14 ranks (Spearman ρ = 1.000). Of 42 matched pairs, 24 had identical predictions and 18 differed. The largest single change was +0.593 BLEU for C_w256 at seed 11. All configuration means stayed within the project’s one-point tolerance. Matching data, seeds and batch order did not guarantee identical predictions.

### Model selection under a fixed budget

For this caption task and budget, we would start with one layer per stack, width 128, eight heads, sinusoidal positions, dropout 0.1 and smoothing 0.1. This exact configuration led the archive at 22.08 BLEU and the rerun at 22.04. It reduced the parameter count by 31.60% and lowered validation NLL. Table 10 gives the complete cost comparison. [6, 10]

The original eight-head advantage held across two machines in the 500-step study. In the expanded study, four heads led the head sweep, and splitting width 64 hurt the fixed models’ average BLEU. No single head count won throughout. In particular, the matched comparison used three-layer models. Combining its winner with the shallow model would create an untested configuration.

**Limits.** The matrix used a shared validation set for comparison and selection. Its top score may overstate performance on unseen captions. We also sampled only one training pool. The rerun checks repeatability on those data and adds no new seed values.

### Further work

We would vary depth and head partition in one matched experiment, add training seeds, and record training and validation curves at fixed intervals. A direct difference of the two width-specific effects would test interaction. We would freeze the choice before scoring the reserved test set.

## Appendix   Secondary results and evidence

**Table 12.** Differences from each batch’s own eight-head baseline. The seven secondary BLEU tests form a separate Holm family. Intervals resample sentences with the three seeds fixed. [11]

| Batch | System | ΔBLEU | Sentence 95% CI | Raw p | Holm p |
| --- | --- | ---: | ---: | ---: | ---: |
| F | F_h1_dk16 | −1.44 | [−1.89, −0.99] | 0.0001 | 0.0007 |
| F | F_h2_dk16 | −1.17 | [−1.59, −0.77] | 0.0001 | 0.0007 |
| F | F_h4_dk16 | −0.06 | [−0.49, +0.37] | 0.7666 | 0.7666 |
| F | F_h1_dk64 | +0.66 | [+0.22, +1.08] | 0.0023 | 0.0046 |
| A | A_h1 | +0.81 | [+0.36, +1.28] | 0.0007 | 0.0021 |
| A | A_h4 | +0.93 | [+0.51, +1.35] | 0.0001 | 0.0007 |
| A | A_h16 | −1.41 | [−1.80, −1.00] | 0.0001 | 0.0007 |

The single 64-wide head beat its own baseline by 0.66 BLEU, with a seed interval of [−1.04, +2.36]. This comparison changes total width, parameter count and head count together. It answers a different question from the two matched tests in Table 8.

### References and replication records

[1] Vaswani et al. (2017). [Attention Is All You Need, §§3–6 and Tables 1–3](https://arxiv.org/pdf/1706.03762).

[2] Elliott et al. (2016). [Multi30K](https://aclanthology.org/W16-3210/), [Task 1 revision 2cc0f2d](https://github.com/multi30k/dataset/tree/2cc0f2d7c615b60e07e2d51bb5edc004444d7e0e).

[3] Harvard NLP. The Annotated Transformer. [Upstream code](https://github.com/harvardnlp/annotated-transformer/tree/debc9fd747bb2123160a98046ad1c2d4da44a567), [MIT notice](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/LICENSE-upstream.txt).

[4] Project team. Original experiment. [Data and subset](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/week4/data-check.md), [Run 3](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/week4/summary.md), [Codespaces rerun](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/week4/reproduction-log.md).

[5] Project team. Implementation. [Matrix settings](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/configs/abcde.json), [Training](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/week2/train.py), [Decoding](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/week2/decode.py), [F settings](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/configs/innov.json).

[6] Archived matrix. [ABCDE #2, 1d4c70a0](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/49011097150), [Merge #4, 2629be00](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/49110724788), [42 runs](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/abcde/runs.csv).

[7] Complexity. [Protocol](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/table1_complexity.py), [Archive](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/table1/measurements.csv), [Windows](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/table1/second-measurement/measurements.csv), [Actions retest](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/abcde/independent-20261213/table1-timings.csv).

[8] Scale and cost. [Counts](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/table2/params.csv), [Cost model](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/table2/cost.csv), [Independent verification](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/table2/independent-20261213/summary.md).

[9] Matched heads. [Innovation #2, f8a34663](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/49084000196), [15 runs](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/innov/runs.csv), [Parameter audit](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/innov/param_audit.csv).

[10] Independent matrix. [ABCDE #4, 2629be00](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/49110840470), [Drift analysis](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/abcde/drift.md), [42 pairs](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/abcde/independent-20261213/paired-runs.csv).

[11] Final paired analysis. [Methods](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/paired-randomization-review/README.md), [Statistics](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/paired-randomization-review/paired-results.csv), [Recalculation script](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/v2.2/results/paired-randomization-review/paired_randomization.py).

[12] Post (2018). [A Call for Clarity in Reporting BLEU Scores](https://aclanthology.org/W18-6319/).

[13] Kingma and Ba (2015). [Adam, Algorithm 1](https://arxiv.org/pdf/1412.6980#page=2).

### Version and scope

Project records link to release v2.2 (6f9b0927). We incorporated the provenance corrections on main at 9349887c. The frozen data package is tracked in Git. Retraining its tokenizer can change the manifest. The repository README gives the verification commands and artifact requirements.
