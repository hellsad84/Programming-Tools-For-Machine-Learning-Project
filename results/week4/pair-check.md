# Model and paired evaluation checks

Owner: Rui Tian (2260032786). Audited 29 November 2026. All six matched pairs passed the artifact checks in [full study #3](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/actions/runs/46258735586). The job completed successfully in 12 minutes 18 seconds, including both training steps and artifact upload. Commit: `361328351209034c0e6dac370de5db302605badf`. Artifact: `transformer-results-46258735586-1`. ZIP SHA-256: `076c25c319f90a2a6abbd08f1b8c593c81276d81162cd64190379f596ca99ecf`.

## Model diagram

```mermaid
flowchart TB
    S["Source tokens"] --> E0["Source embedding and sinusoidal positions"]
    E0 --> E["Encoder: self-attention, then feed-forward"]
    T["Generated target prefix"] --> D0["Target embedding and sinusoidal positions"]
    D0 --> D["Decoder: masked self-attention, cross-attention, then feed-forward"]
    E -->|Encoder memory| D
    D --> G["Vocabulary projection and log-softmax"]
    G --> N["Greedy next token"]
```

The [model wrapper](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/4ebac33e3816cf84a7251ae3e63aa558b5a94c57/week2/model.py) uses one encoder layer and one decoder layer from the [credited Transformer core](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/4ebac33e3816cf84a7251ae3e63aa558b5a94c57/starter_core.py). Each attention module projects queries, keys and values to width 128. The model reshapes each projection into one head of width 128 or eight heads of width 16. Concatenating the head outputs gives width 128 in both cases. The three input projections and the output projection keep the same shapes. The twelve measured models each report **1,871,776 parameters**.

Both use a feed-forward width of 256, dropout 0.1, sinusoidal positions and separate source embedding, target embedding and output weights for a 4,000-piece vocabulary. Training uses Adam at 0.001, batch size 16, 500 updates and four CPU threads. The [fixed configuration](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/blob/4ebac33e3816cf84a7251ae3e63aa558b5a94c57/configs/week2_cpu.json) records the optimizer and decoding settings.


## Baseline observations and extension pairs

| Training pairs | Seed | One-head BLEU | Eight-head BLEU | Gain | Examples / tokens per model | Checks |
|---:|---:|---:|---:|---:|---:|---|
| 5,000 | 11 | 5.6949 | 6.7522 | +1.0574 | 7,992 / 138,671 | Pass |
| 5,000 | 22 | 3.7283 | 6.1717 | +2.4434 | 7,992 / 138,654 | Pass |
| 5,000 | 33 | 5.9726 | 7.1667 | +1.1941 | 7,992 / 138,736 | Pass |
| 2,500 | 11 | 7.2411 | 8.2164 | +0.9753 | 7,964 / 138,208 | Pass |
| 2,500 | 22 | 4.8732 | 6.5917 | +1.7185 | 7,964 / 138,286 | Pass |
| 2,500 | 33 | 6.6213 | 6.8230 | +0.2017 | 7,964 / 138,175 | Pass |

## Methods and environment

The run recorded macOS 15.8.2 (24H232), Apple M1 (Virtual), arm64, image macos15 20261123.0558.1, Python 3.13.15 and PyTorch 2.15.0. For all 12 models the saved resolved config matched the expected config. The head count was the only setting that differed within each size/seed pair. The budget was 500 updates and the greedy decoding cap was 128 tokens. Every model had 1,871,776 parameters. Within each pair the batch-order SHA-256, observed example/token counts, scoring signature and manifest SHA-256 matched. All six smaller models matched T1's subset manifest `19e9a47fea8e3653aee34211751005c9deeaf3ca7f2ac3b0795ff1093e84c2ea`.

All 12 ordered ID files matched the 1,014 frozen validation IDs from the measured commit. Predictions, IDs and frozen source/reference lines matched the saved output hashes. Full-validation flags and source hashes were checked. Independent case-sensitive SacreBLEU 2.6.0 rescoring with 13a tokenization reproduced all twelve scores exactly. Each recorded NLL agreed with runs.csv. NLL was not independently recomputed from checkpoints.

## Extension audit

All three seeds favored eight heads at both sizes. Mean gains were +1.5650 BLEU for 5,000 pairs and +0.9652 for 2,500 pairs (sample SDs 0.7638 and 0.7584). The advantage decreased for every seed. Signed changes below use gain at 2,500 minus gain at 5,000.

| Seed | Change in paired BLEU gain |
|---:|---:|
| 11 | -0.08208613882388782 |
| 22 | -0.7249230996147524 |
| 33 | -0.9923561870067497 |

## Actions summary check

The following header and both rows were read from the full artifact. The GitHub job summary for run #3 matches the CSV header and both data rows in the downloaded artifact, including all displayed digits.

```csv
training_pairs,mean_gain,sample_sd,eight_wins,ties,seeds
5000,1.5649576185462273,0.7638359934631113,3,0,3
2500,0.9651691433977639,0.758428383143908,3,0,3
```

The measured helper and original workflow came from the course kit. [T2's workflow change](https://github.com/hellsad84/Programming-Tools-For-Machine-Learning-Project/pull/5) appends the full CSV after the report succeeds.
