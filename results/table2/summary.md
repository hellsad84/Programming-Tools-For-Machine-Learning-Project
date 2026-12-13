# Table 2 — Transformer Parameter and Computational Cost Analysis

## 1. Research Objective

This study investigates the parameter efficiency and computational requirements of the Transformer architecture described in *Attention Is All You Need* (Vaswani et al., 2017).

Under restricted computational resources, we reproduce the parameter configurations of Transformer Base and Big, investigate the effects of weight tying, and quantify the computational savings achieved by a reduced-scale Transformer.

The study complements the translation performance and training cost comparisons in the original Table 2. It does not claim to reproduce the original WMT14 translation scores.

## 2. Experimental Environment

- Device: Apple Silicon CPU
- Operating system: macOS 15.4.1
- Python: 3.13.15
- PyTorch: 2.15.0
- CPU threads: 2
- Random seed: 11
- Implementation: Existing Annotated Transformer-based implementation
- Dataset for computational benchmarks: Synthetic fixed-length sequences

## 3. Parameter Count Reproduction

The theoretical parameter count was independently compared against the number of unique parameters in the constructed PyTorch models.

| Model | Theoretical parameters | Constructed model parameters | Difference |
|---|---:|---:|---:|
| Base Tied | 63,121,544 | 63,121,544 | 0 |
| Base Untied | 101,009,544 | 101,009,544 | 0 |
| Big Tied | 214,286,472 | 214,286,472 | 0 |
| Big Untied | 290,062,472 | 290,062,472 | 0 |
| Reduced Tied | 1,905,056 | 1,905,056 | 0 |
| Reduced Untied | 2,929,056 | 2,929,056 | 0 |

All six configurations achieved exact agreement between analytical and constructed parameter counts.

The tied Base and Big models differed from the published parameter counts by -2.89% and +0.60%, respectively. Both satisfy the predefined ±5% reproduction tolerance.

The remaining discrepancies may reflect differences in vocabulary size and implementation details.

**Evidence:** [params.csv](params.csv)

![Parameter Count Comparison](parameter_comparison.png)

## 4. Effect of Weight Tying

Sharing the source embedding, target embedding and output projection weights reduces the number of unique trainable parameters.

For vocabulary size V and model dimension d, three-way weight tying removes 2Vd independent parameters.

In the reduced Transformer, the number of parameters decreased from 2,929,056 to 1,905,056, corresponding to a reduction of approximately 34.96%.

However, both configurations produced exactly 376,700,928 counted FLOPs during the forward and backward passes with batch size 1 and source and target sequence lengths of 32.

| Metric | Tied | Untied |
|---|---:|---:|
| Forward FLOPs | 125,566,976 | 125,566,976 |
| Backward FLOPs | 251,133,952 | 251,133,952 |
| Total counted FLOPs | 376,700,928 | 376,700,928 |

These results demonstrate that parameter sharing reduces parameter storage without necessarily reducing dominant matrix multiplication operations.

**Evidence:** [flops.csv](flops.csv)

![Effect of Weight Tying](weight_tying_effect.png)

## 5. Computational Cost Across Model Scales

The dominant matrix multiplication FLOPs were estimated under a standardized workload with batch size 16 and source and target sequence lengths of 32.

| Model | Estimated training GFLOPs per step |
|---|---:|
| Transformer Base | 195.299 |
| Transformer Big | 661.182 |
| Reduced Transformer | 6.027 |

The reduced model requires approximately 96.91% fewer dominant matrix multiplication FLOPs than Base and 99.09% fewer than Big under this workload.

These results provide a quantitative justification for conducting the subsequent architecture ablation experiments at reduced scale.

The estimates exclude optimizer updates and operations outside the analytical counting scope.

**Evidence:** [cost.csv](cost.csv)

![Computational Cost](computational_cost.png)

## 6. Repeated CPU Throughput Benchmark

Five paired timing repetitions were conducted for the tied and untied reduced models. Each measurement used five warm-up updates followed by twenty timed updates.

The execution order was alternated to reduce systematic ordering effects.

| Metric | Tied | Untied |
|---|---:|---:|
| Mean throughput (tokens/s) | 16,787.40 | 16,508.38 |
| Sample SD (tokens/s) | 803.59 | 1,363.91 |
| Mean step latency (ms) | 61.12 | 62.40 |

Throughput counts both source and target tokens.

The mean paired throughput gain was approximately +2.15%, with a sample standard deviation of 8.45 percentage points. The tied model achieved higher throughput in only two of the five paired repetitions.

The approximate 95% confidence interval ranged from -8.34% to +12.64%, including zero.

Therefore, the measurements do not provide sufficient evidence of a consistent CPU training speed improvement from weight tying.

**Evidence:** [benchmark_repeats.csv](benchmark_repeats.csv) and [benchmark_summary.csv](benchmark_summary.csv)

![CPU Throughput](cpu_throughput.png)

## 7. Comparison with the Original Paper

The original Transformer Base and Big achieved 27.3 and 28.4 BLEU, respectively, on WMT14 English-to-German translation.

Their reported training costs were 3.3 × 10^18 and 2.3 × 10^19 FLOPs.

The present study reproduces the approximate parameter scales and investigates computational requirements rather than reproducing the original translation benchmark.

Direct numerical comparison of training FLOPs is limited by differences in batch size, sequence length, training steps, dataset and computational accounting methods.

The original GPU training durations are retained as literature reference values and are not inferred from local CPU measurements.

**Reference data:** [paper_reference.csv](paper_reference.csv)

## 8. Limitations

- The original WMT14 translation experiments were not repeated.
- The implementation uses pre-normalization rather than the original post-normalization architecture.
- The full-size models were constructed on the meta device for parameter counting, not trained.
- Computational measurements use synthetic fixed-length sequences.
- FLOP counting does not cover every operation involved in training.
- CPU throughput cannot be directly converted into P100 GPU-hours.
- Five short timing repetitions are insufficient to establish a robust speed advantage.
- Actual Multi30k training metrics from the new ablation baseline must be incorporated separately when available.

## 9. Conclusion

The parameter counts of Transformer Base and Big were reproduced within the predefined tolerance. Weight tying substantially reduced the number of unique parameters while leaving the counted dominant matrix multiplication FLOPs unchanged.

The reduced Transformer demonstrated substantially lower estimated computational requirements, supporting its use in resource-constrained architecture ablation experiments.

However, the CPU benchmark did not establish a consistent training speed advantage from weight tying.

Together, these findings provide a resource-focused complement to the original Table 2 and establish the computational justification for the reduced-scale Table 3 experiments.

## 10. Reproduction Commands

```bash
python -m experiments.table2_params
python -m experiments.table2_flops
python -m experiments.table2_cost
python -m experiments.table2_benchmark_repeat
python -m experiments.table2_plot
```

## References

Vaswani, A., et al. (2017). *Attention Is All You Need*. Advances in Neural Information Processing Systems, 30.

https://proceedings.neurips.cc/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf
