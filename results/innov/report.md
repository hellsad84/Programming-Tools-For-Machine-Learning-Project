# 创新批次结果：等参切分（宽头 vs 多个窄头）

> **历史分析。** 本文保留原 bootstrap 检验及原结论供追溯。提交与引用请以[最终配对随机化分析](../paired-randomization-review/README.md)、[结果表](../paired-randomization-review/paired-results.csv)及[最终报告](../abcde/report-v2.pdf)为准。

15 次训练（5 配置 × 3 seed × 3,000 步、beam-4、1,014 验证句）在 run #2 完成，`checks` 19/19 步绿，三个 seed job 并行，配对统计由 `paired_stats.py` 出（种子层 + 语料层 bootstrap + Holm）。

## 一、数据可用性

| 检查 | 结果 |
|---|---|
| `runs.csv` 行数 | 15（5 配置 × 3 seed） |
| `t3f.csv` / `t3base.csv` | 12 行 / 3 行 |
| 参数量 | 5 个配置全对（`param_audit.csv`，模型实例逐位核对） |
| 验证集句子 ID | 15 次运行同一摘要 `b517c42b…`，与 42 次归档矩阵一致 |
| 步数 / 验证对数 | 全部 3,000 步 / 1,014 对 |
| 同批 base vs 归档 base | **逐位相同**：18.609958 / 17.760984 / 17.874763 |
| 表格可重建性 | 用三个 seed 的 ledger 重新 merge，三张表与 artifact 逐行相同 |

## 二、主表（均值 ± 样本 SD，n=3）

| 配置 | h | d_k=d_v | 总宽 | 参数量 | BLEU | Δ vs 同批 base | 验证 NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base` | 8 | 16 | 128 | 2,929,056 | 18.08 ± 0.46 | — | 3.2453 |
| `F_h1_dk16` | 1 | 16 | 16 | 2,409,936 | 16.64 ± 1.48 | −1.44 ± 1.94 | 3.2971 |
| `F_h2_dk16` | 2 | 16 | 32 | 2,484,096 | 16.91 ± 2.51 | −1.17 ± 2.38 | 3.2854 |
| `F_h4_dk16` | 4 | 16 | 64 | 2,632,416 | 18.02 ± 0.32 | −0.06 ± 0.73 | 3.2361 |
| `F_h1_dk64` | 1 | 64 | 64 | 2,632,416 | **18.74 ± 0.51** | **+0.66 ± 0.69** | **3.1894** |

## 三、主对照：4 头 vs 1 头（同宽、同参数）

| 总宽 | 配置对 | 语料层 ΔBLEU | 95% CI | Holm p | chrF Δ（CI, p） | 判读 |
|---:|---|---:|---|---:|---|---|
| **64** | `F_h4_dk16` vs `F_h1_dk64` | **−0.72** | **[−1.11, −0.33]** | **0.002** | −0.70（[−1.00, −0.42], 0.002） | 1 头更好，三种子同向 |
| **128** | `A_h4` vs `A_h1` | +0.12 | [−0.26, +0.54] | 0.637 | +0.10（[−0.19, +0.39], 0.531） | 分辨不出 |

逐 seed（宽 64）：s11 −1.05、s22 −0.83、s33 −0.27，全为负。
逐 seed（宽 128）：s11 +1.42、s22 −0.85、s33 −0.24，方向不一致；种子层区间 [−2.80, +3.03]。

## 四、次要比对

| 对照 | 语料层 ΔBLEU | 95% CI | Holm p |
|---|---:|---|---:|
| `F_h1_dk64` vs 同批 base | **+0.65** | [+0.23, +1.04] | **0.012** |
| `F_h4_dk16` vs 同批 base | −0.07 | [−0.47, +0.33] | 0.737 |
| `F_h2_dk16` vs 同批 base | −1.18 | [−1.60, −0.76] | 0.008 |
| `F_h1_dk16` vs 同批 base | −1.45 | [−1.90, −1.06] | 0.008 |
| `A_h4` vs 归档 base | +0.92 | [+0.52, +1.31] | 0.006 |
| `A_h1` vs 归档 base | +0.81 | [+0.36, +1.22] | 0.006 |
| `A_h16` vs 归档 base | −1.42 | [−1.79, −1.02] | 0.006 |

## 五、结论（按开跑前锁定的判读规则）

规则：*两种宽度的 4 头对 1 头若同向、语料层 CI 均排除零且校正 p<0.05，可报告一致切分效应；方向相反则分宽度报告；区间跨零则写分辨力不足。*

- 宽 64：4×16 比 1×64 差 **0.72 BLEU**（CI 排除零，Holm p = 0.002）→ 切分有代价
- 宽 128：4×32 与 1×128 差 **+0.12**（CI 跨零，p = 0.637）→ 分辨力不足
- 两宽度方向相反 → **分宽度报告，不能说一致切分效应**

> 在总宽 64、参数量相同的条件下，把单个 64 维注意力头切成 4 个 16 维头使 BLEU 从 18.74 降到 18.02（−0.72，[−1.11, −0.33]，Holm p = 0.002，chrF 同向）；宽 128 下 4×32 与 1×128 的差别（+0.12）无法与零区分。切分是否划算取决于总宽：宽 64 时每头 16 维已近瓶颈，宽 128 时每头仍有 32 维余量。这与 B 组（固定 8 头、d_k 16→4 时 18.08 → 16.84 → 14.82）同机制——受限的是 d_k，不是头数。

副产品：`F_h1_dk64` 用 263 万参数（宽 64）比 293 万参数的 `base`（宽 128）高 **0.66 BLEU**（Holm p = 0.012）。参数更少、总宽更窄反而更好，说明该预算下注意力总投影宽度已过剩。

## 六、文件

```
results/innov/param_audit.csv        5 行参数量对账（模型实例）
results/innov/runs.csv               15 行逐 run
results/innov/t3f.csv                12 行（F 组）
results/innov/t3base.csv             3 行（同批 base）
results/innov/summary.md             汇总表
results/innov/report.md              本文件
results/innov/stats/paired_primary.csv            宽 64 主对照（BLEU + chrF）
results/innov/stats/paired_primary_abcde.csv      宽 128 主对照（BLEU + chrF）
results/innov/stats/paired_secondary_innov.csv    4 个 F 配置 vs 同批 base
results/innov/stats/paired_secondary_abcde.csv    A_h1 / A_h4 / A_h16 vs 归档 base
results/innov/stats/paired_summary.md             全部对照的汇总（含判读规则）
results/innov/stats/paired_summary.json           机器可读版本
```

宽 128 的语料层统计来自归档 artifact `abcde-A`（42 次矩阵那次 run 的逐句预测），解压后通过
`python paired_stats.py --innov runs/innov --abcde <dir>/runs/abcde` 复算；报告正文见
`results/abcde/report-v2.pdf` 第 5.6 节。
