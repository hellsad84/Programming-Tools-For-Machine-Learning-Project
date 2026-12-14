"""Reproduce the nine report figures and six supporting plots from local data.

Usage: python plot_report.py [--out DIRECTORY] [--formats png pdf svg] [--extras]
Requires Python 3.10+, Matplotlib and NumPy. No network or training required.
"""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA = Path(__file__).resolve().parent / "data"
SEEDS = (11, 22, 33)
INK, MID, GRID = "#101010", "#545454", "#D9D9D9"


def read(name):
    with (DATA / f"{name}.csv").open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


MATRIX = read("matrix")
INNOVATION = read("innovation")
CONFIG = json.loads((DATA / "abcde.json").read_text(encoding="utf-8"))
STATS = [r for r in read("statistics") if r["family"] == "primary" and r["metric"] == "BLEU"]


def by_seed(rows, field):
    rows = sorted(rows, key=lambda row: int(row["seed"]))
    if tuple(int(row["seed"]) for row in rows) != SEEDS:
        raise ValueError(f"Expected exactly one row per seed for {field}")
    return np.array([float(row[field]) for row in rows])


def scores(name, batch=None):
    if batch is None:
        batch = INNOVATION if name.startswith("F_") else MATRIX
    return by_seed([r for r in batch if r["config"] == name], "bleu")


def check_data():
    for batch, count in [(MATRIX, 42), (INNOVATION, 15)]:
        if len(batch) != count or any(int(r["steps"]) != 3000 for r in batch):
            raise ValueError("Unexpected number of rows or update budget")
        for config in {r["config"] for r in batch}:
            scores(config, batch)
    for key in ("ids_sha256", "manifest_sha256"):
        if len({r[key] for r in MATRIX + INNOVATION}) != 1:
            raise ValueError(f"Different {key} values")
    np.testing.assert_allclose(scores("base"), scores("base", INNOVATION), atol=1e-6)
    for row in STATS:
        # A_h1 and A_h4 match the independent rerun at all three seeds.
        delta = scores(row["system"]) - scores(row["reference"])
        np.testing.assert_allclose(delta, [float(row[f"delta_s{s}"]) for s in SEEDS], atol=1e-6)


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.3, "text.color": INK,
        "axes.labelcolor": INK, "axes.edgecolor": GRID, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
        "axes.axisbelow": True, "axes.labelpad": 5, "axes.titlesize": 10.7,
        "axes.titleweight": "bold", "grid.color": GRID, "grid.linewidth": 0.65,
        "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
        "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "multi30k",
    })


def legend(ax, columns=2):
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=columns,
              fontsize=9.6, borderaxespad=0, columnspacing=1.2, handlelength=1.8,
              handletextpad=0.4)


def schedule():
    """Figure 1. The configured Noam schedule, in units of 0.001."""
    fig, ax = plt.subplots(figsize=(7.25, 1.76))
    for name, color, line in [("base", INK, "-"), ("C_w256", MID, "--")]:
        cfg = CONFIG[name]
        t = np.arange(1, cfg["steps"] + 1, dtype=float)
        d, w = cfg["d_model"], cfg["warmup"]
        rate = cfg["lr_scale"] * d**-0.5 * np.minimum(t**-0.5, t * w**-1.5)
        ax.plot(t, 1000 * rate, line, color=color, lw=2, label=f"Model width {d}")
    ax.axvline(w, ls=":", color=MID)
    ax.set(xticks=[1, 400, 1000, 1500, 2000, 2500, 3000], ylabel="Rate × 1,000",
           xlabel="Schedule step", xlim=(0, 3000), ylim=(0, 1.22), yticks=np.arange(0, 1.21, .3))
    ax.legend(loc="upper right", ncol=2, fontsize=9.6)
    return fig


def paired_heads():
    """Figure 2. All signs are eight heads minus one on 5,000 pairs."""
    fig, ax = plt.subplots(figsize=(7, 2.05))
    groups = []
    for name in ("early-gains", "early-rerun"):
        groups.append(by_seed([r for r in read(name) if r["training_pairs"] == "5000"], "bleu_gain"))
    groups.append(scores("base") - scores("A_h1"))
    labels = ["500 updates, Run 3", "500 updates, rerun", "3,000 updates, A"]
    for i, (values, marker, label) in enumerate(zip(groups, "osD", labels)):
        ax.plot(np.arange(3) + (i - 1) * .125, values, marker, ms=7, color=INK,
                markerfacecolor=[INK, "white", "#888888"][i], label=label)
    ax.set(xticks=range(3), xticklabels=[f"Seed {s}" for s in SEEDS], xlim=(-.46, 2.46),
           ylim=(-2.55, 2.85), yticks=range(-2, 3), ylabel="BLEU, 8 heads − 1")
    ax.axhline(0, color=MID, lw=1.15)
    legend(ax, 3)
    return fig


def latency():
    """Figure 3. Show all seven archived medians on logarithmic axes."""
    fig, ax = plt.subplots(figsize=(7, 2.5))
    lengths = [16, 32, 64, 128, 256, 512, 1024]
    layers = [("attention", "Global attention", "o", "-", INK),
              ("recurrent", "Recurrent", "s", "--", MID),
              ("conv", "Convolution", "^", "-.", INK),
              ("restricted", "Local attention", "D", ":", MID)]
    for key, label, marker, line, color in layers:
        data = {int(r["n"]): float(r["median_ms"]) for r in read("latency") if r["layer"] == key}
        ax.plot(lengths, [data[n] for n in lengths], marker=marker, ls=line, color=color,
                lw=1.9, ms=5, label=label, markerfacecolor="white" if line == ":" else color)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xticks(lengths, labels=lengths)
    ticks = [.5, 1, 2, 4, 8, 16, 32, 64]
    ax.set_yticks(ticks, labels=ticks)
    ax.set(xlabel="Sequence length in tokens", ylabel="Median time (ms)", ylim=(.30, 80))
    legend(ax, 4)
    return fig


def throughputs(source):
    rows = read(source)
    def series(tied):
        data = {int(r["repeat"]): float(r["tokens_per_second"]) for r in rows
                if r["weight_tying"] == str(tied)}
        return np.array([data[i] for i in range(1, 6)])
    return series(True), series(False)


def tying():
    """Figure 4. Use five paired ratios and a 95% t interval with four degrees of freedom."""
    fig, ax = plt.subplots(figsize=(7, 1.6))
    for i, name in enumerate(["archive", "retest"]):
        tied, untied = throughputs(name)
        pct = 100 * (tied / untied - 1)
        half = 2.776445 * stdev(pct) / np.sqrt(5)
        ax.errorbar(mean(pct), 1 - i, xerr=half, fmt="D", capsize=5, color=INK, ms=7, lw=2)
        ax.scatter(pct, .76 - i + np.linspace(-.075, .075, 5), s=25, color=MID)
    ax.axvline(0, color=MID, ls="--")
    ax.set(xticks=range(-10, 18, 5), xlim=(-10.5, 18), ylim=(-.48, 1.34), yticks=[0, 1],
           yticklabels=["Independent", "Archive"], xlabel="Throughput change with shared weights (%)")
    ax.grid(False)
    ax.grid(axis="x")
    return fig


def panels(specs, batch):
    """One sample SD around the mean across the three training seeds."""
    fig, axes = plt.subplots(1, 2, figsize=(7.45, 2.28), sharey=True, gridspec_kw={"wspace": .12})
    for ax, (title, names, ticks, xlabel) in zip(axes, specs):
        for j, name in enumerate(names):
            vals = scores(name, batch)
            mu, sd = mean(vals), stdev(vals)
            ax.errorbar(j, mu, yerr=sd, fmt="s" if name == "base" else "o", lw=1.7,
                        ms=6, capsize=4, color=INK, mfc="white" if name == "base" else INK)
            ax.text(j, mu + sd + .24, f"{mu:.2f}", ha="center", fontsize=9.4, weight="bold")
        ax.set_xticks(range(len(ticks)), ticks)
        ax.set(xlim=(-.54, len(ticks) - .46), xlabel=xlabel, title=title)
    axes[0].set_ylabel("Validation BLEU")
    axes[0].set_ylim(13.7, 21.25 if batch is MATRIX else 20.8)
    return fig


def heads():
    """Figure 5. Head partition and key-width ablations."""
    return panels([
        ("A   Fixed model width", ["A_h1", "A_h4", "base", "A_h16"], [1, 4, 8, 16], "Heads"),
        ("B   Eight heads", ["B_dk4", "B_dk8", "base"], [4, 8, 16], "Key width per head"),
    ], MATRIX)


def capacity():
    """Figure 6. Five observed configurations, without interpolating between models."""
    fig, ax = plt.subplots(figsize=(7.25, 2.18))
    for name, label in [("C_N1", "1 layer"), ("C_N2", "2 layers"), ("base", "3 layers"),
                        ("C_N4", "4 layers"), ("C_w256", "Wider, 3 layers")]:
        x = int(next(r["params"] for r in MATRIX if r["config"] == name)) / 1e6
        y = scores(name)
        wide = name == "C_w256"
        ax.errorbar(x, mean(y), yerr=stdev(y), fmt="D" if wide else "o", capsize=4,
                    ms=7, lw=2, color=INK, mfc="white" if name == "base" else INK)
        ax.text(x + (-.3 if wide else .23), mean(y) - .19, f"{label}   {mean(y):.2f}",
                ha="right" if wide else "left", fontsize=9.7, weight="bold")
    ax.set(xlim=(1.55, 9.05), ylim=(15.65, 22.9), yticks=[16, 18, 20, 22],
           xlabel="Trainable parameters (millions)", ylabel="Validation BLEU")
    return fig


def partition():
    """Figure 7. Both panels use the same innovation batch."""
    return panels([
        ("A   Each head has width 16", ["F_h1_dk16", "F_h2_dk16", "F_h4_dk16", "base"],
         ["1 × 16", "2 × 16", "4 × 16", "8 × 16"], "Heads × width per head"),
        ("B   Total width held at 64", ["F_h1_dk64", "F_h4_dk16"], ["1 × 64", "4 × 16"],
         "Heads × width per head"),
    ], INNOVATION)


def intervals():
    """Figure 8. Plot the released interval endpoints. No resampling occurs here."""
    fig, ax = plt.subplots(figsize=(7, 2.05))
    for y, batch in [(1, "innov"), (0, "abcde")]:
        row = next(r for r in STATS if r["batch"] == batch)
        mu = float(row["delta_mean"])
        for k, shift, label, marker in [("corpus", .135, "Validation sentences", "o"),
                                        ("seed", -.135, "Training seeds", "D")]:
            lo, hi = [float(row[f"{k}_ci_{side}"]) for side in ("low", "high")]
            ax.errorbar(mu, y + shift, xerr=[[mu - lo], [hi - mu]], fmt=marker, color=INK,
                        ms=6.5, lw=1.8, capsize=4, label=label if y else None,
                        mfc=INK if k == "corpus" else "white")
    ax.set(yticks=[0, 1], yticklabels=["Width 128", "Width 64"], xticks=range(-3, 4),
           xlim=(-3.25, 3.25), ylim=(-.44, 1.45), xlabel="BLEU difference, four heads minus one")
    ax.grid(False)
    ax.grid(axis="x")
    ax.axvline(0, color=MID, ls="--", lw=1.2)
    legend(ax)
    return fig


def early_study():
    """Earlier Word report, paired one- and eight-head scores from Run 3."""
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8, 3.1))
    for ax, size in zip(axes, [5000, 2500]):
        rows = [r for r in read("early-runs") if int(r["training_pairs"]) == size]
        for seed, mark, line in zip(SEEDS, "osD", ["-", "--", ":"]):
            vals = sorted((int(r["heads"]), float(r["bleu"])) for r in rows if int(r["seed"]) == seed)
            ax.plot([0, 1], [v for _, v in vals], color=INK, marker=mark, ls=line, label=str(seed))
        ax.set(xticks=[0, 1], xticklabels=["1 head", "8 heads"], xlim=(-.15, 1.15),
               ylim=(3, 9), title=f"{size:,} training pairs")
    axes[0].set_ylabel("Validation BLEU")
    axes[0].legend(title="Training seed", loc="upper left", ncol=3, fontsize=9)
    return fig


def single_width():
    """Supplement. The single-head width 128 uses the archived A_h1."""
    fig, ax = plt.subplots(figsize=(7, 3.1))
    for x, name in [(16, "F_h1_dk16"), (64, "F_h1_dk64"), (128, "A_h1"), (64, "F_h4_dk16")]:
        y = scores(name)
        four = name == "F_h4_dk16"
        ax.errorbar(x, mean(y), yerr=stdev(y), fmt="s" if four else "o", color=INK,
                    capsize=5, ms=7, mfc="white" if four else INK)
        ax.annotate(f"{'4 heads' if four else '1 head'}  {mean(y):.2f}", (x, mean(y)),
                    xytext=(-10 if x == 128 else 10, 0), textcoords="offset points",
                    ha="right" if x == 128 else "left", va="center")
    ax.set(xticks=[16, 64, 128], xlim=(9, 136), xlabel="Total projection width",
           ylabel="Validation BLEU", title="One head and the matched four-head control")
    return fig


def cost_chart(kind):
    """Supplement. Redraw the four cost exhibits using the archived CSVs."""
    fig, ax = plt.subplots(figsize=(7, 3.3))
    models = ["Reduced", "Base", "Big"]
    counts = {r["model"]: int(r["actual_params"]) / 1e6 for r in read("parameters")}
    if kind == "parameters":
        for i, key in enumerate(["Tied", "Untied"]):
            y = [counts[f"{m}_{key}"] for m in models]
            bars = ax.bar(np.arange(3) + (i - .5) * .37, y, .37, label=key, color=["white", MID][i],
                          edgecolor=INK, hatch=["///", ""][i])
            ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set(xticks=range(3), xticklabels=models, ylim=(0, 335), ylabel="Parameters (millions)")
        ax.legend()
    elif kind == "throughput":
        for i, source in enumerate(["archive", "retest"]):
            for j, values in enumerate(throughputs(source)):
                ax.errorbar(i + (j - .5) * .18, mean(values), yerr=stdev(values), color=INK,
                            fmt="os"[j], mfc=[INK, "white"][j], capsize=5,
                            label=["Tied", "Untied"][j] if i == 0 else None)
        ax.set(xticks=[0, 1], xticklabels=["Archive", "Retest"], xlim=(-.45, 1.45),
               ylabel="Tokens per second (mean ± SD)")
        legend(ax)
    else:
        if kind == "savings":
            values = [100 * (1 - counts[m + "_Tied"] / counts[m + "_Untied"]) for m in models]
            ax.set(ylabel="Parameters saved by tying (%)", ylim=(0, 45))
        else:
            work = {r["model"]: float(r["training_matmul_flops_per_step"]) / 1e9
                    for r in read("cost") if r["steps"] == "3000"}
            values = [work[m + "_Tied"] for m in models]
            ax.set(yscale="log", ylabel="GFLOPs per step (log scale)", ylim=(1, 1600))
        bars = ax.bar(models, values, color="#DDDDDD", edgecolor=INK, width=.55)
        ax.bar_label(bars, fmt="%.2f", padding=4)
    return fig



def depth_gains():
    """Figure 9. Same-seed BLEU changes for reducing depth, in two batches."""
    rows = read("paired-runs")
    fig, ax = plt.subplots(figsize=(7.15, 1.87))
    for offset, key, marker, fill, label in [
        (-.11, "archive_bleu", "o", INK, "Original matrix"),
        (.11, "rerun_bleu", "s", "white", "Independent rerun"),
    ]:
        base = by_seed([r for r in rows if r["config"] == "base"], key)
        shallow = by_seed([r for r in rows if r["config"] == "C_N1"], key)
        if key == "archive_bleu":
            np.testing.assert_allclose(shallow - base, scores("C_N1") - scores("base"))
        gains = shallow - base
        x = np.arange(3) + offset
        ax.plot(x, gains, marker, color=INK, mfc=fill, ms=6.5, label=label)
        for i, gain in zip(x, gains):
            ax.annotate(f"{gain:+.2f}", (i, gain), xytext=(-9 if offset < 0 else 9, 0),
                        textcoords="offset points", ha="right" if offset < 0 else "left",
                        va="center", fontsize=10)
    ax.set(xticks=range(3), xticklabels=[f"Seed {s}" for s in SEEDS], xlim=(-.54, 2.54),
           ylim=(3.46, 4.51), yticks=[3.5, 3.75, 4.0, 4.25, 4.5],
           ylabel="BLEU gain over base")
    legend(ax)
    return fig


FIGURES = {
    "schedule": schedule, "paired-heads": paired_heads, "latency": latency, "tying": tying,
    "heads": heads, "capacity": capacity, "partition": partition, "intervals": intervals, "depth-gains": depth_gains,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("figures"))
    parser.add_argument("--formats", nargs="+", choices=["png", "pdf", "svg"], default=["png"])
    parser.add_argument("--extras", action="store_true", help="Also draw the six supporting plots")
    args = parser.parse_args()
    check_data()
    style()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = FIGURES.copy()
    if args.extras:
        jobs.update({"early-study": early_study, "single-width": single_width})
        for key in ["parameters", "savings", "cost", "throughput"]:
            jobs[key] = lambda key=key: cost_chart(key)
    for number, (name, draw) in enumerate(jobs.items(), start=1):
        fig = draw()
        for fmt in args.formats:
            fig.savefig(args.out / f"{name}.{fmt}", dpi=260, bbox_inches="tight",
                        pad_inches=.045, facecolor="white")
        plt.close(fig)
        print(f"{number:2}. {name}")


if __name__ == "__main__":
    main()
