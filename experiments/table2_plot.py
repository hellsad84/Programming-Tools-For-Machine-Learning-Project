import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path("results/table2")

TIED_COLOR = "#2878B5"
UNTIED_COLOR = "#9BA7B4"
PAPER_COLOR = "#D53740"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})


def read_csv(filename):
    with (ROOT / filename).open(
        encoding="utf-8", newline=""
    ) as file:
        return list(csv.DictReader(file))


def save_figure(fig, name):
    fig.tight_layout()

    for extension in ["png", "pdf"]:
        path = ROOT / f"{name}.{extension}"

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight"
        )

        print(f"Saved: {path}")

    plt.close(fig)


# Figure 1: Parameter count comparison
def plot_parameters():

    rows = {
        r["model"]: r
        for r in read_csv("params.csv")
    }

    models = ["Base", "Big", "Reduced"]

    tied = [
        int(rows[f"{m}_Tied"]["actual_params"]) / 1e6
        for m in models
    ]

    untied = [
        int(rows[f"{m}_Untied"]["actual_params"]) / 1e6
        for m in models
    ]

    x = np.arange(len(models))
    width = 0.32

    fig, ax = plt.subplots(figsize=(8, 5))

    bars1 = ax.bar(
        x - width / 2, tied, width,
        label="Tied",
        color=TIED_COLOR
    )

    bars2 = ax.bar(
        x + width / 2, untied, width,
        label="Untied",
        color=UNTIED_COLOR
    )

    paper = [
        float(rows[f"{m}_Tied"]["paper_params"]) / 1e6
        for m in ["Base", "Big"]
    ]

    ax.scatter(
        x[:2] - width / 2,
        paper,
        marker="D",
        color=PAPER_COLOR,
        label="Original paper",
        zorder=5
    )

    ax.bar_label(bars1, fmt="%.2f", padding=3)
    ax.bar_label(bars2, fmt="%.2f", padding=3)

    ax.set_xticks(x, models)
    ax.set_ylabel("Parameters (millions)")
    ax.set_title("Transformer Parameter Count Comparison")
    ax.set_ylim(0, max(untied) * 1.20)
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    save_figure(fig, "parameter_comparison")


# Figure 2: Weight tying vs computational cost
def plot_weight_tying():

    rows = {
        r["model"]: r
        for r in read_csv("flops.csv")
    }

    tied = rows["Reduced_Tied"]
    untied = rows["Reduced_Untied"]

    parameter_ratio = (
        float(tied["parameters"])
        / float(untied["parameters"])
        * 100
    )

    flop_ratio = (
        float(tied["counted_total_flops"])
        / float(untied["counted_total_flops"])
        * 100
    )

    x = np.arange(2)
    width = 0.32

    fig, ax = plt.subplots(figsize=(7, 5))

    bars1 = ax.bar(
        x - width / 2,
        [parameter_ratio, flop_ratio],
        width,
        label="Tied",
        color=TIED_COLOR
    )

    bars2 = ax.bar(
        x + width / 2,
        [100, 100],
        width,
        label="Untied",
        color=UNTIED_COLOR
    )

    ax.bar_label(bars1, fmt="%.2f%%", padding=3)
    ax.bar_label(bars2, fmt="%.2f%%", padding=3)

    ax.set_xticks(x, ["Parameters", "Counted FLOPs"])
    ax.set_ylabel("Relative to untied model (%)")
    ax.set_ylim(0, 125)
    ax.set_title("Effect of Weight Tying")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    save_figure(fig, "weight_tying_effect")


# Figure 3: Model computational cost
def plot_computational_cost():

    rows = {
        r["model"]: r
        for r in read_csv("cost.csv")
        if int(r["steps"]) == 3000
    }

    models = ["Reduced", "Base", "Big"]

    values = [
        float(
            rows[f"{m}_Tied"][
                "training_matmul_flops_per_step"
            ]
        ) / 1e9
        for m in models
    ]

    fig, ax = plt.subplots(figsize=(7, 5))

    bars = ax.bar(
        models,
        values,
        color=["#2878B5", "#718096", "#4A5568"]
    )

    ax.set_yscale("log")
    ax.bar_label(bars, fmt="%.2f", padding=4)

    ax.set_ylabel("GFLOPs per step (log scale)")
    ax.set_title("Estimated Training Computational Cost")
    ax.set_ylim(1, max(values) * 2)
    ax.grid(axis="y", which="both", alpha=0.2)

    save_figure(fig, "computational_cost")


# Figure 4: Repeated CPU throughput benchmark
def plot_cpu_throughput():

    rows = {
        r["model"]: r
        for r in read_csv("benchmark_summary.csv")
    }

    raw = read_csv("benchmark_repeats.csv")

    models = ["Reduced_Tied", "Reduced_Untied"]

    means = [
        float(rows[m]["mean_tokens_per_second"])
        for m in models
    ]

    stds = [
        float(rows[m]["sd_tokens_per_second"])
        for m in models
    ]

    fig, ax = plt.subplots(figsize=(7, 5))

    x = np.arange(2)

    ax.bar(
        x,
        means,
        yerr=stds,
        capsize=6,
        width=0.48,
        color=[TIED_COLOR, UNTIED_COLOR],
        alpha=0.8,
        label="Mean +/- sample SD"
    )

    for repeat in range(1, 6):

        pair = [
            float(next(
                r["tokens_per_second"]
                for r in raw
                if int(r["repeat"]) == repeat
                and r["model"] == m
            ))
            for m in models
        ]

        ax.plot(
            x, pair,
            marker="o",
            color="#444444",
            alpha=0.45,
            linewidth=0.8,
            markersize=4
        )

    ax.set_xticks(x, ["Tied", "Untied"])
    ax.set_ylabel("Source + target tokens/s")
    ax.set_title("CPU Training Throughput (5 Repeats)")
    ax.set_ylim(0, max(means) * 1.25)
    ax.grid(axis="y", alpha=0.2)
    ax.legend()

    save_figure(fig, "cpu_throughput")


def main():

    plot_parameters()
    plot_weight_tying()
    plot_computational_cost()
    plot_cpu_throughput()

    print("\nAll Table 2 figures generated successfully.")


if __name__ == "__main__":
    main()
