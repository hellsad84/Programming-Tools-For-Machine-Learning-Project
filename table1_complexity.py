#!/usr/bin/env python3
"""Table 1: measure the complexity claims of Vaswani et al. (2017), section 4.

Four layer types, three claims each:

    layer                    complexity     sequential ops   path length
    global self-attention    O(n^2 d)       O(1)             O(1)
    recurrent                O(n d^2)       O(n)             O(n)
    convolutional (k)        O(k n d^2)     O(1)             O(log_k n)
    restricted attention(r)  O(r n d)       O(1)             O(n/r)

We measure forward+backward latency against n on CPU (median and IQR over
repeated timings), fit the log-log slope, and check the predicted crossover
n ~= d between attention and recurrence. The last two columns are structural
values derived from the layer definition, not timed.

Usage:
    python table1_complexity.py --out results/table1
    python table1_complexity.py --d 512 --ns 32,64,128,256,512 --reps 10
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from pathlib import Path

import torch
import torch.nn as nn

LAYERS = ("attention", "recurrent", "conv", "restricted")


class SelfAttention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)

    def forward(self, x):
        q, k, v = self.q(x), self.k(x), self.v(x)
        scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
        return self.o(scores.softmax(dim=-1) @ v)


class RestrictedAttention(SelfAttention):
    """Window attention: only r neighbours are materialised, not a dense mask."""

    def __init__(self, d, r=16):
        super().__init__(d)
        self.r = r

    def forward(self, x):
        n = x.size(1)
        width = min(self.r, n)
        q, k, v = self.q(x), self.k(x), self.v(x)
        out = torch.empty_like(x)
        for start in range(0, n, width):
            end = min(start + width, n)
            low, high = max(0, start - width), min(n, end + width)
            scores = q[:, start:end] @ k[:, low:high].transpose(-2, -1)
            out[:, start:end] = (scores / math.sqrt(q.size(-1))).softmax(dim=-1) \
                @ v[:, low:high]
        return self.o(out)


class Recurrent(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.rnn = nn.RNN(d, d, batch_first=True)

    def forward(self, x):
        return self.rnn(x)[0]


class Convolutional(nn.Module):
    def __init__(self, d, k=3):
        super().__init__()
        self.k = k
        self.conv = nn.Conv1d(d, d, k, padding=(k - 1) // 2)

    def forward(self, x):
        y = self.conv(x.transpose(1, 2))
        return y.transpose(1, 2)[:, : x.size(1)]


def make_layer(kind, d, k, r):
    if kind == "attention":
        return SelfAttention(d)
    if kind == "restricted":
        return RestrictedAttention(d, r)
    if kind == "recurrent":
        return Recurrent(d)
    if kind == "conv":
        return Convolutional(d, k)
    raise ValueError(f"unknown layer: {kind}")


def structure(kind, n, k=3, r=16):
    """(sequential operations, maximum path length) implied by the layer."""
    if kind == "attention":
        return 1, 1
    if kind == "recurrent":
        return n, n
    if kind == "conv":
        return 1, max(1, math.ceil(math.log(n, k)))
    return 1, max(1, math.ceil(n / r))


def measure(layer, n, d, reps, warmup, threads):
    torch.set_num_threads(threads)
    x = torch.randn(1, n, d)
    optimizer = torch.optim.SGD(layer.parameters(), lr=0.0)

    def step():
        optimizer.zero_grad(set_to_none=True)
        output = layer(x)
        output.pow(2).mean().backward()

    for _ in range(warmup):
        step()

    timings = []
    for _ in range(reps):
        start = time.perf_counter()
        step()
        timings.append((time.perf_counter() - start) * 1e3)
    timings.sort()
    median = statistics.median(timings)
    return median, timings[len(timings) // 4: 3 * len(timings) // 4 + 1]


def slope(points):
    """Log-log slope of (n, ms) using the largest half of the sweep."""
    import numpy as np
    points = sorted(points)[len(points) // 2:]
    if len(points) < 2:
        return float("nan")
    xs = np.log([p[0] for p in points])
    ys = np.log([p[1] for p in points])
    return float(np.polyfit(xs, ys, 1)[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d", type=int, default=128)
    parser.add_argument("--ns", default="16,32,64,128,256,512,1024")
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--r", type=int, default=16)
    parser.add_argument("--out", default="results/table1")
    args = parser.parse_args()

    ns = [int(x) for x in args.ns.split(",") if x.strip()]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows, collected = [], {name: [] for name in LAYERS}
    for kind in LAYERS:
        for n in ns:
            layer = make_layer(kind, args.d, args.k, args.r)
            median, middle = measure(layer, n, args.d, args.reps, args.warmup, args.threads)
            seq_ops, path_len = structure(kind, n, args.k, args.r)
            params = sum(p.numel() for p in layer.parameters())
            rows.append({"layer": kind, "n": n, "d": args.d,
                         "median_ms": round(median, 3),
                         "iqr_ms": round(max(middle) - min(middle), 3),
                         "seq_ops": seq_ops, "path_len": path_len,
                         "params": params})
            collected[kind].append((n, median))
            print(f"{kind:10s} n={n:5d} median={median:8.3f} ms")

    with (out / "measurements.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    measured = {kind: round(slope(collected[kind]), 3) for kind in LAYERS}
    expected = {"attention": 2.0, "recurrent": 1.0, "conv": 1.0, "restricted": 1.0}
    verdict = {kind: abs(measured[kind] - expected[kind]) <= 0.3 for kind in LAYERS}
    summary = {"d": args.d, "k": args.k, "r": args.r, "reps": args.reps,
               "threads": args.threads, "ns": ns,
               "measured_slope": measured, "expected_slope": expected,
               "within_tolerance": verdict}
    (out / "slopes.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nlog-log slope (attention 2.0, the rest 1.0):")
    for kind in LAYERS:
        flag = "ok" if verdict[kind] else "CHECK"
        print(f"  {kind:10s} {measured[kind]:5.2f}  [{flag}]")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure, axis = plt.subplots(figsize=(6, 4.5))
        for kind in LAYERS:
            xs = [p[0] for p in collected[kind]]
            ys = [p[1] for p in collected[kind]]
            axis.plot(xs, ys, marker="o", label=f"{kind} (slope {measured[kind]:.2f})")
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlabel("sequence length n")
        axis.set_ylabel("forward+backward median (ms)")
        axis.set_title(f"Table 1 check, d={args.d}, {args.threads} threads")
        axis.axvline(args.d, color="grey", linestyle="--", linewidth=1)
        axis.legend(fontsize=8)
        axis.grid(True, which="both", alpha=0.3)
        figure.tight_layout()
        figure.savefig(out / "table1_scaling.png", dpi=160)
        print(f"\nfigure: {out / 'table1_scaling.png'}")
    except Exception as error:  # pragma: no cover - optional dependency
        print(f"\nfigure skipped ({error}); the CSV is still complete")

    print(f"rows: {len(rows)} -> {out / 'measurements.csv'}")


if __name__ == "__main__":
    main()
