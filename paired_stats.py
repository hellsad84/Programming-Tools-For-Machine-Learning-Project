#!/usr/bin/env python3
"""Paired statistics for the width-matched head-count experiment.

Two levels are reported separately because they answer different questions.

Training level (n = 3 seeds)
    Paired by seed: d_s = BLEU(system, s) - BLEU(reference, s). Reported as the
    mean, the three raw differences, the sample SD and a descriptive 95%
    interval with t(0.975, df=2) = 4.303. The exact sign-flip randomization test
    enumerates all 2^3 = 8 sign assignments, so its smallest attainable p is
    0.125: a seed-level p below 0.05 is impossible by construction and the report
    says so instead of quoting one.

Corpus level (1,014 shared sentences)
    Paired bootstrap over 1,000 sentence resamples on the same sentence ids, with
    corpus BLEU recomputed on every resample for both systems and the difference
    taken inside the resample (Koehn 2004). Resample indices are drawn once per
    seed and reused by every system and both metrics, so pairing stays exact; the
    1,000 differences are then averaged across the three fixed seeds. The
    two-sided p comes from that difference distribution, Holm-corrected within
    each family. chrF is recomputed the same way as a direction check.

Accepted run layouts
    <root>/<config>_s<seed>/eval/{metrics.json,valid.pred.de,valid.ref.de,valid.ids.txt}
i.e. exactly what week2.evaluate writes and what the Actions artifacts contain.

Usage
-----
    python paired_stats.py --innov runs/innov --abcde downloaded/abcde-A/runs/abcde
    python paired_stats.py --self-check --innov runs/innov --config F_h4_dk16
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

from sacrebleu.metrics import BLEU, CHRF

T_TWO_SIDED_DF2 = 4.303          # t(0.975, 2)
PRIMARY = (
    # (system, reference, batch, label) -- equal parameter count, equal width
    ("F_h4_dk16", "F_h1_dk64", "innov", "width 64: 4 heads vs 1 head"),
    ("A_h4", "A_h1", "abcde", "width 128: 4 heads vs 1 head"),
)
SECONDARY = (
    ("F_h1_dk16", "base", "innov", "F_h1_dk16 vs same-batch base"),
    ("F_h2_dk16", "base", "innov", "F_h2_dk16 vs same-batch base"),
    ("F_h4_dk16", "base", "innov", "F_h4_dk16 vs same-batch base"),
    ("F_h1_dk64", "base", "innov", "F_h1_dk64 vs same-batch base"),
    ("A_h1", "base", "abcde", "A_h1 vs replicated base"),
    ("A_h4", "base", "abcde", "A_h4 vs replicated base"),
    ("A_h16", "base", "abcde", "A_h16 vs replicated base"),
)


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #

def read_lines(path):
    return Path(path).read_text(encoding="utf-8").splitlines()


def load_run(root, config, seed):
    run_dir = Path(root) / f"{config}_s{seed}" / "eval"
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(metrics_path)
    return {
        "config": config, "seed": seed,
        "metrics": json.loads(metrics_path.read_text(encoding="utf-8")),
        "pred": read_lines(run_dir / "valid.pred.de"),
        "ref": read_lines(run_dir / "valid.ref.de"),
        "ids": read_lines(run_dir / "valid.ids.txt"),
    }


def load_batch(root, configs, seeds):
    runs = {}
    for config in configs:
        for seed in seeds:
            runs[(config, seed)] = load_run(root, config, seed)
    return runs


# --------------------------------------------------------------------------- #
# training level
# --------------------------------------------------------------------------- #

def mean_sd(values):
    if not values:
        return float("nan"), float("nan")
    if len(values) == 1:
        return values[0], 0.0
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return mean, math.sqrt(variance)


def signflip_p(values):
    """Exact two-sided sign-flip p over all 2^n assignments of the paired deltas."""
    count = len(values)
    observed = abs(sum(values) / count)
    hits = 0
    for mask in range(1 << count):
        signed = [value if (mask >> index) & 1 else -value
                  for index, value in enumerate(values)]
        if abs(sum(signed) / count) >= observed - 1e-12:
            hits += 1
    return hits / float(1 << count)


def describe_seed_deltas(pairs):
    """pairs: [(seed, system_bleu, reference_bleu)] -> dict."""
    deltas = [(seed, system - reference) for seed, system, reference in pairs]
    values = [delta for _, delta in deltas]
    mean, sd = mean_sd(values)
    half = T_TWO_SIDED_DF2 * sd / math.sqrt(len(values)) if len(values) > 1 else None
    return {
        "seeds": [seed for seed, _ in deltas],
        "deltas": [round(delta, 6) for _, delta in deltas],
        "delta_mean": round(mean, 6),
        "delta_sd": round(sd, 6),
        "ci95_low": round(mean - half, 6) if half is not None else None,
        "ci95_high": round(mean + half, 6) if half is not None else None,
        "p_signflip_seed": round(signflip_p(values), 6),
        "n_seeds": len(values),
    }


# --------------------------------------------------------------------------- #
# corpus level
# --------------------------------------------------------------------------- #

def resample_indices(size, resamples, rng_seed):
    """One set of index lists per seed, reused by every system and metric."""
    rng = random.Random(rng_seed)
    return [[rng.randrange(size) for _ in range(size)] for _ in range(resamples)]


def _bleu():
    return BLEU(tokenize="13a", lowercase=False)


def _chrf():
    return CHRF()


def _score(metric, hypotheses, references):
    return metric.corpus_score(hypotheses, [references]).score


def bootstrap_metric(system, reference, seeds, resamples, metric_name="bleu",
                     start_seed=11):
    """Returns (point estimate, resample deltas averaged over seeds, seed deltas)."""
    if metric_name == "bleu":
        metric = _bleu()
    elif metric_name == "chrf":
        metric = _chrf()
    else:
        raise ValueError(f"unknown metric {metric_name!r}")

    point_seed_deltas = []
    per_seed = []
    for seed in seeds:
        sys_run = system[seed]
        ref_run = reference[seed]
        if sys_run["ids"] != ref_run["ids"]:
            raise ValueError(f"seed {seed}: sentence ids differ between the two systems")
        sys_pred = list(sys_run["pred"])
        ref_pred = list(ref_run["pred"])
        gold = list(ref_run["ref"])
        deltas = []
        for index in resample_indices(len(gold), resamples, rng_seed=1000 * seed + start_seed):
            subset_gold = [gold[i] for i in index]
            delta = (_score(metric, [sys_pred[i] for i in index], subset_gold)
                     - _score(metric, [ref_pred[i] for i in index], subset_gold))
            deltas.append(delta)
        per_seed.append(deltas)
        point_seed_deltas.append((seed,
                                  _score(metric, sys_pred, gold),
                                  _score(metric, ref_pred, gold)))
    count = len(per_seed[0])
    averaged = [sum(chunk[index] for chunk in per_seed) / len(per_seed)
                for index in range(count)]
    return point_seed_deltas, averaged


def describe_bootstrap(averaged):
    ordered = sorted(averaged)
    count = len(ordered)
    low = ordered[max(0, int(round(0.025 * (count - 1))))]
    high = ordered[min(count - 1, int(round(0.975 * (count - 1))))]
    below = sum(1 for value in averaged if value <= 0.0)
    above = sum(1 for value in averaged if value >= 0.0)
    p = 2.0 * min((below + 1) / (count + 1), (above + 1) / (count + 1))
    return {
        "resamples": count,
        "delta_mean": round(sum(averaged) / count, 6),
        "ci95_low": round(low, 6),
        "ci95_high": round(high, 6),
        "p_bootstrap": round(min(1.0, p), 6),
    }


def holm(pvalues):
    order = sorted(range(len(pvalues)), key=lambda index: pvalues[index])
    total = len(pvalues)
    adjusted = [0.0] * total
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (total - rank) * pvalues[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted


# --------------------------------------------------------------------------- #
# one contrast
# --------------------------------------------------------------------------- #

def contrast(batch_runs, system_name, reference_name, seeds, resamples, label,
             metrics=("bleu", "chrf")):
    system = {seed: batch_runs[(system_name, seed)] for seed in seeds}
    reference = {seed: batch_runs[(reference_name, seed)] for seed in seeds}
    record = {"label": label, "system": system_name, "reference": reference_name,
              "metrics": {}}
    for metric_name in metrics:
        point_deltas, averaged = bootstrap_metric(
            system, reference, seeds, resamples, metric_name=metric_name)
        record["metrics"][metric_name] = {
            "seed_level": describe_seed_deltas(point_deltas),
            "corpus_level": describe_bootstrap(averaged),
        }
        for seed, system_bleu, reference_bleu in point_deltas:
            if metric_name != "bleu":
                continue
            for label, run, value in (("system", system[seed], system_bleu),
                                      ("reference", reference[seed], reference_bleu)):
                recorded = run["metrics"].get("bleu")
                if recorded is not None and abs(recorded - value) > 1e-6:
                    raise SystemExit(
                        f"seed {seed} {label} ({run['config']}): BLEU {value:.6f} does "
                        f"not match metrics.json ({recorded:.6f}) -- the bootstrap would "
                        f"be measuring a different number than the ledger")
    return record


# --------------------------------------------------------------------------- #
# self check
# --------------------------------------------------------------------------- #

def self_check(innov_root, config, seeds, resamples, metric_name="bleu"):
    """Comparing a system with itself must give exactly zero everywhere."""
    run = {seed: load_run(innov_root, config, seed) for seed in seeds}
    point_deltas, averaged = bootstrap_metric(
        run, run, seeds, resamples, metric_name=metric_name)
    problems = []
    if any(abs(delta) > 0.0 for _, delta in
           [(seed, system - reference) for seed, system, reference in point_deltas]):
        problems.append("seed-level self difference is not exactly zero")
    if any(abs(value) > 0.0 for value in averaged):
        problems.append("bootstrap self difference is not exactly zero")
    stats = describe_seed_deltas(point_deltas)
    bootstrap = describe_bootstrap(averaged)
    if problems:
        raise SystemExit("self-check failed: " + "; ".join(problems))
    print(f"self-check passed: {config} against itself, {len(seeds)} seeds, "
          f"{resamples} resamples -> every seed difference 0.0, every resample difference 0.0")
    print(f"  seed level: mean {stats['delta_mean']}, sd {stats['delta_sd']}, "
          f"CI [{_fmt(stats['ci95_low'], '+.2f')}, {_fmt(stats['ci95_high'], '+.2f')}]")
    print(f"  corpus level: mean {bootstrap['delta_mean']}, "
          f"CI [{_fmt(bootstrap['ci95_low'], '+.2f')}, {_fmt(bootstrap['ci95_high'], '+.2f')}]")
    return 0


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #

def write_rows(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        import csv
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run_family(batch_runs, contrasts, seeds, resamples, family, out_dir, metrics):
    records = [contrast(batch_runs, system, reference, seeds, resamples, label,
                        metrics=metrics)
               for system, reference, _batch, label in contrasts]
    # Holm within the family, per metric, on the corpus-level p (seeds cannot
    # reach 0.05, so the correction is applied where it can bind).
    for metric_name in metrics:
        pvalues = [record["metrics"][metric_name]["corpus_level"]["p_bootstrap"]
                   for record in records]
        adjusted = holm(pvalues)
        for record, value in zip(records, adjusted):
            record["metrics"][metric_name]["corpus_level"]["p_holm"] = round(value, 6)
    rows = []
    for record in records:
        for metric_name in metrics:
            entry = record["metrics"][metric_name]
            rows.append({
                "family": family, "label": record["label"],
                "system": record["system"], "reference": record["reference"],
                "metric": metric_name,
                "delta_mean": entry["seed_level"]["delta_mean"],
                "delta_sd": entry["seed_level"]["delta_sd"],
                "ci95_low": entry["seed_level"]["ci95_low"],
                "ci95_high": entry["seed_level"]["ci95_high"],
                "p_signflip_seed": entry["seed_level"]["p_signflip_seed"],
                "seed_deltas": " ".join(
                    f"s{seed} {delta:+.2f}"
                    for seed, delta in zip(entry["seed_level"]["seeds"],
                                           entry["seed_level"]["deltas"])),
                "corpus_delta_mean": entry["corpus_level"]["delta_mean"],
                "corpus_ci95_low": entry["corpus_level"]["ci95_low"],
                "corpus_ci95_high": entry["corpus_level"]["ci95_high"],
                "p_bootstrap": entry["corpus_level"]["p_bootstrap"],
                "p_holm": entry["corpus_level"]["p_holm"],
            })
    fields = ["family", "label", "system", "reference", "metric", "delta_mean",
              "delta_sd", "ci95_low", "ci95_high", "p_signflip_seed", "seed_deltas",
              "corpus_delta_mean", "corpus_ci95_low", "corpus_ci95_high",
              "p_bootstrap", "p_holm"]
    write_rows(Path(out_dir) / f"paired_{family}.csv", rows, fields)
    return records, rows


def _fmt(value, spec):
    if value in (None, ""):
        return "—"
    try:
        return format(float(value), spec)
    except (TypeError, ValueError):
        return "—"


def markdown(family_rows, skipped):
    lines = ["# Paired statistics", "",
             "Training level: n = 3 seeds, paired by seed, descriptive 95% interval "
             "with t(0.975, df=2) = 4.303. Corpus level: paired bootstrap on the same "
             "1,014 sentence ids, 1,000 resamples, averaged over the three seeds; "
             "p from the paired difference distribution, Holm-corrected inside each family.", ""]
    for family, rows in family_rows:
        lines.append(f"## {family} family")
        lines.append("")
        lines.append("| contrast | metric | seed Δ mean | SD | seed 95% CI | "
                     "corpus Δ | corpus 95% CI | p (bootstrap) | p (Holm) |")
        lines.append("|---|---|---:|---:|---|---:|---|---:|---:|")
        for row in rows:
            seed_ci = (f"[{_fmt(row['ci95_low'], '+.2f')}, {_fmt(row['ci95_high'], '+.2f')}]"
                       if row["ci95_low"] not in (None, "") else "— (n = 1 seed)")
            lines.append(
                f"| {row['label']} | {row['metric']} | {_fmt(row['delta_mean'], '+.2f')} | "
                f"{_fmt(row['delta_sd'], '.2f')} | {seed_ci} | "
                f"{_fmt(row['corpus_delta_mean'], '+.2f')} | "
                f"[{_fmt(row['corpus_ci95_low'], '+.2f')}, {_fmt(row['corpus_ci95_high'], '+.2f')}] | "
                f"{_fmt(row['p_bootstrap'], '.3f')} | {_fmt(row['p_holm'], '.3f')} |")
        lines.append("")
        for row in rows:
            if row["metric"] == "bleu":
                lines.append(f"- {row['label']}: per-seed ΔBLEU {row['seed_deltas']}")
        lines.append("")
    if skipped:
        lines.append("## Not computed")
        lines.append("")
        for note in skipped:
            lines.append(f"- {note}")
        lines.append("")
    lines.append("Reading rule (locked before launch): the equal-parameter contrasts are the "
                 "primary tests. A 4-head-vs-1-head effect is reported as a split effect only "
                 "if both widths point the same way, the corpus interval excludes zero and the "
                 "Holm-corrected p is below 0.05; if the two widths disagree the result is a "
                 "width effect; if an interval spans zero the design is underpowered.")
    lines.append("")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--innov", default="runs/innov",
                        help="innovation batch: runs/innov from innov_matrix.py")
    parser.add_argument("--abcde", default="",
                        help="archived Table 3 runs (needs per-sentence predictions); "
                             "omit to report only the innovation family")
    parser.add_argument("--out", default="results/innov/stats")
    parser.add_argument("--seeds", default="11,22,33")
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--config", default="F_h4_dk16")
    args = parser.parse_args(argv)

    seeds = [int(value) for value in args.seeds.split(",")]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.self_check:
        return self_check(args.innov, args.config, seeds, args.resamples)

    skipped = []
    family_rows = []
    everything = []

    innov_configs = sorted({name for system, reference, batch, _ in PRIMARY + SECONDARY
                            if batch == "innov" for name in (system, reference)})
    innov_runs = load_batch(args.innov, innov_configs, seeds)
    records, rows = run_family(innov_runs, [c for c in PRIMARY if c[2] == "innov"],
                               seeds, args.resamples, "primary", out_dir,
                               metrics=("bleu", "chrf"))
    everything.extend(records)
    family_rows.append(("innov / primary", rows))
    records, rows = run_family(innov_runs, [c for c in SECONDARY if c[2] == "innov"],
                               seeds, args.resamples, "secondary_innov", out_dir,
                               metrics=("bleu",))
    everything.extend(records)
    family_rows.append(("innov / secondary", rows))

    abcde_primary = [c for c in PRIMARY if c[2] == "abcde"]
    if args.abcde:
        abcde_configs = sorted({name for system, reference, batch, _ in PRIMARY + SECONDARY
                                if batch == "abcde" for name in (system, reference)})
        abcde_runs = load_batch(args.abcde, abcde_configs, seeds)
        records, rows = run_family(abcde_runs, abcde_primary, seeds, args.resamples,
                                   "primary_abcde", out_dir, metrics=("bleu", "chrf"))
        everything.extend(records)
        family_rows.append(("abcde / primary", rows))
        records, rows = run_family(abcde_runs, [c for c in SECONDARY if c[2] == "abcde"],
                                   seeds, args.resamples, "secondary_abcde", out_dir,
                                   metrics=("bleu",))
        everything.extend(records)
        family_rows.append(("abcde / secondary", rows))
    else:
        skipped.append("width 128 (A_h4 vs A_h1) and the three A-vs-base rows need the "
                       "archived Table 3 predictions: download the `abcde-*` artifacts and "
                       "pass `--abcde <dir>/runs/abcde` (the archived run directory keeps "
                       "eval/valid.pred.de).")
        print("note: --abcde not given, the width-128 family is skipped", flush=True)

    (out_dir / "paired_summary.md").write_text(
        markdown(family_rows, skipped), encoding="utf-8")
    (out_dir / "paired_summary.json").write_text(
        json.dumps(everything, indent=2), encoding="utf-8")
    for family, rows in family_rows:
        print(f"{family}: {len(rows)} rows")
    print(f"wrote {out_dir / 'paired_summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
