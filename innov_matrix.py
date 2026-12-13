#!/usr/bin/env python3
"""Innovation batch: one wide head vs several narrow heads at the same width.

The question
------------
Table 3(A) changes the head count at a fixed d_model, so d_k = d_model / h moves
with it and "more heads" can never be separated from "narrower heads". This
batch moves the head count with the *total projection width* held fixed:

    F_h1_dk16  h=1  d_k=d_v=16  width 16
    F_h2_dk16  h=2  d_k=d_v=16  width 32
    F_h4_dk16  h=4  d_k=d_v=16  width 64
    F_h1_dk64  h=1  d_k=d_v=64  width 64   <- same width and parameter count as F_h4

The clean contrast is therefore ``F_h4_dk16`` vs ``F_h1_dk64``: identical total
width (64) and identical parameter count, only the partition in heads differs.
Everything else (d_model=128, 3 layers, d_ff=512, pre-LN, sinusoidal PE, Noam
warm-up 400, label smoothing 0.1, beam 4 / length penalty 0.6, 3,000 steps) is
copied from the Table 3 ``base`` config.

Why a separate entry point
--------------------------
The 14 configurations of Table 3(A-E) stay exactly where they are: this script
reads ``configs/innov.json`` and writes ``runs/innov`` / ``results/innov``, so
``python experiment_matrix.py run --exp all`` still means the same 14 configs.
``base`` is retrained here (seeds 11/22/33) so every contrast is same-batch; the
archived Table 3 base stays untouched as a second anchor.

Usage
-----
    python innov_matrix.py restore                  # frozen package into data/week2
    python innov_matrix.py audit                    # model instances vs the table below
    python innov_matrix.py run --seeds 11           # base + four F configs, one seed
    python innov_matrix.py merge                    # results/innov/*.csv + summary.md
    python innov_matrix.py check                    # cross-run consistency of the 15 runs
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import experiment_matrix as em

ROOT = Path(__file__).resolve().parent
CONFIG_FILE = ROOT / "configs" / "innov.json"
RUNS = ROOT / "runs" / "innov"
RESULTS = ROOT / "results" / "innov"
LEDGER = RUNS / "ledger.json"

ORDER = ("base", "F_h1_dk16", "F_h2_dk16", "F_h4_dk16", "F_h1_dk64")
SEEDS = (11, 22, 33)

# Verified with a model instance by `audit` before any training is launched.
# base is the Table 3 baseline that the archived 42-run matrix already reported
# as 2,929,056, so it doubles as the anchor for this table.
EXPECTED_PARAMS = {
    "base": 2929056,
    "F_h1_dk16": 2409936,
    "F_h2_dk16": 2484096,
    "F_h4_dk16": 2632416,
    "F_h1_dk64": 2632416,
}

FIELDS = ["config", "seed", "heads", "d_k", "d_v", "width", "layers", "d_model",
          "d_ff", "steps", "bleu", "nll", "ppl", "params", "train_s", "decode_s",
          "ids_sha256", "manifest_sha256", "metrics_path", "run_dir"]


def width_of(config):
    """Total projection width h * d_v, the quantity held fixed across the batch."""
    return int(config["heads"]) * int(config.get("d_v") or config["d_model"] // int(config["heads"]))


def load_configs():
    if not CONFIG_FILE.is_file():
        raise SystemExit(f"missing {CONFIG_FILE}")
    configs = em.read_json(CONFIG_FILE)
    unknown = [name for name in configs if name not in EXPECTED_PARAMS]
    if unknown:
        raise SystemExit(f"configs/innov.json has unknown entries: {unknown}")
    missing = [name for name in ORDER if name not in configs]
    if missing:
        raise SystemExit(f"configs/innov.json is missing: {missing}")
    return configs


def load_config(name):
    configs = load_configs()
    if name not in configs:
        raise SystemExit(f"unknown config {name!r}; have {sorted(configs)}")
    return configs[name]


def load_ledger():
    return em.read_json(LEDGER) if LEDGER.is_file() else []


def save_ledger(entries):
    em.write_json(LEDGER, entries)


# --------------------------------------------------------------------------- #
# parameter audit
# --------------------------------------------------------------------------- #

def audit(write=True):
    """Build every configuration once and match its parameter count."""
    from week2.data_pipeline import load_artifacts
    from week2.model import build_model, count_parameters

    configs = load_configs()
    tokenizer, manifest = load_artifacts(configs["base"]["data_dir"])
    vocab = tokenizer.get_piece_size()
    rows, problems = [], []
    for name in ORDER:
        config = configs[name]
        model = build_model(vocab, int(config["heads"]), config)
        measured = count_parameters(model)
        expected = EXPECTED_PARAMS[name]
        ok = measured == expected
        rows.append({"config": name, "vocab": vocab, "heads": config["heads"],
                     "d_k": config.get("d_k"), "d_v": config.get("d_v"),
                     "width": width_of(config), "layers": config["layers"],
                     "d_model": config["d_model"], "d_ff": config["d_ff"],
                     "params_expected": expected, "params_model": measured,
                     "match": "yes" if ok else "no"})
        print(f"{name:11s} h={config['heads']:>2} d_k={config.get('d_k')!s:>3} "
              f"d_v={config.get('d_v')!s:>3} width={width_of(config):>3} "
              f"params={measured:>9,} expected={expected:>9,} "
              f"{'ok' if ok else 'MISMATCH'}", flush=True)
        if not ok:
            problems.append(f"{name}: {measured} != {expected}")

    if write:
        RESULTS.mkdir(parents=True, exist_ok=True)
        em.write_csv(RESULTS / "param_audit.csv", list(rows[0]), rows)
        print(f"wrote {RESULTS / 'param_audit.csv'}")

    # The two width-64 configurations must also agree with each other: that is
    # the whole point of the equal-parameter contrast.
    if rows[2]["width"] == 64 and rows[4]["width"] == 64:
        if rows[2]["params_model"] != rows[4]["params_model"]:
            problems.append("F_h4_dk16 and F_h1_dk64 differ in parameter count")
        else:
            print("width-64 pair: same width and same parameter count, "
                  "only the head partition differs")

    if problems:
        raise SystemExit("parameter audit failed: " + "; ".join(problems))
    print("parameter audit passed for all 5 configurations")
    return 0


# --------------------------------------------------------------------------- #
# one run
# --------------------------------------------------------------------------- #

def validate(name, config, metrics):
    """A run only reaches the ledger if every Table 3 guarantee still holds."""
    problems = em.validate(config, metrics)
    if metrics.get("parameter_count") != EXPECTED_PARAMS[name]:
        problems.append(f"params {metrics.get('parameter_count')} != {EXPECTED_PARAMS[name]}")
    if metrics.get("evaluated_pairs") != em.VALIDATION_PAIRS:
        problems.append(f"evaluated {metrics.get('evaluated_pairs')} != {em.VALIDATION_PAIRS}")
    if metrics.get("timing_subset_only"):
        problems.append("evaluated a timing subset")
    if metrics.get("decode") != "beam" or metrics.get("beam") != 4:
        problems.append(f"decode {metrics.get('decode')}/{metrics.get('beam')} is not beam-4")
    return problems


def run_one(name, seed, force=False):
    config = load_config(name)
    tag = f"{name}_s{seed}"
    run_dir = RUNS / tag
    eval_dir = run_dir / "eval"

    if (eval_dir / "metrics.json").is_file() and not force:
        print(f"{tag}: already recorded, skipping")
        return em.read_json(eval_dir / "metrics.json")

    if run_dir.exists():
        shutil.rmtree(run_dir)          # a crashed run leaves a partial directory

    config_path = RUNS / "configs" / f"{tag}.json"
    em.write_json(config_path, config)

    from week2.train import run as train_run
    from week2.evaluate import run as evaluate_run

    print(f"{tag}: heads={config['heads']} d_k={config.get('d_k')} "
          f"d_v={config.get('d_v')} seed={seed} steps={config['steps']}", flush=True)
    train_run(SimpleNamespace(config=str(config_path), heads=int(config["heads"]),
                              seed=seed, steps=int(config["steps"]),
                              device="cpu", out=str(run_dir)))
    evaluate_run(SimpleNamespace(checkpoint=str(run_dir / "final.pt"), split="valid",
                                 limit=None, out=str(eval_dir)))

    metrics = em.read_json(eval_dir / "metrics.json")
    problems = validate(name, config, metrics)
    if problems:
        raise SystemExit(f"{tag}: " + "; ".join(problems))
    return metrics


def ledger_row(name, seed, metrics):
    config = load_config(name)
    return {
        "config": name, "seed": seed,
        "heads": config["heads"], "d_k": config.get("d_k"), "d_v": config.get("d_v"),
        "width": width_of(config), "layers": config["layers"],
        "d_model": config["d_model"], "d_ff": config["d_ff"],
        "steps": metrics["steps"],
        "bleu": metrics["bleu"], "nll": metrics["validation_nll"],
        "ppl": metrics["perplexity"], "params": metrics["parameter_count"],
        "train_s": metrics["train_seconds"], "decode_s": metrics["decode_seconds"],
        "ids_sha256": metrics["ids_sha256"],
        "manifest_sha256": metrics["manifest_sha256"],
        "metrics_path": f"runs/innov/{name}_s{seed}/eval/metrics.json",
        "run_dir": f"runs/innov/{name}_s{seed}",
    }


def cmd_run(args):
    em.restore()
    audit()
    names = [n for n in ORDER if n in args.configs.split(",")] if args.configs else list(ORDER)
    if not names:
        raise SystemExit(f"--configs must be a comma separated subset of {ORDER}")
    seeds = [int(s) for s in args.seeds.split(",")]
    ledger = load_ledger()
    done = {entry["config"] + "_s" + str(entry["seed"]) for entry in ledger}

    for name in names:
        for seed in seeds:
            tag = f"{name}_s{seed}"
            if tag in done and not args.force:
                print(f"{tag}: already in ledger, skipping")
                continue
            metrics = run_one(name, seed, force=args.force)
            row = ledger_row(name, seed, metrics)
            ledger = [entry for entry in ledger
                      if (entry["config"], entry["seed"]) != (name, seed)]
            ledger.append(row)
            save_ledger(ledger)
            print(f"  BLEU {row['bleu']:.2f}  NLL {row['nll']:.4f}  "
                  f"params {row['params']}  train {row['train_s']:.1f}s  "
                  f"decode {row['decode_s']:.1f}s", flush=True)
    return cmd_merge()


# --------------------------------------------------------------------------- #
# tables
# --------------------------------------------------------------------------- #

def cmd_merge(args=None):
    ledger = load_ledger()
    if not ledger:
        print("ledger is empty; run an experiment first")
        return 0
    RESULTS.mkdir(parents=True, exist_ok=True)
    em.write_csv(RESULTS / "runs.csv", FIELDS, ledger)
    f_rows = [row for row in ledger if row["config"] != "base"]
    base_rows = [row for row in ledger if row["config"] == "base"]
    if f_rows:
        em.write_csv(RESULTS / "t3f.csv", FIELDS, f_rows)      # 4 configs x 3 seeds
    if base_rows:
        em.write_csv(RESULTS / "t3base.csv", FIELDS, base_rows)  # same-batch control

    base_by_seed = {row["seed"]: row for row in base_rows}
    lines = ["# Innovation batch summary", "",
             f"runs recorded: {len(ledger)} (expected 15 = 5 configs x 3 seeds)", ""]
    digests = {row["ids_sha256"] for row in ledger}
    if len(digests) == len({row["seed"] for row in ledger}):
        lines.append("validation ids: one digest per seed, identical across configs")
    else:
        lines.append("validation ids: **more than one digest per seed -- check before reporting**")
    lines.append("")
    lines.append("| config | h | d_k=d_v | width | params | BLEU mean | SD | "
                 "Δ vs same-batch base | Δ SD | NLL |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name in ORDER:
        rows = [row for row in ledger if row["config"] == name]
        if not rows:
            continue
        bleu_mean, bleu_sd = em.mean_sd([row["bleu"] for row in rows])
        nll_mean, _ = em.mean_sd([row["nll"] for row in rows])
        deltas = [row["bleu"] - base_by_seed[row["seed"]]["bleu"]
                  for row in rows if name != "base" and row["seed"] in base_by_seed]
        delta_mean, delta_sd = em.mean_sd(deltas)
        reference = rows[0]
        delta_text = f"{delta_mean:+.2f}" if deltas else "—"
        sd_text = f"{delta_sd:.2f}" if deltas else "—"
        lines.append(f"| {name} | {reference['heads']} | {reference['d_k']} | "
                     f"{reference['width']} | {reference['params']} | {bleu_mean:.2f} | "
                     f"{bleu_sd:.2f} | {delta_text} | {sd_text} | {nll_mean:.4f} |")
    lines.append("")
    lines.append("Primary contrast: `F_h4_dk16` vs `F_h1_dk64` -- width 64 and parameter "
                 "count 2,632,416 for both, so only the head partition differs.")
    lines.append("")
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {RESULTS / 'runs.csv'}")
    print(f"wrote {RESULTS / 'summary.md'}")
    print(f"validated runs: {len(ledger)}")
    return 0


def cmd_check(args=None):
    ledger = load_ledger()
    if not ledger:
        print("ledger is empty; nothing to check")
        return 0
    problems = []
    per_seed = {}
    for row in ledger:
        per_seed.setdefault(row["seed"], set()).add(row["ids_sha256"])
        if row["params"] != EXPECTED_PARAMS[row["config"]]:
            problems.append(f"{row['config']}_s{row['seed']}: params {row['params']}")
        metrics_path = ROOT / row["metrics_path"]
        if not metrics_path.is_file():
            for candidate in ROOT.glob(f"downloaded/**/{row['metrics_path']}"):
                metrics_path = candidate
                break
        if not metrics_path.is_file():
            problems.append(f"{row['config']}_s{row['seed']}: missing {row['metrics_path']}")
            continue
        metrics = em.read_json(metrics_path)
        if metrics["manifest_sha256"] != row["manifest_sha256"]:
            problems.append(f"{row['config']}_s{row['seed']}: manifest changed")
        if metrics["steps"] != row["steps"]:
            problems.append(f"{row['config']}_s{row['seed']}: steps changed")
        if metrics.get("evaluated_pairs") != em.VALIDATION_PAIRS:
            problems.append(f"{row['config']}_s{row['seed']}: evaluated pairs")
    for seed, digests in per_seed.items():
        if len(digests) != 1:
            problems.append(f"seed {seed}: {len(digests)} distinct validation-id digests")
    configs_seen = {row["config"] for row in ledger}
    if configs_seen != set(ORDER):
        problems.append(f"configs missing from the ledger: {sorted(set(ORDER) - configs_seen)}")
    print(f"runs checked: {len(ledger)}")
    if problems:
        print("inconsistent:")
        for problem in problems:
            print(" -", problem)
        return 1
    print("consistent: 15 runs, one id digest per seed, identical manifest and step count, "
          "parameter counts match the audit")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("audit", help="model instances vs the expected parameter table").set_defaults(
        func=lambda _args: audit())
    sub.add_parser("restore", help="copy and verify the frozen package").set_defaults(
        func=lambda _args: em.restore())
    run_parser = sub.add_parser("run", help="train and evaluate the F batch")
    run_parser.add_argument("--seeds", default="11,22,33")
    run_parser.add_argument("--configs", default="",
                            help=f"comma separated subset of {ORDER}")
    run_parser.add_argument("--force", action="store_true")
    run_parser.set_defaults(func=cmd_run)
    sub.add_parser("merge", help="write CSV and summary").set_defaults(
        func=lambda _args: cmd_merge())
    sub.add_parser("check", help="cross-run consistency").set_defaults(func=cmd_check)
    args = parser.parse_args(argv)
    return args.func(args) or 0


if __name__ == "__main__":
    raise SystemExit(main())
