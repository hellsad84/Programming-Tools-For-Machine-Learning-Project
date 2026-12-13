#!/usr/bin/env python3
"""Table 3(A–E) matrix runner.

One entry point, 14 configs x 3 seeds = 42 runs, one ledger, one CSV per group.

    python experiment_matrix.py restore            # copy the frozen package into data/week2
    python experiment_matrix.py run --exp A        # one group
    python experiment_matrix.py run --exp all      # all 42 runs
    python experiment_matrix.py merge              # results/abcde/*.csv + summary.md
    python experiment_matrix.py check              # cross-run consistency

Training and evaluation call the unchanged Week 2 modules; only the config file
and the seed change. Every run is validated before it reaches the ledger, so a
short run or a timing subset can never be reported as a Table 3 result.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
CONFIG_FILE = ROOT / "configs" / "abcde.json"
DATA_SOURCE = ROOT / "data"
DATA_DIR = DATA_SOURCE / "week2"
RUNS = ROOT / "runs" / "abcde"
RESULTS = ROOT / "results" / "abcde"
LEDGER = RUNS / "ledger.json"

FROZEN = ("manifest.json", "audit.json", "train.jsonl", "valid.jsonl",
          "test.jsonl", "tokenizer.model", "tokenizer.vocab", "tokenizer_input.txt")

EXPERIMENTS = {
    "base": ["base"],
    "A": ["A_h1", "A_h4", "A_h16"],
    "B": ["B_dk4", "B_dk8"],
    "C": ["C_N1", "C_N2", "C_N4", "C_w256"],
    "D": ["D_p0", "D_p02", "D_p03", "D_ls0", "D_ls02"],
    "E": ["E_learned"],
}
GROUP_OF = {name: group for group, names in EXPERIMENTS.items() for name in names}
SEEDS = (11, 22, 33)
VALIDATION_PAIRS = 1014

FIELDS = ["group", "config", "seed", "heads", "d_k", "d_v", "layers", "d_model",
          "d_ff", "dropout", "label_smoothing", "pe", "steps", "bleu", "nll", "ppl",
          "params", "train_s", "decode_s", "ids_sha256", "manifest_sha256",
          "metrics_path", "run_dir"]


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_configs():
    """All 14 configurations live in one file so the upload stays a single file."""
    if not CONFIG_FILE.is_file():
        raise SystemExit(f"missing {CONFIG_FILE}")
    return read_json(CONFIG_FILE)


def load_config(name):
    configs = load_configs()
    if name not in configs:
        raise SystemExit(f"unknown config {name!r}; have {sorted(configs)}")
    return configs[name]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_ledger():
    return read_json(LEDGER) if LEDGER.is_file() else []


def save_ledger(entries):
    write_json(LEDGER, entries)


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #

def restore():
    """Copy the frozen package tracked in data/ into data/week2/ and verify it."""
    if (DATA_DIR / "manifest.json").is_file():
        print(f"frozen package already present in {DATA_DIR}")
    else:
        missing = [name for name in FROZEN if not (DATA_SOURCE / name).is_file()]
        if missing:
            raise SystemExit(f"missing frozen files in {DATA_SOURCE}: {', '.join(missing)}")
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        for name in FROZEN:
            if name != "manifest.json":
                shutil.copy2(DATA_SOURCE / name, DATA_DIR / name)
        shutil.copy2(DATA_SOURCE / "manifest.json", DATA_DIR / "manifest.json")
        print(f"copied {len(FROZEN)} files into {DATA_DIR}")

    manifest = read_json(DATA_DIR / "manifest.json")
    problems = [name for name, expected in manifest["files"].items()
                if not (DATA_DIR / name).is_file()
                or sha256_file(DATA_DIR / name) != expected]
    if problems:
        raise SystemExit("frozen package does not match its manifest: " + ", ".join(problems))
    counts = manifest.get("counts", {})
    if (counts.get("train"), counts.get("valid")) != (5000, VALIDATION_PAIRS):
        raise SystemExit(f"unexpected split sizes: {counts}")
    print(f"manifest sha256: {sha256_file(DATA_DIR / 'manifest.json')}")
    print("rows: train={train} valid={valid} test={test}".format(**counts))
    return 0


# --------------------------------------------------------------------------- #
# one run
# --------------------------------------------------------------------------- #

def validate(config, metrics):
    problems = []
    if metrics["steps"] != int(config["steps"]):
        problems.append(f"steps {metrics['steps']} != {config['steps']}")
    if metrics["evaluated_pairs"] != VALIDATION_PAIRS:
        problems.append(f"evaluated {metrics['evaluated_pairs']} != {VALIDATION_PAIRS}")
    if metrics.get("timing_subset_only"):
        problems.append("evaluated a timing subset")
    if metrics.get("decode", "greedy") != config.get("decode", "greedy"):
        problems.append(f"decode {metrics.get('decode')} != {config.get('decode')}")
    if metrics["bleu"] != metrics["bleu"] or metrics["validation_nll"] != metrics["validation_nll"]:
        problems.append("non-finite metrics")
    return problems


def run_one(name, seed, force=False):
    config = load_config(name)
    tag = f"{name}_s{seed}"
    run_dir = RUNS / tag
    eval_dir = run_dir / "eval"

    if (eval_dir / "metrics.json").is_file() and not force:
        print(f"{tag}: already recorded, skipping")
        return read_json(eval_dir / "metrics.json")

    if run_dir.exists():
        shutil.rmtree(run_dir)          # a crashed run leaves a partial directory

    config_path = RUNS / "configs" / f"{tag}.json"
    write_json(config_path, config)

    from week2.train import run as train_run
    from week2.evaluate import run as evaluate_run

    print(f"{tag}: heads={config['heads']} seed={seed} steps={config['steps']} "
          f"d_k={config.get('d_k')} d_v={config.get('d_v')} pe={config.get('pe')} "
          f"dropout={config['dropout']} ls={config.get('label_smoothing')}", flush=True)
    train_run(SimpleNamespace(config=str(config_path), heads=int(config["heads"]),
                              seed=seed, steps=int(config["steps"]),
                              device="cpu", out=str(run_dir)))
    evaluate_run(SimpleNamespace(checkpoint=str(run_dir / "final.pt"), split="valid",
                                 limit=None, out=str(eval_dir)))

    metrics = read_json(eval_dir / "metrics.json")
    problems = validate(config, metrics)
    if problems:
        raise SystemExit(f"{tag}: " + "; ".join(problems))
    return metrics


def ledger_row(name, seed, metrics):
    config = load_config(name)
    return {
        "group": GROUP_OF[name], "config": name, "seed": seed,
        "heads": config["heads"], "d_k": config.get("d_k"), "d_v": config.get("d_v"),
        "layers": config["layers"], "d_model": config["d_model"], "d_ff": config["d_ff"],
        "dropout": config["dropout"], "label_smoothing": config.get("label_smoothing"),
        "pe": config.get("pe", "sinusoidal"), "steps": metrics["steps"],
        "bleu": metrics["bleu"], "nll": metrics["validation_nll"],
        "ppl": metrics["perplexity"], "params": metrics["parameter_count"],
        "train_s": metrics["train_seconds"], "decode_s": metrics["decode_seconds"],
        "ids_sha256": metrics["ids_sha256"],
        "manifest_sha256": metrics["manifest_sha256"],
        "metrics_path": f"runs/abcde/{name}_s{seed}/eval/metrics.json",
        "run_dir": f"runs/abcde/{name}_s{seed}",
    }


def cmd_run(args):
    if args.exp not in EXPERIMENTS and args.exp != "all":
        raise SystemExit(f"--exp must be one of {list(EXPERIMENTS)} or all")
    restore()
    names = [n for group in EXPERIMENTS.values() for n in group] \
        if args.exp == "all" else EXPERIMENTS[args.exp]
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
                  f"decode {row['decode_s']:.1f}s")
    return merge()


# --------------------------------------------------------------------------- #
# tables
# --------------------------------------------------------------------------- #

def mean_sd(values):
    if not values:
        return float("nan"), float("nan")
    if len(values) == 1:
        return values[0], 0.0
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return mean, variance ** 0.5


def merged_rows(ledger):
    by_key = {(row["config"], row["seed"]): row for row in ledger}
    base = {seed: by_key.get(("base", seed)) for seed in SEEDS}
    rows = []
    for name in [n for group in EXPERIMENTS.values() for n in group]:
        values = [by_key[(name, seed)] for seed in SEEDS if (name, seed) in by_key]
        if not values:
            continue
        deltas = []
        for row in values:
            reference = base.get(row["seed"])
            if reference is not None and name != "base":
                deltas.append(row["bleu"] - reference["bleu"])
        bleu_mean, bleu_sd = mean_sd([row["bleu"] for row in values])
        nll_mean, _ = mean_sd([row["nll"] for row in values])
        delta_mean, delta_sd = mean_sd(deltas)
        rows.append({
            "group": GROUP_OF[name], "config": name, "runs": len(values),
            "heads": values[0]["heads"], "d_k": values[0]["d_k"],
            "layers": values[0]["layers"], "d_model": values[0]["d_model"],
            "dropout": values[0]["dropout"], "pe": values[0]["pe"],
            "params": values[0]["params"],
            "bleu_mean": round(bleu_mean, 4), "bleu_sd": round(bleu_sd, 4),
            "nll_mean": round(nll_mean, 4),
            "delta_bleu": round(delta_mean, 4) if deltas else "",
            "delta_sd": round(delta_sd, 4) if deltas else "",
            "ids_sha256": values[0]["ids_sha256"],
        })
    return rows


def write_csv(path, fieldnames, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def merge():
    ledger = load_ledger()
    if not ledger:
        print("ledger is empty; run an experiment first")
        return 0
    results = merged_rows(ledger)
    RESULTS.mkdir(parents=True, exist_ok=True)
    write_csv(RESULTS / "runs.csv", FIELDS, ledger)
    for group, names in EXPERIMENTS.items():
        rows = [row for row in results if row["group"] == group]
        if rows:
            write_csv(RESULTS / f"t3{group.lower()}.csv" if group != "base"
                      else RESULTS / "t3base.csv", list(rows[0]), rows)

    lines = ["# Table 3 summary", "",
             f"runs recorded: {len(ledger)} (expected 42 for the full matrix)", ""]
    if len({row["ids_sha256"] for row in ledger}) == 1:
        lines.append(f"validation ids: identical across runs ({ledger[0]['ids_sha256'][:16]}...)")
    else:
        lines.append("validation ids: **DIFFERENT ACROSS RUNS — check before reporting**")
    lines.append("")
    for group in ("base", "A", "B", "C", "D", "E"):
        rows = [row for row in results if row["group"] == group]
        if not rows:
            continue
        lines.append(f"## {group}")
        lines.append("")
        lines.append("| config | runs | BLEU mean | SD | ΔBLEU vs base | Δ SD | NLL | params |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for row in rows:
            display = dict(row)
            display["delta_bleu"] = (f"{row['delta_bleu']:+.2f}"
                                     if row["delta_bleu"] != "" else "—")
            display["delta_sd"] = (f"{row['delta_sd']:.2f}"
                                   if row["delta_sd"] != "" else "—")
            lines.append(
                "| {config} | {runs} | {bleu_mean:.2f} | {bleu_sd:.2f} | "
                "{delta_bleu} | {delta_sd} | {nll_mean:.4f} | {params} |".format(**display))
        lines.append("")
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {RESULTS / 'runs.csv'}")
    print(f"wrote {RESULTS / 'summary.md'}")
    print(f"validated runs: {len(ledger)}")
    return 0


def _resolve_metrics(rel):
    """Resolve a ledger metrics path: repo layout first, artifact layout second."""
    direct = ROOT / rel
    if direct.is_file():
        return direct
    for candidate in ROOT.glob(f"downloaded/**/{rel}"):
        if candidate.is_file():
            return candidate
    return None


def cmd_check(args):
    ledger = load_ledger()
    if not ledger:
        print("ledger is empty; nothing to check")
        return 0
    problems = []
    ids = {}
    for row in ledger:
        ids.setdefault(row["ids_sha256"], []).append(row["config"])
        metrics_path = _resolve_metrics(row["metrics_path"])
        if metrics_path is None:
            problems.append(f"{row['config']}_s{row['seed']}: missing {metrics_path}")
            continue
        metrics = read_json(metrics_path)
        if metrics["manifest_sha256"] != row["manifest_sha256"]:
            problems.append(f"{row['config']}_s{row['seed']}: manifest changed")
        if metrics["steps"] != row["steps"]:
            problems.append(f"{row['config']}_s{row['seed']}: steps changed")
    if len(ids) != 1:
        problems.append(f"{len(ids)} distinct validation-id digests")
    print(f"runs checked: {len(ledger)}")
    if problems:
        print("inconsistent:")
        for problem in problems:
            print(" -", problem)
        return 1
    print("consistent: same ids, same manifest, same step count")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("restore", help="copy and verify the frozen package").set_defaults(
        func=lambda _args: restore())
    run_parser = sub.add_parser("run", help="train and evaluate one group")
    run_parser.add_argument("--exp", default="all")
    run_parser.add_argument("--seeds", default="11,22,33")
    run_parser.add_argument("--force", action="store_true")
    run_parser.set_defaults(func=cmd_run)
    sub.add_parser("merge", help="write CSV and summary").set_defaults(
        func=lambda _args: merge())
    sub.add_parser("check", help="cross-run consistency").set_defaults(func=cmd_check)
    args = parser.parse_args(argv)
    return args.func(args) or 0


if __name__ == "__main__":
    raise SystemExit(main())
