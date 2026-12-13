#!/usr/bin/env python3
"""Table 3(A–E) matrix runner.

One entry point, 14 configs x 3 seeds = 42 runs, one ledger, one CSV per group.

    python experiment_matrix.py restore            # copy the frozen package into data/week2
    python experiment_matrix.py run --exp A        # one group
    python experiment_matrix.py run --exp all      # all 42 runs
    python experiment_matrix.py merge --scope all # validate, then write tables
    python experiment_matrix.py check              # cross-run consistency

Outputs live under ABCDE_WORK_DIR (default abcde-work) to isolate archived results.
Training and evaluation call the unchanged Week 2 modules; only the config file
and the seed change. Every run is validated before it reaches the ledger, so a
short run or a timing subset can never be reported as a Table 3 result.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
CONFIG_FILE = ROOT / "configs" / "abcde.json"
DATA_SOURCE = ROOT / "data"
DATA_DIR = DATA_SOURCE / "week2"
WORK = Path(os.environ.get("ABCDE_WORK_DIR", ROOT / "abcde-work")).resolve()
RUNS = WORK / "runs" / "abcde"
RESULTS = WORK / "results" / "abcde"
LEDGER = RUNS / "ledger.json"

FROZEN = ("manifest.json", "audit.json", "train.jsonl", "valid.jsonl",
          "test.jsonl", "tokenizer.model", "tokenizer.vocab", "tokenizer_input.txt")

EXPERIMENTS = {
    "base": ["base"],
    "A": ["A_h1", "A_h4", "A_h16"],
    "B": ["B_dk4", "B_dk8"],
    "C": ["C_N1", "C_N2", "C_N4", "C_w256"],
    "D": ["D_p0", "D_p02", "D_ls0"],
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
    # Stamp only freshly evaluated runs. Never relabel a cached evaluation.
    if os.environ.get("GITHUB_RUN_ID"):
        (eval_dir / "source-run.txt").write_text(os.environ["GITHUB_RUN_ID"] + "\n")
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
    seeds = [int(s) for s in args.seeds.split(",")]
    if len(set(seeds)) != len(seeds) or not set(seeds).issubset(SEEDS):
        raise SystemExit(f"expected unique seeds from {SEEDS}")
    if (WORK / "results" / "source.json").exists():
        raise SystemExit("cannot train in a summary directory")
    restore()
    names = [n for group in EXPERIMENTS.values() for n in group] \
        if args.exp == "all" else EXPERIMENTS[args.exp]
    ledger = load_ledger()
    if LEDGER.exists():
        validate_local(ledger)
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


def merge(scope=None):
    ledger = load_ledger()
    validate_local(ledger, scope)
    return write_tables(ledger)


def write_tables(ledger):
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


SCOPES = ("all", "table1", "A", "B", "C", "D", "E")


def expected_keys(scope):
    # A is the one measurement job that also produces the shared baseline.
    groups = ("base", "A") if scope == "A" else (scope,)
    if scope == "all":
        groups = EXPERIMENTS
    return {(name, seed) for group in groups for name in EXPERIMENTS[group] for seed in SEEDS}


def check_keys(rows, scope=None):
    if not isinstance(rows, list) or not rows:
        raise ValueError("empty or invalid ledger")
    keys = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("invalid ledger record")
        name, seed = row.get("config"), row.get("seed")
        if not isinstance(name, str) or name not in GROUP_OF or type(seed) is not int or seed not in SEEDS:
            raise ValueError(f"invalid configuration or seed: {name!r}, {seed!r}")
        if (name, seed) in keys:
            raise ValueError(f"duplicate record: {name}_s{seed}")
        keys.add((name, seed))
    if scope:
        expected = expected_keys(scope)
        if keys != expected:
            raise ValueError(f"scope {scope} requires {len(expected)} runs; "
                             f"missing {sorted(expected - keys)}, unexpected {sorted(keys - expected)}")


def frozen_ids_hash():
    # Compare to the frozen split even if every run agrees on the same wrong IDs.
    split = (DATA_SOURCE / "valid.jsonl").read_bytes()
    expected = read_json(DATA_SOURCE / "manifest.json")["files"]["valid.jsonl"]
    if hashlib.sha256(split).hexdigest() != expected:
        raise ValueError("valid.jsonl does not match the frozen manifest")
    ids = [json.loads(line)["id"] for line in split.splitlines()]
    if len(ids) != VALIDATION_PAIRS or len(set(ids)) != len(ids):
        raise ValueError("invalid frozen validation IDs")
    return hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()


def validate_ledger(rows, scope=None):
    """Validate the actual files and all report fields before writing any tables."""
    check_keys(rows, scope)
    manifest_hash = sha256_file(DATA_SOURCE / "manifest.json")
    ids_hash = frozen_ids_hash()
    for row in rows:
        name, seed = row["config"], row["seed"]
        tag = f"{name}_s{seed}"
        folder = RUNS / tag
        config = dict(load_config(name), seed=seed, device="cpu")
        if read_json(folder / "resolved_config.json") != config:
            raise ValueError(f"{tag}: resolved configuration mismatch")
        metrics = read_json(folder / "eval" / "metrics.json")
        expected = dict(steps=3000, decode="beam", beam=4, evaluated_pairs=VALIDATION_PAIRS,
                        split="valid", timing_subset_only=False, manifest_sha256=manifest_hash)
        for field in ("seed", "heads", "d_k", "d_v", "pe", "norm", "tie_weights",
                      "label_smoothing", "length_penalty", "max_new_tokens"):
            expected[field] = config[field]
        for field, value in expected.items():
            if metrics.get(field) != value:
                raise ValueError(f"{tag}: expected {field}={value!r}, got {metrics.get(field)!r}")
        digest = sha256_file(folder / "eval" / "valid.ids.txt")
        if digest != ids_hash or metrics.get("ids_sha256") != digest:
            raise ValueError(f"{tag}: invalid or inconsistent validation IDs")
        for field in ("bleu", "validation_nll", "perplexity", "train_seconds", "decode_seconds"):
            if not math.isfinite(metrics[field]):
                raise ValueError(f"{tag}: non-finite {field}")
        # Reconstruct paths and scores from trusted configuration and staged metrics.
        canonical = ledger_row(name, seed, metrics)
        if row != canonical:
            fields = sorted(k for k in set(row) | set(canonical)
                            if k not in row or k not in canonical or row[k] != canonical[k])
            raise ValueError(f"{tag}: ledger mismatch: {fields}")


def check_table1(table):
    # Check completeness, never require agreement with theoretical slopes.
    lengths = [16, 32, 64, 128, 256, 512, 1024]
    layers = {"attention", "recurrent", "conv", "restricted"}
    expected = {(layer, n) for layer in layers for n in lengths}
    with (table / "measurements.csv").open(newline="") as handle:
        pairs = [(row["layer"], int(row["n"])) for row in csv.DictReader(handle)]
    if len(pairs) != len(expected) or set(pairs) != expected:
        raise ValueError("incomplete Table 1 measurements")
    slopes = read_json(table / "slopes.json")["measured_slope"]
    if set(slopes) != layers or not all(math.isfinite(v) for v in slopes.values()):
        raise ValueError("invalid Table 1 slopes")


def check_sources(folders, run_id, allow_legacy):
    markers = [folder / "source-run.txt" for folder in folders]
    if allow_legacy and not any(p.exists() for p in markers):
        print("Legacy artifacts without run IDs. Relying on the selected download.")
        return
    for path in markers:
        if not path.is_file() or path.read_text().strip() != str(run_id):
            raise ValueError(f"missing or mismatched source run {run_id} at {path}")


def validate_local(rows, scope=None):
    source = WORK / "results" / "source.json"
    info = read_json(source) if source.is_file() else {}
    validate_ledger(rows, scope or info.get("scope"))
    folders = [WORK / row["run_dir"] / "eval" for row in rows]
    run_id = info.get("run_id") or os.environ.get("GITHUB_RUN_ID")
    if not run_id:
        marker = folders[0] / "source-run.txt"
        run_id = marker.read_text().strip() if marker.exists() else None
    check_sources(folders, run_id, allow_legacy=not run_id or info.get("legacy", False))


def summarize(args):
    """Consume only measurement artifacts downloaded from one selected Actions run."""
    source, scope = args.artifacts, args.scope
    if WORK.exists():
        raise ValueError(f"summary requires a fresh ABCDE_WORK_DIR: {WORK}")
    if args.source_run <= 0:
        raise ValueError("expected a positive source run ID")
    groups = set(SCOPES[1:]) if scope == "all" else {scope}
    found = {g for g in SCOPES[1:] if (source / f"abcde-{g}").is_dir()}
    if found != groups:
        raise ValueError(f"scope {scope}: missing artifacts {sorted(groups - found)}, "
                         f"unexpected artifacts {sorted(found - groups)}")

    rows = []
    batches = {}
    folders = []
    if "table1" in groups:
        check_table1(source / "abcde-table1")
        folders.append(source / "abcde-table1")
    for group in sorted(groups - {"table1"}):
        root = source / f"abcde-{group}" / "runs" / "abcde"
        batch = read_json(root / "ledger.json")
        check_keys(batch)
        rows.extend(batch)
        batches[group] = (root, batch)
    if batches:
        check_keys(rows, scope)
        for group, (root, batch) in batches.items():
            check_keys(batch, group)
            for row in batch:
                tag = f"{row['config']}_s{row['seed']}"
                # Never search the checkout or another artifact for missing files.
                shutil.copytree(root / tag, RUNS / tag)
                folders.append(RUNS / tag / "eval")
        validate_ledger(rows, scope)
    check_sources(folders, args.source_run, args.allow_legacy)
    if batches:
        save_ledger(rows)
        write_tables(rows)
    if "table1" in groups:
        # The single-directory Table 1 upload is unpacked directly at its root.
        table = WORK / "results" / "table1"
        table.mkdir(parents=True)
        for filename in ("measurements.csv", "slopes.json"):
            shutil.copyfile(source / "abcde-table1" / filename, table / filename)
    write_json(WORK / "results" / "source.json",
               {"run_id": args.source_run, "scope": scope, "validated_runs": len(rows),
                "legacy": not (folders[0] / "source-run.txt").exists()})
    return 0


def cmd_check(args):
    rows = load_ledger()
    validate_local(rows, args.scope)
    print(f"runs checked: {len(rows)}")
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
    for command, handler in (("merge", lambda args: merge(args.scope)), ("check", cmd_check)):
        command_parser = sub.add_parser(command)
        command_parser.add_argument("--scope", choices=("all", *EXPERIMENTS))
        command_parser.set_defaults(func=handler)
    summary = sub.add_parser("summarize", help="stage and verify a single Actions run")
    summary.add_argument("--artifacts", type=Path, required=True)
    summary.add_argument("--scope", choices=SCOPES, required=True)
    summary.add_argument("--source-run", type=int, required=True)
    summary.add_argument("--allow-legacy", action="store_true",
                         help="recover an older run only if all source markers are absent")
    summary.set_defaults(func=summarize)
    args = parser.parse_args(argv)
    try:
        return args.func(args) or 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        if args.command in ("run", "restore"):
            raise
        parser.exit(1, f"{args.command}: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
