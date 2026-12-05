#!/usr/bin/env python3
"""Rebuild the report table from Week 4 metrics and verify published CSVs."""
import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

SIZES, SEEDS, HEADS = (5000, 2500), (11, 22, 33), (1, 8)
SIGNATURE = "nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0"


def require(ok, context):
    if not ok:
        raise ValueError(context)


def check_csv(root, name, keys, expected):
    path = root / name
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        require(bool(reader.fieldnames) and len(reader.fieldnames) == len(set(reader.fieldnames)),
                f"{path}: missing or duplicate header")
        seen = set()
        for line, row in enumerate(reader, 2):
            where = f"{path}:{line}"
            require(None not in row, f"{where}: more fields than the header")
            key = tuple(int(row[k]) for k in keys)
            require(key in expected and key not in seen, f"{where}: unexpected or duplicate key {key}")
            seen.add(key)
            for field, target in expected[key].items():
                require(field in row and row[field] not in (None, ""), f"{where}, {key}: missing {field}")
                raw = row[field]
                if isinstance(target, float):
                    actual = float(raw)
                    same = math.isclose(actual, target, abs_tol=1e-9, rel_tol=0)
                elif isinstance(target, int):
                    same = int(raw) == target
                else:
                    same = raw == target
                require(same, f"{where}, {key}: {field} is {raw}; expected {target}")
        require(seen == set(expected), f"{path}: missing keys {sorted(set(expected) - seen)}")


def verify(root):
    paths = {f"evidence/{n}/h{h}_s{s}/metrics.json" for n in SIZES for s in SEEDS for h in HEADS}
    found = {p.relative_to(root).as_posix() for p in (root / "evidence").rglob("metrics.json")}
    require(found == paths, f"{root}: missing metrics {sorted(paths - found)}; extra metrics {sorted(found - paths)}")
    runs, pairs, gains, extension, summaries = {}, {}, {}, {}, {}
    manifests = {}
    for n in SIZES:
        for s in SEEDS:
            pair = []
            for h in HEADS:
                rel = f"evidence/{n}/h{h}_s{s}/metrics.json"
                path = root / rel
                m = json.loads(path.read_text(encoding="utf-8"))
                for field, expected in dict(heads=h, seed=s, steps=500, evaluated_pairs=1014, split="valid",
                                            timing_subset_only=False, signature=SIGNATURE,
                                            parameter_count=1871776, max_new_tokens=128).items():
                    require(type(m.get(field)) is type(expected) and m[field] == expected,
                            f"{path}: {field} is {m.get(field)!r}; expected {expected!r}")
                for field in ("batch_order_sha256", "manifest_sha256"):
                    value = m.get(field)
                    require(isinstance(value, str) and len(value) == 64 and
                            all(c in "0123456789abcdef" for c in value), f"{path}: invalid {field}")
                for field in ("bleu", "validation_nll"):
                    v = m.get(field)
                    require(type(v) in (int, float) and math.isfinite(v) and v >= 0,
                            f"{path}: invalid {field}")
                require(m["bleu"] <= 100, f"{path}: BLEU exceeds 100")
                expected_exposure = {5000: 7992, 2500: 7964}[n]
                require(m.get("examples_seen") == expected_exposure, f"{path}: unexpected examples_seen")
                require(type(m.get("tokens_seen")) is int and m["tokens_seen"] > 0, f"{path}: invalid tokens_seen")
                manifest = manifests.setdefault(n, m["manifest_sha256"])
                require(m["manifest_sha256"] == manifest, f"{path}: inconsistent data manifest")
                runs[n, s, h] = dict(bleu=float(m["bleu"]), nll=float(m["validation_nll"]),
                                      updates=500, evaluated=1014, examples_seen=m["examples_seen"],
                                      tokens_seen=m["tokens_seen"], metrics=rel)
                pair.append(m)
            for field in ("batch_order_sha256", "examples_seen", "tokens_seen"):
                require(pair[0][field] == pair[1][field], f"{n} pairs / seed {s}: mismatched {field}")
            a, b = runs[n, s, 1], runs[n, s, 8]
            pairs[n, s] = dict(bleu_gain=b["bleu"] - a["bleu"], nll_change=b["nll"] - a["nll"])
        per_seed = [pairs[n, s]["bleu_gain"] for s in SEEDS]
        gains[n,] = dict(mean_gain=statistics.mean(per_seed), sample_sd=statistics.stdev(per_seed),
                         eight_wins=sum(x > 0 for x in per_seed), ties=sum(x == 0 for x in per_seed),
                         seeds=len(per_seed))
        for h in HEADS:
            summaries[n, h] = dict(seeds=len(SEEDS))
            for k in ("bleu", "nll"):
                series = [runs[n, s, h][k] for s in SEEDS]
                summaries[n, h].update({f"{k}_mean": statistics.mean(series),
                                        f"{k}_sample_sd": statistics.stdev(series)})
    require(len(set(manifests.values())) == 2, "Expected distinct manifests for the two data sizes")
    for s in SEEDS:
        extension[s,] = dict(gain_change_small_minus_full=pairs[2500, s]["bleu_gain"] - pairs[5000, s]["bleu_gain"])
    for filename, keys, expected in (
        ("runs.csv", ("training_pairs", "seed", "heads"), runs),
        ("paired.csv", ("training_pairs", "seed"), pairs),
        ("gains.csv", ("training_pairs",), gains),
        ("extension.csv", ("seed",), extension),
        ("summary.csv", ("training_pairs", "heads"), summaries),
    ):
        check_csv(root, filename, keys, expected)
    return runs, pairs, gains, extension


def markdown(pairs, gains, extension):
    rows = ["| Seed | 5,000 pairs: ΔBLEU | 2,500 pairs: ΔBLEU | Change (2,500 − 5,000) |",
            "|---:|---:|---:|---:|"]
    for s in SEEDS:
        rows.append(f"| {s} | {pairs[5000, s]['bleu_gain']:+.2f} | {pairs[2500, s]['bleu_gain']:+.2f} | "
                    f"{extension[s,]['gain_change_small_minus_full']:+.2f} |")
    change = statistics.mean(e["gain_change_small_minus_full"] for e in extension.values())
    rows.append(f"| **Mean** | **{gains[5000,]['mean_gain']:+.2f}** | **{gains[2500,]['mean_gain']:+.2f}** | **{change:+.2f}** |")
    rows.append(f"| Sample SD | {gains[5000,]['sample_sd']:.2f} | {gains[2500,]['sample_sd']:.2f} | — |")
    rows.append(f"| 8-head wins | {gains[5000,]['eight_wins']}/3 | {gains[2500,]['eight_wins']}/3 | — |")
    return "\n".join(rows) + "\n"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path, help="folder containing the five CSVs and the evidence directory")
    cli.add_argument("--markdown", type=Path, help="optional new file for the report-ready Markdown table")
    args = cli.parse_args()
    try:
        runs, pairs, gains, extension = verify(args.results)
        table = markdown(pairs, gains, extension)
        if args.markdown:
            with args.markdown.open("x", encoding="utf-8") as out:
                out.write(table)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Verification failed: {exc}", file=sys.stderr)
        return 1
    print(f"Verified {len(runs)} metrics files, {len(pairs)} pairs, and all five published CSVs.\n")
    print(table, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
