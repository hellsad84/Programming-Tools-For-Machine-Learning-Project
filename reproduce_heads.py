"""Run from the team's repository root. Use --help for commands."""
import argparse
import csv
import hashlib
import json
import math
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

DATA = Path("data/week2")
SMALL = Path("data/presentation_2500")
CONFIG = Path("configs/week2_cpu.json")
SEEDS = (11, 22, 33)
HEADS = (1, 8)
BASE_HASH = "b2d8da359415e5c094fb2ea7a96e63ef572d3550fca133bbe601f5908074e270"
CODE = [Path("starter_core.py"), *sorted(Path("week2").glob("*.py")), CONFIG]
LEGACY = Path("runs/week2")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lines(path):
    return path.read_text(encoding="utf-8").splitlines()


def verified_data(root):
    m = read(root / "manifest.json")
    for name, recorded in m["files"].items():
        check(digest(root / name) == recorded, f"File hash mismatch: {root / name}")
    return m


def parent_data():
    check(digest(DATA / "manifest.json") == BASE_HASH,
          "Different baseline manifest. Restore the archived frozen Week 2 data before pooling seeds.")
    return verified_data(DATA)


def selected_rows():
    rows = [json.loads(s) for s in lines(DATA / "train.jsonl")]
    check(len({r["id"] for r in rows}) == len(rows) == 5000, "Expected 5,000 unique training IDs")
    chosen = set(random.Random(11).sample(sorted(r["id"] for r in rows), 2500))
    return [r for r in rows if r["id"] in chosen]


def verify_small():
    parent_data()
    m = verified_data(SMALL)
    expected = selected_rows()
    actual = [json.loads(s) for s in lines(SMALL / "train.jsonl")]
    check(actual == expected and m["counts"] == {"train":2500,"valid":1014,"test":1000},
          "Unexpected subset rows or counts")
    for name in ("valid.jsonl", "test.jsonl", "tokenizer.model", "tokenizer.vocab"):
        check(digest(SMALL / name) == digest(DATA / name), f"Changed {name}")
    check(read(SMALL / "cpu.json") == dict(read(CONFIG), data_dir=str(SMALL)), "Changed CPU config")
    return m


def prepare():
    parent = parent_data()
    if SMALL.exists():
        verify_small()
        print("Existing extension package verified:", SMALL)
        return
    rows = selected_rows()
    with tempfile.TemporaryDirectory(dir=SMALL.parent) as tmp:
        out = Path(tmp) / "package"
        out.mkdir()
        names = ["valid.jsonl", "test.jsonl", "tokenizer.model", "tokenizer.vocab"]
        for name in names:
            shutil.copyfile(DATA / name, out / name)
        records = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        (out / "train.jsonl").write_text(records, encoding="utf-8")
        audit = {"basis": "sample 2500 sorted Week 2 training IDs without replacement; retain parent order",
                 "subset_seed": 11, "parent_manifest_sha256": BASE_HASH,
                 "final_training_ids": [r["id"] for r in rows],
                 "tokenizer_training_pairs": 5000}
        write(out / "audit.json", audit)
        write(out / "manifest.json", {**parent,
              "config": {**parent["config"], "output_dir": str(SMALL), "subset_size": 2500,
                         "tokenizer_source": str(DATA / "tokenizer.model")},
              "parent_manifest_sha256": BASE_HASH, "counts": {**parent["counts"], "train": 2500},
              "files": {n: digest(out / n) for n in names + ["train.jsonl", "audit.json"]}})
        write(out / "cpu.json", dict(read(CONFIG), data_dir=str(SMALL)))
        out.rename(SMALL)
    verify_small()
    print("Verified extension package:", SMALL)


def run_path(size, seed, heads):
    if size == 5000 and seed == 11:
        archived = [LEGACY / f"h{h}_s11" for h in HEADS]
        if all((p / "eval/metrics.json").is_file() for p in archived):
            return LEGACY / f"h{heads}_s11"
    return Path("runs/presentation") / str(size) / f"h{heads}_s{seed}"


def provenance():
    return {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "files_sha256": {str(p): digest(p) for p in CODE},
            "helper_sha256": digest(Path(__file__))}


def train(size):
    parent_data() if size == 5000 else verify_small()
    config = CONFIG if size == 5000 else SMALL / "cpu.json"
    for seed in SEEDS:
        for heads in HEADS:
            run = run_path(size, seed, heads)
            if (run / "eval/metrics.json").exists():
                print("Using saved evaluation:", run, flush=True)
                continue
            source = provenance()
            if not (run / "final.pt").exists():
                subprocess.run([sys.executable, "-m", "week2.train", "--config", str(config),
                                "--heads", str(heads), "--seed", str(seed), "--out", str(run)], check=True)
                write(run / "source.json", source)
            check((run / "source.json").is_file() and read(run / "source.json") == source,
                  f"Inspect provenance before resuming {run}")
            subprocess.run([sys.executable, "-m", "week2.evaluate", "--checkpoint",
                            str(run / "final.pt"), "--out", str(run / "eval")], check=True)


def checked_run(size, seed, heads, valid, root):
    from sacrebleu.metrics import BLEU
    run = run_path(size, seed, heads)
    ev = run / "eval"
    metrics = read(ev / "metrics.json")
    cfg = read(run / "resolved_config.json")
    expected = dict(read(CONFIG), data_dir=str(root), seed=seed, heads=heads, device="cpu")
    check(cfg == expected, f"Resolved config mismatch: {run}")
    for name, value in dict(heads=heads, seed=seed, steps=500, evaluated_pairs=1014,
                            split="valid", parameter_count=1871776, max_new_tokens=128,
                            timing_subset_only=False, manifest_sha256=digest(root / "manifest.json")).items():
        check(metrics[name] == value, f"{run}: mismatch in {name}")
    for key, name in [("id","valid.ids.txt"),("src","valid.src.en"),("tgt","valid.ref.de")]:
        check(lines(ev / name) == [r[key] for r in valid], f"{run}: wrong or reordered {name}")
    pred = lines(ev / "valid.pred.de")
    check(len(pred) == 1014 and math.isfinite(metrics["validation_nll"]), f"Invalid scores: {run}")
    metric = BLEU(tokenize="13a", lowercase=False)
    score = metric.corpus_score(pred, [[r["tgt"] for r in valid]]).score
    check(abs(score - metrics["bleu"]) < 1e-8 and str(metric.get_signature()) == metrics["signature"],
          f"{run}: BLEU or scoring version differs")
    return run, metrics


def table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def report(stage, destination):
    parent_data()
    sizes = (5000,2500) if stage == "all" else (5000,)
    seeds = (11,) if stage == "pilot" else SEEDS
    if 2500 in sizes:
        verify_small()
    valid = [json.loads(s) for s in lines(DATA / "valid.jsonl")]
    check(len(valid) == len({r["id"] for r in valid}) == 1014, "Wrong validation IDs")
    rows, pairs, archives = [], [], []
    for size in sizes:
        for seed in seeds:
            pair = []
            for h in HEADS:
                run, m = checked_run(size, seed, h, valid, DATA if size == 5000 else SMALL)
                pair.append(m)
                short = Path("evidence") / str(size) / run.name
                archives.append((run, short))
                rows.append(dict(training_pairs=size, seed=seed, heads=h, bleu=m["bleu"],
                                 nll=m["validation_nll"], updates=m["steps"],
                                 evaluated=m["evaluated_pairs"], examples_seen=m["examples_seen"],
                                 tokens_seen=m["tokens_seen"], metrics=str(short / "metrics.json")))
            for k in ("batch_order_sha256","tokens_seen","examples_seen","signature","manifest_sha256"):
                check(pair[0][k] == pair[1][k], f"{size} seed {seed}: mismatch in {k}")
            pairs.append(dict(training_pairs=size, seed=seed, bleu_gain=pair[1]["bleu"]-pair[0]["bleu"],
                              nll_change=pair[1]["validation_nll"]-pair[0]["validation_nll"]))
    check(not destination.exists(), f"Use a new report destination: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        out = Path(tmp) / "report"
        out.mkdir()
        for run, short in archives:
            evidence = out / short
            evidence.mkdir(parents=True)
            for name in ("resolved_config.json","environment.json","train_log.csv","eval/metrics.json"):
                shutil.copy2(run / name, evidence / Path(name).name)
            if (run / "source.json").is_file():
                shutil.copy2(run / "source.json", evidence / "source.json")
            write(evidence / "output_hashes.json", {p.name: digest(p) for p in (run / "eval").glob("valid.*")})
        table(out / "runs.csv", rows)
        table(out / "paired.csv", pairs)
        if len(seeds) > 1:
            summary = []
            for size in sizes:
                for h in HEADS:
                    group = [r for r in rows if r["training_pairs"] == size and r["heads"] == h]
                    item = dict(training_pairs=size, heads=h, seeds=len(seeds))
                    for metric in ("bleu","nll"):
                        values = [r[metric] for r in group]
                        item[metric + "_mean"] = statistics.mean(values)
                        item[metric + "_sample_sd"] = statistics.stdev(values)
                    summary.append(item)
            table(out / "summary.csv", summary)
            gains = []
            for size in sizes:
                vals = [r["bleu_gain"] for r in pairs if r["training_pairs"] == size]
                gains.append(dict(training_pairs=size, mean_gain=statistics.mean(vals),
                                  sample_sd=statistics.stdev(vals), eight_wins=sum(x>0 for x in vals),
                                  ties=vals.count(0), seeds=len(vals)))
            table(out / "gains.csv", gains)
            if len(sizes) == 2:
                lookup = {(r["training_pairs"],r["seed"]):r["bleu_gain"] for r in pairs}
                table(out / "extension.csv", [dict(seed=s, gain_change_small_minus_full=
                      lookup[2500,s]-lookup[5000,s]) for s in seeds])
        out.rename(destination)
    print("Validated runs:", len(rows), " | Evidence and tables:", destination)


def plot(folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with (folder / "runs.csv").open() as f:
        rows = list(csv.DictReader(f))
    sizes = sorted({int(r["training_pairs"]) for r in rows}, reverse=True)
    fig, panels = plt.subplots(1,len(sizes),squeeze=False,sharey=True,figsize=(4.4*len(sizes),4))
    palette = {11:"#066b68",22:"#9b4a30",33:"#40569b"}
    for ax, size in zip(panels[0],sizes):
        for s in SEEDS:
            group = sorted((r for r in rows if int(r["training_pairs"])==size and int(r["seed"])==s),
                           key=lambda r:int(r["heads"]))
            if group:
                ax.plot([0,1],[float(r["bleu"]) for r in group],"o-",color=palette[s],label=f"Seed {s}")
        ax.set(xticks=[0,1],xticklabels=["1 head","8 heads"],xlim=(-0.2,1.2),title=f"{size:,} training pairs")
        ax.grid(axis="y", alpha=0.25)
    panels[0,0].set_ylabel("Validation BLEU (higher is better)")
    panels[0,-1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(folder / "validation_bleu.png",dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare", help="derive and verify the fixed 2,500-pair package")
    t = sub.add_parser("train", help="train missing runs and evaluate the full validation split")
    t.add_argument("size",choices=(5000,2500),type=int)
    r = sub.add_parser("report",help="verify outputs and export tables plus lightweight evidence")
    r.add_argument("stage",choices=("pilot","baseline","all"))
    r.add_argument("destination",type=Path)
    p = sub.add_parser("plot",help="plot verified runs.csv; requires matplotlib")
    p.add_argument("folder",type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "train":
        train(args.size)
    elif args.command == "report":
        report(args.stage,args.destination)
    else:
        plot(args.folder)


if __name__ == "__main__":
    main()
