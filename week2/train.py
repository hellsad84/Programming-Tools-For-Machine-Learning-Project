"""Owner: Teammate 3. Guide sections 17-19.

Additions for the Table 3(A–E) matrix, all off by default so the Week 2
behaviour is unchanged:

* ``lr``              — "fixed" (pilot) or "noam" (paper schedule);
* ``warmup``          — Noam warm-up steps;
* ``label_smoothing`` — epsilon for the smoothed objective (logging stays NLL).

Imports of the data/model components belong inside run(), allowing --help and
train_step fixture tests before the other owners deliver their components.
"""
import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def noam_scale(d_model, warmup, step):
    """lr = d_model^-0.5 * min(step^-0.5, step * warmup^-1.5), step >= 1."""
    step = max(1, int(step))
    warmup = max(1, int(warmup))
    return (d_model ** -0.5) * min(step ** -0.5, step * (warmup ** -1.5))


def smoothed_loss(log_probs, target, epsilon, ignore_index=0):
    """Label-smoothed objective over non-padding target tokens."""
    valid = target != ignore_index
    safe = target.masked_fill(~valid, 0)
    picked = log_probs.gather(1, safe[:, None]).squeeze(1)
    uniform = log_probs.mean(dim=-1)
    per_token = (1.0 - epsilon) * (-picked) + epsilon * (-uniform)
    return per_token[valid].mean()


def train_step(model, batch, optimizer, clip_norm, label_smoothing=0.0):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    hidden = model(batch.src, batch.tgt, batch.src_mask, batch.tgt_mask)
    log_probs = model.generator(hidden)
    flat = log_probs.reshape(-1, log_probs.size(-1))
    target = batch.tgt_y.reshape(-1)
    summed = F.nll_loss(flat, target, ignore_index=0, reduction="sum")
    count = int((target != 0).sum())
    if count == 0 or not bool(torch.isfinite(summed)):
        raise ValueError("Invalid loss or no non-PAD target tokens")
    if label_smoothing > 0:
        loss = smoothed_loss(flat, target, label_smoothing)
    else:
        loss = summed / count
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        model.parameters(), clip_norm, error_if_nonfinite=True)
    optimizer.step()
    return float(summed.detach()), count


def save_checkpoint(path, model, optimizer, metadata):
    """Save trusted local state for evaluation; no resume feature is promised."""
    torch.save({"model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                **metadata}, path)


def run(args):
    import platform
    from week2.data_pipeline import load_artifacts, make_loader
    from week2.model import build_model
    try:
        from week2.model import count_parameters
    except ImportError:  # fixture tests patch week2.model with a stub
        count_parameters = None
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.steps is not None:
        cfg["steps"] = args.steps
    positive = ("steps", "batch_size", "cpu_threads", "log_every", "save_every")
    if any(cfg[name] < 1 for name in positive):
        raise ValueError("Steps, batch size, threads and logging intervals must be positive")
    lr_mode = cfg.get("lr", "fixed")
    if lr_mode not in ("fixed", "noam"):
        raise ValueError("lr must be 'fixed' or 'noam'")
    smoothing = float(cfg.get("label_smoothing", 0.0))
    if not 0.0 <= smoothing < 1.0:
        raise ValueError("label_smoothing must be in [0, 1)")
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use a new, empty run output directory")
    tokenizer, manifest = load_artifacts(cfg["data_dir"])
    torch.set_num_threads(cfg["cpu_threads"])
    seed_everything(cfg["seed"])
    model = build_model(tokenizer.get_piece_size(), args.heads, cfg).cpu()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=(1.0 if lr_mode == "noam" else cfg["learning_rate"]),
        betas=tuple(cfg["betas"]), eps=cfg["eps"],
        weight_decay=cfg["weight_decay"])
    scheduler = None
    if lr_mode == "noam":
        warmup = int(cfg.get("warmup", 400))
        d_model = int(cfg["d_model"])
        scale = float(cfg.get("lr_scale", 1.0))
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: scale * noam_scale(d_model, warmup, step))
    loader = make_loader(cfg["data_dir"], "train", cfg["batch_size"],
                         cfg["seed"], True)
    iterator = iter(loader)
    out.mkdir(parents=True, exist_ok=True)
    (out / "resolved_config.json").write_text(
        json.dumps({**cfg, "heads": args.heads, "device": "cpu"}, indent=2),
        encoding="utf-8")
    environment = {"python": platform.python_version(),
                   "platform": platform.platform(), "torch": str(torch.__version__)}
    (out / "environment.json").write_text(
        json.dumps(environment, indent=2), encoding="utf-8")
    fingerprint = hashlib.sha256(
        (Path(cfg["data_dir"]) / "manifest.json").read_bytes()).hexdigest()
    metadata = {"config": cfg, "heads": args.heads,
                "vocab_size": tokenizer.get_piece_size(),
                "manifest_sha256": fingerprint,
                "tokenizer_sha256": manifest["files"]["tokenizer.model"],
                "parameter_count": (count_parameters(model) if count_parameters
                                    else sum(p.numel() for p in model.parameters())),
                "lr": lr_mode, "label_smoothing": smoothing}
    total_tokens = total_examples = interval_tokens = 0
    interval_nll = training_seconds = 0.0
    order = hashlib.sha256()
    fields = ["step", "train_nll", "tokens_seen", "examples_seen", "train_seconds"]
    with (out / "train_log.csv").open("w", newline="", encoding="utf-8") as f, \
            (out / "lr_log.csv").open("w", newline="", encoding="utf-8") as lr_file:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        lr_writer = csv.writer(lr_file)
        lr_writer.writerow(["step", "lr"])
        for step in range(1, cfg["steps"] + 1):
            start = time.perf_counter()
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)
            summed, count = train_step(model, batch, optimizer, cfg["clip_norm"],
                                       label_smoothing=smoothing)
            if scheduler is not None:
                scheduler.step()
                lr_writer.writerow([step, optimizer.param_groups[0]["lr"]])
            training_seconds += time.perf_counter() - start
            order.update(("\n".join(batch.ids) + "\n--batch--\n").encode())
            total_tokens += count
            total_examples += len(batch.ids)
            interval_tokens += count
            interval_nll += summed
            if step % cfg["log_every"] == 0 or step == cfg["steps"]:
                record = {"step": step, "train_nll": interval_nll / interval_tokens,
                          "tokens_seen": total_tokens, "examples_seen": total_examples,
                          "train_seconds": training_seconds}
                writer.writerow(record)
                f.flush()
                print(record)
                interval_nll = 0.0
                interval_tokens = 0
            metadata.update(step=step, tokens_seen=total_tokens,
                            examples_seen=total_examples, batch_order_sha256=order.hexdigest(),
                            train_seconds=training_seconds)
            if step % cfg["save_every"] == 0:
                save_checkpoint(out / f"step_{step}.pt", model, optimizer, metadata)
    save_checkpoint(out / "final.pt", model, optimizer, metadata)
    print("Saved", out / "final.pt")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/week2_cpu.json")
    parser.add_argument("--heads", type=int, required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--device", choices=["cpu"], default="cpu")
    parser.add_argument("--out", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
