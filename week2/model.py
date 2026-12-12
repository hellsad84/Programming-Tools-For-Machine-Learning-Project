"""Owner: Teammate 2. Guide section 13. Reuse credited starter_core.py.

Two optional config keys were added for the Table 3(A–E) matrix:

* ``d_k`` / ``d_v`` — decoupled head widths (Table 3(B));
* ``pe``            — "sinusoidal" | "learned" | "none" (Table 3(E));
* ``tie_weights``   — share src/tgt embeddings with the output projection
                      (paper section 3.4), default false.

When none of them is set, the pilot path (``starter_core.make_model``) is used
and the old behaviour is preserved bit for bit.
"""
import argparse
import torch
from starter_core import Batch, make_model

FIXTURE_CONFIG = {"layers": 1, "d_model": 128, "d_ff": 256, "dropout": 0.1}

ALLOWED_PE = ("sinusoidal", "learned", "none")


def _tie_weights(model):
    """Share the source embedding with the target embedding and the output."""
    source = model.src_embed[0].lut
    target = model.tgt_embed[0].lut
    target.weight = source.weight
    model.generator.proj.weight = source.weight
    return model


def count_parameters(model):
    """Unique parameter count, so tied tensors are not counted twice."""
    seen, total = set(), 0
    for parameter in model.parameters():
        if id(parameter) in seen:
            continue
        seen.add(id(parameter))
        total += parameter.numel()
    return total


def build_model(vocab_size, heads, config):
    if not 1 <= int(heads) <= 16:
        raise ValueError("heads must be between 1 and 16")

    d_model = int(config["d_model"])
    if d_model < 1:
        raise ValueError("d_model must be positive")

    norm = config.get("norm", "pre")
    if norm != "pre":
        raise ValueError(
            "norm must be 'pre': only the pilot's pre-LN block is implemented, "
            "post-LN is a registered deviation")

    d_k = config.get("d_k") or None
    d_v = config.get("d_v") or d_k
    pe = config.get("pe", "sinusoidal")
    if pe not in ALLOWED_PE:
        raise ValueError(f"pe must be one of {ALLOWED_PE}")
    tie = bool(config.get("tie_weights", False))

    if d_k is None and d_model % int(heads) != 0:
        raise ValueError("d_model must be divisible by heads unless d_k is given")

    is_pilot = (int(d_k or d_model // int(heads)) == d_model // int(heads)
                and int(d_v or d_k or d_model // int(heads)) == d_model // int(heads)
                and pe == "sinusoidal")

    if is_pilot:
        model = make_model(
            vocab_size,
            vocab_size,
            N=config["layers"],
            d_model=d_model,
            d_ff=config["d_ff"],
            h=int(heads),
            dropout=config["dropout"],
        )
    else:
        from week2.model_variants import make_variant_model

        model = make_variant_model(
            vocab_size,
            vocab_size,
            N=config["layers"],
            d_model=d_model,
            d_ff=config["d_ff"],
            h=int(heads),
            dropout=config["dropout"],
            d_k=d_k,
            d_v=d_v,
            pe=pe,
        )

    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = config["dropout"]

    if tie:
        _tie_weights(model)

    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", required=True)
    parser.parse_args()
    torch.set_num_threads(2)
    src = torch.tensor([[1, 4, 5, 2], [1, 6, 2, 0]])
    tgt = torch.tensor([[1, 7, 8, 2], [1, 9, 2, 0]])
    batch = Batch(src, tgt, pad=0)
    counts = []
    for heads in (1, 8):
        torch.manual_seed(11)
        model = build_model(16, heads, FIXTURE_CONFIG)
        model.eval()
        with torch.no_grad():
            hidden = model(batch.src, batch.tgt, batch.src_mask, batch.tgt_mask)
            scores = model.generator(hidden)
        assert tuple(hidden.shape) == (2, 3, 128)
        assert tuple(scores.shape) == (2, 3, 16)
        assert torch.allclose(scores.exp().sum(-1), torch.ones(2, 3), atol=1e-5)
        counts.append(sum(p.numel() for p in model.parameters()))
        print("heads", heads, "hidden", tuple(hidden.shape), "parameters", counts[-1])
    assert counts[0] == counts[1]

    # variant path: decoupled d_k, learned PE, tied weights
    variant = {"layers": 1, "d_model": 128, "d_ff": 256, "dropout": 0.1,
               "d_k": 4, "d_v": 16, "pe": "learned", "tie_weights": True}
    model = build_model(16, 8, variant)
    with torch.no_grad():
        hidden = model(batch.src, batch.tgt, batch.src_mask, batch.tgt_mask)
        out = model.generator(hidden)
    assert tuple(hidden.shape) == (2, 3, 128), tuple(hidden.shape)
    assert tuple(out.shape) == (2, 3, 16), tuple(out.shape)
    tied = model.generator.proj.weight is model.src_embed[0].lut.weight
    assert tied, "weights were not tied"
    print("variant ok: d_k=4 d_v=16 pe=learned tied=%s params=%d"
          % (tied, count_parameters(model)))


if __name__ == "__main__":
    main()
