import csv
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

from starter_core import make_model, subsequent_mask


OUTPUT_DIR = Path("results/table2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(2)
torch.manual_seed(11)

BATCH_SIZE = 1
SEQ_LEN = 32
VOCAB_SIZE = 4000
LAYERS = 3
D_MODEL = 128
D_FF = 512
HEADS = 8


def analytical_forward_flops(b, s, n, d, f, v):
    """Count dominant matrix multiplication FLOPs."""

    attention = n * (
        24 * b * s * d**2
        + 12 * b * s**2 * d
    )

    ffn = 8 * n * b * s * d * f

    output_projection = 2 * b * s * d * v

    return attention + ffn + output_projection


def run_experiment(tied):

    torch.manual_seed(11)

    model = make_model(
        VOCAB_SIZE,
        VOCAB_SIZE,
        N=LAYERS,
        d_model=D_MODEL,
        d_ff=D_FF,
        h=HEADS,
        dropout=0.1,
    )

    if tied:
        shared = model.src_embed[0].lut.weight
        model.tgt_embed[0].lut.weight = shared
        model.generator.proj.weight = shared

    model.train()

    params = sum(p.numel() for p in model.parameters())

    src = torch.randint(
        3, VOCAB_SIZE, (BATCH_SIZE, SEQ_LEN)
    )

    tgt = torch.randint(
        3, VOCAB_SIZE, (BATCH_SIZE, SEQ_LEN)
    )

    labels = torch.randint(
        3, VOCAB_SIZE, (BATCH_SIZE, SEQ_LEN)
    )

    src_mask = (src != 0).unsqueeze(-2)
    tgt_mask = subsequent_mask(SEQ_LEN)

    model.zero_grad(set_to_none=True)

    with FlopCounterMode(display=False) as counter:

        hidden = model(src, tgt, src_mask, tgt_mask)
        logits = model.generator(hidden)

        forward_flops = counter.get_total_flops()

        loss = F.nll_loss(
            logits.reshape(-1, VOCAB_SIZE),
            labels.reshape(-1)
        )

        loss.backward()

        total_flops = counter.get_total_flops()

    backward_flops = total_flops - forward_flops

    analytical_forward = analytical_forward_flops(
        BATCH_SIZE,
        SEQ_LEN,
        LAYERS,
        D_MODEL,
        D_FF,
        VOCAB_SIZE,
    )

    target_tokens = BATCH_SIZE * SEQ_LEN
    total_tokens = 2 * target_tokens

    approximate_6pt = 6 * params * total_tokens

    result = {
        "model": "Reduced_Tied" if tied else "Reduced_Untied",
        "parameters": params,
        "weight_tying": tied,
        "batch_size": BATCH_SIZE,
        "source_length": SEQ_LEN,
        "target_length": SEQ_LEN,
        "source_target_tokens": total_tokens,
        "analytical_forward_flops": analytical_forward,
        "counted_forward_flops": forward_flops,
        "counted_backward_flops": backward_flops,
        "counted_total_flops": total_flops,
        "approximate_6pt_flops": approximate_6pt,
        "flops_per_target_token": total_flops / target_tokens,
        "loss": float(loss.detach()),
        "device": "cpu",
        "torch_version": str(torch.__version__),
    }

    assert torch.isfinite(loss)
    assert total_flops > forward_flops > 0

    for key, value in result.items():
        print(f"{key}: {value}")

    return result


def main():

    results = []

    for tied in [True, False]:
        print("\n" + "=" * 50)
        results.append(run_experiment(tied))

    output = OUTPUT_DIR / "flops.csv"

    with output.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to {output}")
    print("FLOPs experiment completed.")


if __name__ == "__main__":
    main()
