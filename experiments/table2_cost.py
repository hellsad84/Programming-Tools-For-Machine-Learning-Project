import csv
import time
import platform
from pathlib import Path

import torch
import torch.nn.functional as F

from starter_core import make_model, subsequent_mask
from experiments.table2_flops import analytical_forward_flops


OUTPUT_DIR = Path("results/table2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(2)
torch.manual_seed(11)

BATCH_SIZE = 16
SEQ_LEN = 32
WARMUP_STEPS = 5
BENCHMARK_STEPS = 20


def benchmark_cpu(tied):

    torch.manual_seed(11)

    model = make_model(
        4000, 4000,
        N=3,
        d_model=128,
        d_ff=512,
        h=8,
        dropout=0.1,
    )

    if tied:
        shared = model.src_embed[0].lut.weight
        model.tgt_embed[0].lut.weight = shared
        model.generator.proj.weight = shared

    model.train()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
        betas=(0.9, 0.98),
        eps=1e-9,
    )

    src = torch.randint(
        3, 4000, (BATCH_SIZE, SEQ_LEN)
    )
    tgt = torch.randint(
        3, 4000, (BATCH_SIZE, SEQ_LEN)
    )
    labels = torch.randint(
        3, 4000, (BATCH_SIZE, SEQ_LEN)
    )

    src_mask = (src != 0).unsqueeze(-2)
    tgt_mask = subsequent_mask(SEQ_LEN)

    def train_step():

        optimizer.zero_grad(set_to_none=True)

        hidden = model(src, tgt, src_mask, tgt_mask)
        logits = model.generator(hidden)

        loss = F.nll_loss(
            logits.reshape(-1, 4000),
            labels.reshape(-1),
        )

        loss.backward()
        optimizer.step()

        assert torch.isfinite(loss)

    # Warmup: excluded from timing
    for _ in range(WARMUP_STEPS):
        train_step()

    start = time.perf_counter()

    for _ in range(BENCHMARK_STEPS):
        train_step()

    elapsed = time.perf_counter() - start

    seconds_per_step = elapsed / BENCHMARK_STEPS

    tokens_per_step = 2 * BATCH_SIZE * SEQ_LEN

    tokens_per_second = (
        tokens_per_step / seconds_per_step
    )

    return seconds_per_step, tokens_per_second


def main():

    configs = [
        ("Base_Tied", 6, 512, 2048, 37000, True),
        ("Base_Untied", 6, 512, 2048, 37000, False),
        ("Big_Tied", 6, 1024, 4096, 37000, True),
        ("Big_Untied", 6, 1024, 4096, 37000, False),
        ("Reduced_Tied", 3, 128, 512, 4000, True),
        ("Reduced_Untied", 3, 128, 512, 4000, False),
    ]

    timings = {}

    for tied in [True, False]:

        seconds, throughput = benchmark_cpu(tied)

        timings[tied] = (seconds, throughput)

        print(f"\nWeight tying: {tied}")
        print(f"Seconds per step: {seconds:.6f}")
        print(f"Tokens per second: {throughput:.2f}")

    results = []

    for name, n, d, f, v, tied in configs:

        forward_flops = analytical_forward_flops(
            BATCH_SIZE,
            SEQ_LEN,
            n, d, f, v,
        )

        training_flops = 3 * forward_flops

        if name.startswith("Reduced"):
            seconds, throughput = timings[tied]
        else:
            seconds, throughput = None, None

        for steps in [2000, 3000, 100000, 300000]:

            total_flops = training_flops * steps

            estimated_hours = (
                seconds * steps / 3600
                if seconds is not None
                else None
            )

            results.append({
                "model": name,
                "weight_tying": tied,
                "batch_size": BATCH_SIZE,
                "source_length": SEQ_LEN,
                "target_length": SEQ_LEN,
                "steps": steps,
                "forward_flops_per_step": forward_flops,
                "training_matmul_flops_per_step": training_flops,
                "estimated_total_flops": total_flops,
                "cpu_seconds_per_step": seconds,
                "cpu_tokens_per_second": throughput,
                "estimated_cpu_hours": estimated_hours,
                "cpu_threads": 2,
                "benchmark_steps": BENCHMARK_STEPS,
                "device": "cpu",
                "platform": platform.platform(),
                "torch_version": str(torch.__version__),
                "workload": "synthetic_fixed_length",
            })

        print(f"\n{name}")
        print(f"Forward FLOPs: {forward_flops:,}")
        print(f"Training FLOPs: {training_flops:,}")

    output = OUTPUT_DIR / "cost.csv"

    with output.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to {output}")
    print("Training cost experiment completed.")


if __name__ == "__main__":
    main()
