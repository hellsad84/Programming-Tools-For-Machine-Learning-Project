import csv
from pathlib import Path

import torch
from torch import nn

from starter_core import make_model


OUTPUT_DIR = Path("results/table2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def theoretical_params(n, d, f, v, tied):
    """Calculate theoretical parameter count."""

    attention = 4 * d**2 + 4 * d
    ffn = 2 * d * f + f + d

    encoder = attention + ffn + 4 * d
    decoder = 2 * attention + ffn + 6 * d

    blocks = n * (encoder + decoder)

    embedding = v * d if tied else 3 * v * d
    output_bias = v
    final_norm = 4 * d

    return blocks + embedding + output_bias + final_norm


def build_and_count(n, d, f, h, v, tied):
    """Build the model and count unique parameters."""

    with torch.device("meta"):
        model = make_model(
            v,
            v,
            N=n,
            d_model=d,
            d_ff=f,
            h=h,
            dropout=0.1,
        )

        if tied:
            shared_weight = model.src_embed[0].lut.weight

            model.tgt_embed[0].lut.weight = shared_weight
            model.generator.proj.weight = shared_weight

            assert (
                model.src_embed[0].lut.weight
                is model.tgt_embed[0].lut.weight
                is model.generator.proj.weight
            )

    return sum(p.numel() for p in model.parameters())


def main():

    configs = [
        ("Base_Tied", 6, 512, 2048, 8, 37000, True, 65000000),
        ("Base_Untied", 6, 512, 2048, 8, 37000, False, None),
        ("Big_Tied", 6, 1024, 4096, 16, 37000, True, 213000000),
        ("Big_Untied", 6, 1024, 4096, 16, 37000, False, None),
        ("Reduced_Tied", 3, 128, 512, 8, 4000, True, None),
        ("Reduced_Untied", 3, 128, 512, 8, 4000, False, None),
    ]

    results = []

    for name, n, d, f, h, v, tied, paper in configs:

        theoretical = theoretical_params(n, d, f, v, tied)
        actual = build_and_count(n, d, f, h, v, tied)

        difference = actual - theoretical

        assert difference == 0, (
            f"{name}: parameter count mismatch"
        )

        error = (
            round((actual - paper) / paper * 100, 4)
            if paper is not None
            else None
        )

        results.append({
            "model": name,
            "layers": n,
            "d_model": d,
            "d_ff": f,
            "heads": h,
            "vocab_size": v,
            "weight_tying": tied,
            "theoretical_params": theoretical,
            "actual_params": actual,
            "difference": difference,
            "paper_params": paper,
            "paper_error_percent": error,
            "fp32_weight_mb": round(actual * 4 / 1e6, 3),
        })

        print(f"\n{name}")
        print(f"  Theoretical: {theoretical:,}")
        print(f"  Actual:      {actual:,}")
        print(f"  Difference:  {difference:,}")

        if error is not None:
            print(f"  Paper error: {error:.2f}%")

    output = OUTPUT_DIR / "params.csv"

    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys()),
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to {output}")
    print("All parameter count checks passed.")


if __name__ == "__main__":
    main()
