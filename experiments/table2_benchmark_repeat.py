import csv
import statistics
from pathlib import Path

from experiments.table2_cost import benchmark_cpu


OUTPUT_DIR = Path("results/table2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REPEATS = 5


def main():

    results = []

    for repeat in range(1, REPEATS + 1):

        # Alternate execution order to reduce order bias.
        order = [True, False] if repeat % 2 else [False, True]

        for tied in order:

            seconds, throughput = benchmark_cpu(tied)

            row = {
                "repeat": repeat,
                "model": (
                    "Reduced_Tied"
                    if tied
                    else "Reduced_Untied"
                ),
                "weight_tying": tied,
                "seconds_per_step": seconds,
                "tokens_per_second": throughput,
            }

            results.append(row)

            print(
                f"Repeat {repeat} | "
                f"Tied={tied} | "
                f"{seconds * 1000:.2f} ms/step | "
                f"{throughput:.2f} tokens/s"
            )

    output = OUTPUT_DIR / "benchmark_repeats.csv"

    with output.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n===== Benchmark Summary =====")

    summary = []

    for tied in [True, False]:

        rows = [
            r for r in results
            if r["weight_tying"] == tied
        ]

        times = [
            r["seconds_per_step"] for r in rows
        ]

        speeds = [
            r["tokens_per_second"] for r in rows
        ]

        record = {
            "model": (
                "Reduced_Tied"
                if tied
                else "Reduced_Untied"
            ),
            "repeats": REPEATS,
            "mean_seconds_per_step": statistics.mean(times),
            "median_seconds_per_step": statistics.median(times),
            "sd_seconds_per_step": statistics.stdev(times),
            "mean_tokens_per_second": statistics.mean(speeds),
            "sd_tokens_per_second": statistics.stdev(speeds),
        }

        summary.append(record)

        print(f"\n{record['model']}")
        print(
            f"Mean throughput: "
            f"{statistics.mean(speeds):.2f} "
            f"+/- {statistics.stdev(speeds):.2f} tokens/s"
        )

    paired_gains = []

    for repeat in range(1, REPEATS + 1):

        tied_speed = next(
            r["tokens_per_second"] for r in results
            if r["repeat"] == repeat and r["weight_tying"]
        )

        untied_speed = next(
            r["tokens_per_second"] for r in results
            if r["repeat"] == repeat and not r["weight_tying"]
        )

        gain = (tied_speed / untied_speed - 1) * 100

        paired_gains.append(gain)

        print(f"Repeat {repeat}: gain = {gain:.2f}%")

    print(
        f"\nMean paired throughput gain: "
        f"{statistics.mean(paired_gains):.2f}% "
        f"+/- {statistics.stdev(paired_gains):.2f}%"
    )

    output = OUTPUT_DIR / "benchmark_summary.csv"

    with output.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(summary[0].keys())
        )

        writer.writeheader()
        writer.writerows(summary)

    print("\nRepeated benchmark completed.")


if __name__ == "__main__":
    main()
