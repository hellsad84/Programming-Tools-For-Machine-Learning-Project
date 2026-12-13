import csv
import math
import statistics
from pathlib import Path

ROOT = Path("results/table2")


def read_csv(name):
    with (ROOT / name).open(
        encoding="utf-8", newline=""
    ) as file:
        return list(csv.DictReader(file))


def check(condition, message):
    if not condition:
        raise AssertionError(message)
    print(f"[PASS] {message}")


def close(a, b):
    return math.isclose(
        float(a), float(b),
        rel_tol=1e-8,
        abs_tol=1e-8
    )


def verify_parameters():

    rows = read_csv("params.csv")

    check(len(rows) == 6, "Six parameter configurations")

    data = {r["model"]: r for r in rows}

    for row in rows:

        name = row["model"]
        theory = int(row["theoretical_params"])
        actual = int(row["actual_params"])

        check(
            theory == actual,
            f"{name}: theoretical = actual"
        )

        if row["paper_params"]:

            paper = int(row["paper_params"])
            error = (actual - paper) / paper * 100

            check(
                abs(error) <= 5,
                f"{name}: paper error within 5%"
            )

    for model in ["Base", "Big", "Reduced"]:

        tied = data[f"{model}_Tied"]
        untied = data[f"{model}_Untied"]

        difference = (
            int(untied["actual_params"])
            - int(tied["actual_params"])
        )

        expected = (
            2 * int(tied["vocab_size"])
            * int(tied["d_model"])
        )

        check(
            difference == expected,
            f"{model}: weight tying saves exactly 2Vd"
        )

    return data


def verify_flops(params):

    rows = read_csv("flops.csv")

    check(len(rows) == 2, "Two FLOPs configurations")

    for row in rows:

        name = row["model"]

        forward = int(row["counted_forward_flops"])
        backward = int(row["counted_backward_flops"])
        total = int(row["counted_total_flops"])

        check(
            int(row["parameters"])
            == int(params[name]["actual_params"]),
            f"{name}: parameter count consistent"
        )

        check(
            forward == int(row["analytical_forward_flops"]),
            f"{name}: analytical = counted forward FLOPs"
        )

        check(
            total == forward + backward,
            f"{name}: total FLOPs consistent"
        )

        check(
            backward == 2 * forward,
            f"{name}: backward = 2 x forward"
        )

    check(
        rows[0]["counted_total_flops"]
        == rows[1]["counted_total_flops"],
        "Tied and untied counted FLOPs are equal"
    )

    return {r["model"]: r for r in rows}


def verify_cost(flops):

    rows = read_csv("cost.csv")

    check(len(rows) == 24, "24 training cost records")

    for row in rows:

        name = row["model"]
        steps = int(row["steps"])
        forward = int(row["forward_flops_per_step"])
        training = int(row["training_matmul_flops_per_step"])
        total = int(row["estimated_total_flops"])

        assert training == 3 * forward
        assert total == training * steps

        if name.startswith("Reduced"):

            seconds = float(row["cpu_seconds_per_step"])
            throughput = float(row["cpu_tokens_per_second"])
            hours = float(row["estimated_cpu_hours"])

            tokens = int(row["batch_size"]) * (
                int(row["source_length"])
                + int(row["target_length"])
            )

            assert close(throughput, tokens / seconds)
            assert close(hours, seconds * steps / 3600)

            expected = (
                int(flops[name]["counted_total_flops"])
                * int(row["batch_size"])
            )

            assert training == expected

        else:

            assert not row["cpu_seconds_per_step"]
            assert not row["estimated_cpu_hours"]

    check(True, "All training cost calculations consistent")


def verify_benchmark():

    raw = read_csv("benchmark_repeats.csv")
    summary = read_csv("benchmark_summary.csv")

    check(len(raw) == 10, "Ten benchmark records")
    check(len(summary) == 2, "Two benchmark summaries")

    for row in summary:

        name = row["model"]

        group = [
            r for r in raw if r["model"] == name
        ]

        check(len(group) == 5, f"{name}: five repeats")

        speeds = [
            float(r["tokens_per_second"])
            for r in group
        ]

        times = [
            float(r["seconds_per_step"])
            for r in group
        ]

        expected = {
            "mean_tokens_per_second": statistics.mean(speeds),
            "sd_tokens_per_second": statistics.stdev(speeds),
            "mean_seconds_per_step": statistics.mean(times),
            "median_seconds_per_step": statistics.median(times),
            "sd_seconds_per_step": statistics.stdev(times),
        }

        for key, value in expected.items():

            assert close(row[key], value), (
                f"{name}: inconsistent {key}"
            )

        check(True, f"{name}: benchmark statistics consistent")

    gains = []

    for repeat in range(1, 6):

        tied = next(
            float(r["tokens_per_second"])
            for r in raw
            if int(r["repeat"]) == repeat
            and r["model"] == "Reduced_Tied"
        )

        untied = next(
            float(r["tokens_per_second"])
            for r in raw
            if int(r["repeat"]) == repeat
            and r["model"] == "Reduced_Untied"
        )

        gains.append((tied / untied - 1) * 100)

    mean = statistics.mean(gains)
    sd = statistics.stdev(gains)
    margin = 2.776445 * sd / math.sqrt(5)

    print(f"Mean paired gain: {mean:.2f}%")
    print(f"Sample SD: {sd:.2f}%")
    print(
        f"95% CI: [{mean - margin:.2f}%, "
        f"{mean + margin:.2f}%]"
    )


def verify_files():

    files = [
        "params.csv",
        "flops.csv",
        "cost.csv",
        "benchmark_repeats.csv",
        "benchmark_summary.csv",
        "paper_reference.csv",
        "summary.md",
    ]

    for name in [
        "parameter_comparison",
        "weight_tying_effect",
        "computational_cost",
        "cpu_throughput",
    ]:
        files.extend([f"{name}.png", f"{name}.pdf"])

    for filename in files:

        path = ROOT / filename

        check(
            path.is_file() and path.stat().st_size > 0,
            f"File exists: {filename}"
        )


def main():

    print("\n=== TABLE 2 VERIFICATION ===\n")

    params = verify_parameters()
    flops = verify_flops(params)

    verify_cost(flops)
    verify_benchmark()
    verify_files()

    print("\n==============================")
    print("ALL TABLE 2 CHECKS PASSED")
    print("==============================")


if __name__ == "__main__":
    main()
