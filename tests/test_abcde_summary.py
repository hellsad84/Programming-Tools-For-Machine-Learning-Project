"""Exercise the ABCDE command line with temporary artifacts, without training."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import experiment_matrix as matrix


GROUPS = {
    "A": ("base", "A_h1", "A_h4", "A_h16"),
    "B": ("B_dk4", "B_dk8"),
    "C": ("C_N1", "C_N2", "C_N4", "C_w256"),
    "D": ("D_p0", "D_p02", "D_ls0"),
    "E": ("E_learned",),
}
SEEDS = (11, 22, 33)
IDS = "".join(f"valid-{i:05d}\n" for i in range(1014)).encode()


class SummaryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "downloaded"
        self.work = self.root / "work"

    def command(self, *args, error=None):
        result = subprocess.run(
            [sys.executable, str(matrix.ROOT / "experiment_matrix.py"), *args],
            cwd=self.root, env=dict(os.environ, ABCDE_WORK_DIR=str(self.work)),
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0 if error is None else 1,
                         result.stdout + result.stderr)
        if error:
            self.assertIn(error, result.stderr)

    def summarize(self, scope="all", error=None):
        self.command("summarize", "--artifacts", str(self.source),
                     "--scope", scope, "--source-run", "12345", error=error)
        if error:
            self.assertFalse((self.work / "results" / "source.json").exists())
        else:
            source = matrix.read_json(self.work / "results" / "source.json")
            self.assertEqual((source["run_id"], source["scope"]), (12345, scope))

    def fixture(self, scope="all"):
        if scope in ("all", "table1"):
            table = self.source / "abcde-table1"
            table.mkdir(parents=True)
            layers = ("attention", "recurrent", "conv", "restricted")
            lengths = (16, 32, 64, 128, 256, 512, 1024)
            (table / "measurements.csv").write_text("layer,n\n" + "".join(
                f"{layer},{n}\n" for layer in layers for n in lengths))
            matrix.write_json(table / "slopes.json", {"measured_slope": dict.fromkeys(layers, 1.0)})
            (table / "source-run.txt").write_text("12345\n")
        for group, names in GROUPS.items():
            if scope not in ("all", group):
                continue
            rows = []
            root = self.source / f"abcde-{group}"
            for name in names:
                for seed in SEEDS:
                    cfg = dict(matrix.load_config(name), seed=seed, device="cpu")
                    metrics = {k: cfg[k] for k in (
                        "heads", "seed", "d_k", "d_v", "pe", "norm", "tie_weights",
                        "label_smoothing", "length_penalty", "max_new_tokens")}
                    metrics.update(
                        steps=3000, decode="beam", beam=4, evaluated_pairs=1014,
                        split="valid", timing_subset_only=False, bleu=18.0,
                        validation_nll=3.0, perplexity=20.0, parameter_count=100,
                        train_seconds=10.0, decode_seconds=2.0,
                        ids_sha256=hashlib.sha256(IDS).hexdigest(),
                        manifest_sha256=matrix.sha256_file(matrix.DATA_SOURCE / "manifest.json"),
                    )
                    folder = root / "runs" / "abcde" / f"{name}_s{seed}"
                    matrix.write_json(folder / "resolved_config.json", cfg)
                    matrix.write_json(folder / "eval" / "metrics.json", metrics)
                    (folder / "eval" / "valid.ids.txt").write_bytes(IDS)
                    (folder / "eval" / "source-run.txt").write_text("12345\n")
                    rows.append(matrix.ledger_row(name, seed, metrics))
            matrix.write_json(root / "runs" / "abcde" / "ledger.json", rows)

    def ledger(self, group="E"):
        return self.source / f"abcde-{group}" / "runs" / "abcde" / "ledger.json"

    def metric(self):
        return self.ledger().parent / "E_learned_s11" / "eval" / "metrics.json"

    def corrupt(self, field, value):
        self.fixture("E")
        metrics = matrix.read_json(self.metric())
        metrics[field] = value
        matrix.write_json(self.metric(), metrics)
        # Keep the ledger and metrics in agreement to test the protocol itself.
        rows = matrix.read_json(self.ledger())
        if field in rows[0]:
            rows[0][field] = value
            matrix.write_json(self.ledger(), rows)
        self.summarize("E", error=field)

    def test_full_matrix(self):
        self.fixture()
        self.summarize()
        self.command("check", "--scope", "all")
        with (self.work / "results/abcde/runs.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 42)
        self.assertEqual({(row["config"], int(row["seed"])) for row in rows},
                         {(name, seed) for names in GROUPS.values()
                          for name in names for seed in SEEDS})

    def test_missing_run(self):
        self.fixture()
        matrix.write_json(self.ledger(), matrix.read_json(self.ledger())[:-1])
        self.summarize(error="requires 42 runs")

    def test_empty_ledger(self):
        self.fixture()
        matrix.write_json(self.ledger(), [])
        self.summarize(error="empty")
        matrix.write_json(self.work / "runs/abcde/ledger.json", [])
        for command in ("check", "merge"):
            self.command(command, error="empty")

    def test_duplicate_in_one_ledger(self):
        self.fixture("E")
        rows = matrix.read_json(self.ledger())
        matrix.write_json(self.ledger(), rows + [rows[0]])
        self.summarize("E", error="duplicate")

    def test_cross_artifact_duplicate_preserving_count(self):
        self.fixture()
        rows = matrix.read_json(self.ledger())
        rows[0] = matrix.read_json(self.ledger("A"))[0]
        matrix.write_json(self.ledger(), rows)
        self.summarize(error="duplicate")

    def test_missing_metrics(self):
        self.fixture("E")
        self.metric().unlink()
        self.summarize("E", error="metrics.json")

    def test_steps(self):
        self.corrupt("steps", 2000)

    def test_beam_size(self):
        self.corrupt("beam", 2)

    def test_validation_size(self):
        self.corrupt("evaluated_pairs", 1000)

    def test_inconsistent_ids(self):
        self.fixture("E")
        changed = IDS.replace(b"valid-00000", b"other-00000")
        self.metric().with_name("valid.ids.txt").write_bytes(changed)
        for path in (self.metric(), self.ledger()):
            data = matrix.read_json(path)
            record = data[0] if isinstance(data, list) else data
            record["ids_sha256"] = hashlib.sha256(changed).hexdigest()
            matrix.write_json(path, data)
        self.summarize("E", error="validation IDs")

    def test_manifest(self):
        self.corrupt("manifest_sha256", "0" * 64)

    def test_unexpected_seed(self):
        self.fixture()
        rows = matrix.read_json(self.ledger())
        rows[0]["seed"] = 44
        matrix.write_json(self.ledger(), rows)
        self.summarize(error="invalid configuration or seed")

    def test_partial_scopes(self):
        for scope, count in (("A", 12), ("B", 6), ("C", 12), ("D", 9), ("E", 3), ("table1", 0)):
            with self.subTest(scope=scope):
                self.source = self.root / scope / "downloaded"
                self.work = self.root / scope / "work"
                self.fixture(scope)
                self.summarize(scope)
                source = matrix.read_json(self.work / "results/source.json")
                self.assertEqual(source["validated_runs"], count)
                if count:
                    self.command("check", "--scope", scope)
                else:
                    self.assertTrue((self.work / "results/table1/measurements.csv").is_file())
                    self.assertFalse((self.work / "runs/abcde/ledger.json").exists())

    def test_archive_cannot_supply_missing_metrics(self):
        self.fixture("E")
        archive = self.source / "abcde-results" / self.metric().relative_to(self.source / "abcde-E")
        archive.parent.mkdir(parents=True, exist_ok=True)
        self.metric().rename(archive)
        self.summarize("E", error="metrics.json")
        self.assertTrue(archive.is_file())

    def test_staged_files_survive_removing_download_directory(self):
        self.fixture()
        archive = self.source / "abcde-A" / "results/abcde/report.pdf"
        archive.parent.mkdir(parents=True)
        archive.write_bytes(b"archived")
        self.summarize()
        self.source.rename(self.root / "offline")
        self.command("check", "--scope", "all")
        self.assertEqual(len(list((self.work / "runs/abcde").glob("*/eval/metrics.json"))), 42)
        self.assertFalse((self.work / "results/abcde/report.pdf").exists())

    def test_same_wrong_ids_in_every_run(self):
        self.fixture("E")
        changed = IDS.replace(b"valid-00000", b"other-00000")
        rows = matrix.read_json(self.ledger())
        for row in rows:
            path = self.source / "abcde-E" / row["metrics_path"]
            path.with_name("valid.ids.txt").write_bytes(changed)
            row["ids_sha256"] = hashlib.sha256(changed).hexdigest()
            matrix.write_json(path, dict(matrix.read_json(path), ids_sha256=row["ids_sha256"]))
        matrix.write_json(self.ledger(), rows)
        self.summarize("E", error="validation IDs")

    def test_wrong_run_id(self):
        self.fixture()
        self.metric().with_name("source-run.txt").write_text("99999")
        self.summarize(error="mismatched source run")

    def test_legacy_cannot_mix_with_new(self):
        self.fixture()
        self.metric().with_name("source-run.txt").unlink()
        self.command("summarize", "--scope", "all", "--source-run", "12345",
                     "--artifacts", self.source, "--allow-legacy", error="mismatched source run")
        self.assertFalse((self.work / "results").exists())

    def test_legacy_requires_explicit_recovery(self):
        self.fixture("E")
        for marker in self.source.rglob("source-run.txt"):
            marker.unlink()
        self.summarize("E", error="mismatched source run")
        self.work = self.root / "recovery"
        self.command("summarize", "--scope", "E", "--source-run", "12345",
                     "--artifacts", self.source, "--allow-legacy")
        self.command("check", "--scope", "E")

    def test_missing_slopes_does_not_write_tables(self):
        self.fixture()
        (self.source / "abcde-table1/slopes.json").unlink()
        self.summarize(error="slopes.json")
        self.assertFalse((self.work / "results").exists())

    def test_empty_measurements(self):
        self.fixture("table1")
        (self.source / "abcde-table1/measurements.csv").write_text("")
        self.summarize("table1", error="incomplete Table 1")

    def test_greedy_decoding(self):
        self.corrupt("decode", "greedy")

    def test_partial_scope_missing_one_seed(self):
        self.fixture("E")
        matrix.write_json(self.ledger(), matrix.read_json(self.ledger())[:-1])
        self.summarize("E", error="requires 3 runs")

    def test_repeated_seed_argument_rejected_before_restore(self):
        with patch.object(matrix, "restore", side_effect=AssertionError("unexpected restore")):
            with self.assertRaisesRegex(SystemExit, "unique seeds"):
                matrix.main(["run", "--exp", "E", "--seeds", "11,11"])

    def test_recheck_rejects_swapped_source(self):
        self.fixture("E")
        self.summarize("E")
        marker = self.work / "runs/abcde/E_learned_s11/eval/source-run.txt"
        marker.write_text("99999")
        for command in ("check", "merge"):
            self.command(command, error="mismatched source run")
