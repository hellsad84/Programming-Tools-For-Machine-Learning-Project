"""Regression checks for the report verifier, using the archived results."""
import contextlib
import csv
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import check_report_gains as checker

EVIDENCE = Path(__file__).resolve().parents[1] / "results/week4/full"


class TestCheckReportGains(unittest.TestCase):
    def test_published_results(self):
        runs, pairs, gains, changes = checker.verify(EVIDENCE)
        self.assertEqual((len(runs), len(pairs)), (12, 6))
        self.assertEqual([gains[n,]["eight_wins"] for n in checker.SIZES], [3, 3])
        self.assertAlmostEqual(gains[5000,]["mean_gain"], 1.5649576185462273)
        self.assertAlmostEqual(gains[2500,]["mean_gain"], 0.9651691433977639)
        self.assertTrue(all(row["gain_change_small_minus_full"] < 0 for row in changes.values()))

    def test_wrong_published_gain_fails_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "full"
            shutil.copytree(EVIDENCE, path)
            csv_path = path / "paired.csv"
            with csv_path.open(newline="") as f:
                rows = list(csv.reader(f))
            rows[1][2] = "9.999"
            with csv_path.open("w", newline="") as f:
                csv.writer(f).writerows(rows)
            stderr = io.StringIO()
            with patch("sys.argv", ["check_report_gains.py", str(path)]), contextlib.redirect_stderr(stderr):
                self.assertEqual(checker.main(), 1)
            self.assertIn("paired.csv:2, (5000, 11): bleu_gain", stderr.getvalue())

    def test_mismatched_paired_batches_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "full"
            shutil.copytree(EVIDENCE, path)
            metrics = path / "evidence/2500/h8_s11/metrics.json"
            m = json.loads(metrics.read_text())
            m["batch_order_sha256"] = "0" * 64
            metrics.write_text(json.dumps(m))
            with self.assertRaisesRegex(ValueError, "2500 pairs / seed 11: mismatched batch_order_sha256"):
                checker.verify(path)


if __name__ == "__main__":
    unittest.main()
