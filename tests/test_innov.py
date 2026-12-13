"""Checks for the innovation batch: config isolation, widths, parameters, stats.

The 14-config Table 3 matrix must stay exactly 14 configs; the four F
configurations must differ from `base` only in heads / d_k / d_v; the paired
statistics must return exactly zero when a system is compared with itself.
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import experiment_matrix as em
import innov_matrix
import paired_stats

VOCAB = 4000  # data/manifest.json: 4,000 BPE pieces

ABC = em.EXPERIMENTS
F_NAMES = ("F_h1_dk16", "F_h2_dk16", "F_h4_dk16", "F_h1_dk64")


class ConfigIsolationTests(unittest.TestCase):
    def test_table3_still_has_exactly_14_configs(self):
        configs = em.read_json(ROOT / "configs" / "abcde.json")
        self.assertEqual(len(configs), 14)
        listed = [name for group in ABC.values() for name in group]
        self.assertEqual(sorted(configs), sorted(listed))
        self.assertFalse([name for name in configs if name.startswith("F_")])

    def test_all_still_means_14_runs_of_config(self):
        self.assertEqual(len([n for group in ABC.values() for n in group]), 14)
        self.assertNotIn("F", ABC)

    def test_innovation_batch_is_five_configs(self):
        configs = innov_matrix.load_configs()
        self.assertEqual(list(configs), list(innov_matrix.ORDER))
        self.assertEqual(set(configs), {"base", *F_NAMES})

    def test_f_configs_differ_only_in_head_shape(self):
        abcde = em.read_json(ROOT / "configs" / "abcde.json")
        innov = innov_matrix.load_configs()
        for name in F_NAMES:
            changed = {key for key in abcde["base"]
                       if innov[name].get(key) != abcde["base"].get(key)}
            self.assertLessEqual(changed, {"heads", "d_k", "d_v"},
                                 f"{name} changed {sorted(changed)}")
        self.assertEqual(innov["base"], abcde["base"])

    def test_widths(self):
        configs = innov_matrix.load_configs()
        self.assertEqual(innov_matrix.width_of(configs["base"]), 128)
        self.assertEqual(innov_matrix.width_of(configs["F_h1_dk16"]), 16)
        self.assertEqual(innov_matrix.width_of(configs["F_h2_dk16"]), 32)
        self.assertEqual(innov_matrix.width_of(configs["F_h4_dk16"]), 64)
        self.assertEqual(innov_matrix.width_of(configs["F_h1_dk64"]), 64)

    def test_expected_parameter_table(self):
        self.assertEqual(innov_matrix.EXPECTED_PARAMS["base"], 2929056)  # archived Table 3
        self.assertEqual(innov_matrix.EXPECTED_PARAMS["F_h1_dk16"], 2409936)
        self.assertEqual(innov_matrix.EXPECTED_PARAMS["F_h2_dk16"], 2484096)
        self.assertEqual(innov_matrix.EXPECTED_PARAMS["F_h4_dk16"], 2632416)
        self.assertEqual(innov_matrix.EXPECTED_PARAMS["F_h1_dk64"], 2632416)


class ParameterInstanceTests(unittest.TestCase):
    """The equal-parameter claim is only real if model instances agree."""

    def test_model_instances_match_the_table(self):
        import torch
        from week2.model import build_model, count_parameters

        torch.set_num_threads(1)
        configs = innov_matrix.load_configs()
        for name in innov_matrix.ORDER:
            config = configs[name]
            model = build_model(VOCAB, int(config["heads"]), config)
            self.assertEqual(count_parameters(model), innov_matrix.EXPECTED_PARAMS[name],
                             f"{name}: model instance differs from the audit table")

    def test_width64_pair_has_identical_parameter_count(self):
        import torch
        from week2.model import build_model, count_parameters

        torch.set_num_threads(1)
        configs = innov_matrix.load_configs()
        wide = count_parameters(build_model(VOCAB, 4, configs["F_h4_dk16"]))
        narrow = count_parameters(build_model(VOCAB, 1, configs["F_h1_dk64"]))
        self.assertEqual(wide, narrow)


class PairedStatsTests(unittest.TestCase):
    def test_signflip_is_exact(self):
        self.assertEqual(paired_stats.signflip_p([0.0, 0.0, 0.0]), 1.0)
        self.assertEqual(paired_stats.signflip_p([1.0, 1.0, 1.0]), 0.25)
        self.assertEqual(paired_stats.signflip_p([1.0, -1.0]), 1.0)

    def test_holm(self):
        self.assertEqual(paired_stats.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_describe_seed_deltas(self):
        record = paired_stats.describe_seed_deltas(
            [(11, 20.0, 18.0), (22, 19.0, 18.0), (33, 21.0, 18.0)])
        self.assertEqual(record["deltas"], [2.0, 1.0, 3.0])
        self.assertAlmostEqual(record["delta_mean"], 2.0)
        self.assertAlmostEqual(record["delta_sd"], 1.0)

    def test_self_pair_is_exactly_zero(self):
        run = {"config": "x", "seed": 11,
               "metrics": {"bleu": 1.0, "chrf": 1.0},
               "pred": ["a b c", "d e f", "g h i"],
               "ref": ["a b c", "d e f", "g h i"],
               "ids": ["1", "2", "3"]}
        point, averaged = paired_stats.bootstrap_metric(
            {11: run}, {11: run}, [11], resamples=16)
        self.assertEqual([system - reference for _, system, reference in point], [0.0])
        self.assertTrue(all(value == 0.0 for value in averaged))
        stats = paired_stats.describe_bootstrap(averaged)
        self.assertEqual(stats["delta_mean"], 0.0)
        self.assertEqual(stats["ci95_low"], 0.0)
        self.assertEqual(stats["ci95_high"], 0.0)

    def test_ids_must_match(self):
        left = {"pred": ["a"], "ref": ["a"], "ids": ["1"], "metrics": {}}
        right = {"pred": ["b"], "ref": ["a"], "ids": ["2"], "metrics": {}}
        with self.assertRaises(ValueError):
            paired_stats.bootstrap_metric({11: left}, {11: right}, [11], resamples=2)


if __name__ == "__main__":
    unittest.main()
