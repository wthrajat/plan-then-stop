"""Offline tests for the clustered statistics and the power simulation. No Tinker, no raw files.

    ../../../.venv/bin/python -m unittest test_cluster -v
"""

from __future__ import annotations

import argparse
import contextlib
import io
import itertools
import random
import unittest
from unittest import mock

import numpy as np

import cluster
import clustered as cs
import power
import tables


def _brute_wilcoxon(differences: list[float]) -> float:
    nonzero = [d for d in differences if d != 0]
    ranks = cs._midranks(np.abs(np.array(nonzero)))
    observed = sum(r for r, d in zip(ranks, nonzero) if d > 0)
    sums = [
        sum(r for r, s in zip(ranks, signs) if s)
        for signs in itertools.product((0, 1), repeat=len(nonzero))
    ]
    lower = sum(v <= observed + 1e-9 for v in sums) / len(sums)
    upper = sum(v >= observed - 1e-9 for v in sums) / len(sums)
    return min(1.0, 2 * min(lower, upper))


class PromptTests(unittest.TestCase):
    def test_sign_test_all_one_way(self):
        self.assertEqual(cs.sign_test(np.array([-0.1] * 8 + [0.0, 0.0])), (0, 8, 2 / 256))

    def test_wilcoxon_all_positive(self):
        self.assertAlmostEqual(cs.wilcoxon_exact(np.array([0.1, 0.2, 0.3, 0.4, 0.5])), 2 / 32)

    def test_wilcoxon_matches_brute_force_with_ties(self):
        rng = random.Random(3)
        for _ in range(30):
            values = [rng.choice([-0.5, -0.25, 0.0, 0.1, 0.25, 0.5]) for _ in range(9)]
            self.assertAlmostEqual(cs.wilcoxon_exact(np.array(values)), _brute_wilcoxon(values))

    def test_icc_extremes(self):
        all_or_nothing = cs.Arm.from_lists([[1] * 10, [0] * 10, [1] * 10, [0] * 10])
        self.assertAlmostEqual(cs.icc_anova(all_or_nothing), 1.0)
        same_rate = cs.Arm.from_lists([[1, 0] * 5] * 4)
        self.assertLessEqual(cs.icc_anova(same_rate), 0.0)
        self.assertIsNone(cs.icc_anova(cs.Arm.from_lists([[1, 0, 1]])))

    def test_design_effect(self):
        arm = cs.Arm.from_lists([[1] * 10, [0] * 10])
        self.assertAlmostEqual(cs.design_effect(arm, 0.5), 5.5)

    def test_wilson_matches_v1(self):
        cluster._import_v1()
        from reuse import wilson_interval

        for hits, total in ((111, 320), (0, 224), (7, 320)):
            ours, theirs = cs.wilson_interval(hits, total), wilson_interval(hits, total)
            self.assertAlmostEqual(ours[0], theirs[0], places=4)
            self.assertAlmostEqual(ours[1], theirs[1], places=4)


class BootstrapTests(unittest.TestCase):
    def test_single_prompt_is_reply_noise_only(self):
        arm = cs.Arm.from_lists([[1] * 100 + [0] * 300])
        samples = cs.paired_bootstrap(arm, arm, 20_000, seed=1)
        expected = np.sqrt(2 * 0.25 * 0.75 / 400)
        self.assertAlmostEqual(float(samples.std()), expected, delta=0.002)

    def test_identical_arms_centre_on_zero(self):
        arm = cs.Arm.from_lists([[1] * k + [0] * (8 - k) for k in range(8)])
        low, high = cs.percentile_interval(cs.paired_bootstrap(arm, arm, 5000, seed=2))
        self.assertLess(low, 0.0)
        self.assertGreater(high, 0.0)

    def test_pairing_draws_the_same_prompts(self):
        # Prompts with identical rates in both arms but very different across prompts: pairing
        # removes the between-prompt spread, so the difference interval stays narrow.
        base = cs.Arm.from_lists([[1] * 40, [0] * 40] * 5)
        low, high = cs.percentile_interval(cs.paired_bootstrap(base, base, 5000, seed=3))
        self.assertEqual((low, high), (0.0, 0.0))

    def test_fixed_seed_is_reproducible(self):
        arm = cs.Arm.from_lists([[1, 0, 0], [1, 1, 0], [0, 0, 0]])
        first = cs.paired_bootstrap(arm, arm, 100, seed=9)
        self.assertTrue(np.array_equal(first, cs.paired_bootstrap(arm, arm, 100, seed=9)))

    def test_seeds_bootstrap_shape(self):
        base = cs.Arm.from_lists([[1, 1, 0, 0]] * 3)
        adapters = [cs.Arm.from_lists([[0, 0, 0, 0]] * 3)] * 4
        samples = cs.seeds_bootstrap(base, adapters, 500, seed=4)
        self.assertEqual(samples.shape, (500,))
        self.assertLess(samples.max(), 0.0)

    def test_compare_reports_v1_interval_and_prompt_tests(self):
        base = [[1] * 20 + [0] * 20, [0] * 40, [1] * 10 + [0] * 30]
        tuned = [[1] * 2 + [0] * 38, [0] * 40, [0] * 40]
        row = tables.compare(base, tuned, 2000, seed=0)
        self.assertEqual(row["sign"], (0, 2, 0.5))
        self.assertLessEqual(row["clustered_interval"][1], 0.0)
        self.assertLessEqual(row["v1_interval"][1], 0.0)
        self.assertEqual(row["prompts_failing_base"], 2)

    def test_compare_single_prompt_has_no_prompt_tests(self):
        row = tables.compare([[1] * 30 + [0] * 70], [[1] * 5 + [0] * 95], 1000, seed=0)
        self.assertNotIn("sign", row)
        self.assertIn("newcombe", row)


class PowerTests(unittest.TestCase):
    def test_t_quantile(self):
        self.assertAlmostEqual(power.t_quantile(0.975, 9), 2.262, places=2)
        self.assertAlmostEqual(power.t_quantile(0.975, 29), 2.045, places=3)
        self.assertAlmostEqual(power.t_quantile(0.95, 59), 1.671, places=3)

    def test_calibrated_hits_the_target(self):
        scenario = {"mean": 0.25, "icc": 0.3, "shift": 0.0, "sigma": 1.0}
        moved = power.calibrated(scenario, -0.125)
        base, tuned = power.true_change(moved)
        self.assertAlmostEqual(tuned - base, -0.125, places=2)

    def test_power_rises_with_prompts(self):
        scenario = power.calibrated({"mean": 0.25, "icc": 0.3, "shift": 0.0, "sigma": 0.0}, -0.125)
        with mock.patch.object(power, "SIMULATIONS", 600):
            few = power.power_drop(scenario, 10, 8, seed=1)
            many = power.power_drop(scenario, 60, 8, seed=1)
            null = power.power_drop({**scenario, "shift": 0.0}, 60, 8, seed=1)
        self.assertLess(few, many)
        self.assertLess(null, 0.08)


class MockRunTests(unittest.TestCase):
    def test_report_and_power_on_mock_labels(self):
        labels = cluster._mock_labels(seed=0)
        args = argparse.Namespace(draws=200, seed=0, mock=True)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            results = tables.run_report(labels, args, None)
            with mock.patch.object(power, "SIMULATIONS", 100), \
                    mock.patch.object(power, "PROMPTS", (10,)), \
                    mock.patch.object(power, "REPLIES", (4,)):
                power_results = power.run_power(labels, args, None)
        self.assertIn("held-out chat", out.getvalue())
        self.assertTrue(results["seeds"])
        self.assertTrue(power_results["tables"])


if __name__ == "__main__":
    unittest.main()
