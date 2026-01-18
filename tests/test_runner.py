import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src import config
from src.algorithms.ga import genetic_operator
from src.experiments.single_run import run_experiment


class RunnerTests(unittest.TestCase):
    def test_small_run_repeats_and_writes_configuration(self):
        with tempfile.TemporaryDirectory() as output:
            first = run_experiment(
                42, pop_size=4, generations=1, output_dir=output, plots=False
            )
            second = run_experiment(
                42, pop_size=4, generations=1, output_dir=output, plots=False
            )
            self.assertEqual(first, second)
            summary = json.loads(
                (
                    Path(output) / f"seed42_mcv{config.N_VEHICLE}_summary.json"
                ).read_text()
            )
            self.assertEqual(summary, first)
            self.assertEqual(summary["population_size"], 4)
            self.assertEqual(summary["generations"], 1)
            self.assertEqual(summary["mcv_start_policy"], config.MCV_START_POLICY)
            self.assertEqual(len(summary["instance_sha256"]), 64)
            self.assertFalse(list(Path(output).glob("*.png")))

    def test_explicit_start_policy_is_written_to_artifact(self):
        with tempfile.TemporaryDirectory() as output:
            summary = run_experiment(
                42,
                pop_size=4,
                generations=0,
                output_dir=output,
                plots=False,
                mcv_start_policy="depot_at_zero",
            )
            saved = json.loads(
                (
                    Path(output) / f"seed42_mcv{config.N_VEHICLE}_summary.json"
                ).read_text()
            )
            self.assertEqual(summary["mcv_start_policy"], "depot_at_zero")
            self.assertEqual(saved["mcv_start_policy"], "depot_at_zero")

    def test_invalid_sizes_fail_before_loading_data(self):
        for size in (0, 1, 3):
            with self.subTest(size=size), self.assertRaises(ValueError):
                run_experiment(0, pop_size=size, instance="missing.mat")
        with self.assertRaises(ValueError):
            run_experiment(0, generations=-1, instance="missing.mat")

    def test_fixed_continuous_genes_survive_mutation(self):
        parents = np.array([[1.0, 0.5, 10.0]] * 8)
        lower = np.array([0.0, 0.5, 10.0])
        upper = np.array([3.0, 0.5, 10.0])
        with np.errstate(divide="raise", invalid="raise"):
            offspring = genetic_operator(
                parents, 1, lower, upper, np.random.default_rng(42), mutation_prob=100
            )
        np.testing.assert_array_equal(offspring[:, 1:], parents[:, 1:])


if __name__ == "__main__":
    unittest.main()
