"""Replay feasible schedules rather than hoping a short stochastic search finds one."""

import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

from src.core.fitness import evaluate_objectives_constraints
from src.core.problem import load_problem


class FeasibleWitnessTests(unittest.TestCase):
    def test_all_bundled_inputs_have_a_replayable_feasible_witness(self):
        for name in ("point3", "point4", "point5"):
            with self.subTest(instance=name):
                payload = json.loads(
                    (
                        Path(__file__).parent / "fixtures" / f"{name}_feasible.json"
                    ).read_text()
                )
                self.assertEqual(
                    hashlib.sha256(Path(payload["instance"]).read_bytes()).hexdigest(),
                    payload["instance_sha256"],
                )
                problem = load_problem(
                    payload["instance"],
                    n_vehicle=payload["n_vehicle"],
                    mcv_start_policy=payload["mcv_start_policy"],
                )
                chromosome = np.asarray(payload["chromosome"])
                self.assertEqual(chromosome.shape, problem.lower.shape)
                self.assertTrue((chromosome >= problem.lower).all())
                self.assertTrue((chromosome <= problem.upper).all())
                np.testing.assert_array_equal(
                    chromosome[: problem.n_edges],
                    np.round(chromosome[: problem.n_edges]),
                )
                objectives, constraints, *_ = evaluate_objectives_constraints(
                    chromosome[None, :],
                    problem.route,
                    problem.n_edges,
                    1,
                    problem.points,
                    problem.time_windows,
                    n_vehicle=problem.n_vehicle,
                    depot=problem.depot,
                    mcv_start_policy=problem.mcv_start_policy,
                )
                self.assertTrue(np.isfinite(objectives).all())
                np.testing.assert_array_equal(constraints, np.zeros((1, 3)))

    def test_point3_witness_is_not_feasible_under_a_different_start_policy(self):
        data = json.loads(
            (Path(__file__).parent / "fixtures/point3_feasible.json").read_text()
        )
        problem = load_problem(data["instance"], n_vehicle=data["n_vehicle"])
        _, constraints, *_ = evaluate_objectives_constraints(
            np.asarray([data["chromosome"]]),
            problem.route,
            problem.n_edges,
            1,
            problem.points,
            problem.time_windows,
            n_vehicle=problem.n_vehicle,
            depot=problem.depot,
            mcv_start_policy="depot_at_zero",
        )
        np.testing.assert_array_equal(constraints[:, :2], np.zeros((1, 2)))
        self.assertGreater(constraints[0, 2], 0.0)
