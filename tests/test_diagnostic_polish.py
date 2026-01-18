import json
from pathlib import Path
import unittest

import numpy as np

from src.core.problem import load_problem
from src.experiments.polish_diagnostic import polish_fixed_assignments


class DiagnosticPolishTests(unittest.TestCase):
    def fixture(self, name):
        data = json.loads((Path(__file__).parent / "fixtures" / name).read_text())
        problem = load_problem(
            data["instance"],
            n_vehicle=data["n_vehicle"],
            mcv_start_policy=data["mcv_start_policy"],
        )
        return problem, np.asarray(data["chromosome"])

    def test_continuous_polish_recovers_a_strictly_feasible_schedule(self):
        problem, initial = self.fixture("point5_polish_start.json")
        best, report = polish_fixed_assignments(problem, initial)
        self.assertGreater(sum(report["before_constraints"]), 1.0)
        self.assertTrue(report["feasible"])
        np.testing.assert_array_equal(report["constraints"], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(
            best[: problem.n_edges], initial[: problem.n_edges]
        )
        self.assertTrue((best >= problem.lower).all())
        self.assertTrue((best <= problem.upper).all())

    def test_already_feasible_witness_is_not_modified(self):
        problem, initial = self.fixture("point3_feasible.json")
        best, report = polish_fixed_assignments(problem, initial)
        np.testing.assert_array_equal(best, initial)
        self.assertTrue(report["feasible"])
        self.assertEqual(report["function_calls"], 0)

    def test_invalid_assignments_and_iteration_limits_are_rejected(self):
        problem, initial = self.fixture("point3_feasible.json")
        for count in (0, -1, 1.5, True):
            with self.subTest(count=count), self.assertRaises(ValueError):
                polish_fixed_assignments(problem, initial, max_iterations=count)
        invalid = initial.copy()
        invalid[0] = 0.5
        with self.assertRaises(ValueError):
            polish_fixed_assignments(problem, invalid)
