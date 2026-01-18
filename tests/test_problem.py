import tempfile
from pathlib import Path
import unittest

import numpy as np
from scipy.io import savemat

from src.core.problem import load_problem


class ProblemTests(unittest.TestCase):
    def test_bundled_instances_have_valid_bounds_and_route(self):
        for name in ("point3", "point4", "point5"):
            with self.subTest(name=name):
                problem = load_problem(f"data/{name}.mat")
                self.assertTrue((problem.lower <= problem.upper).all())
                self.assertEqual(len(problem.lower), 3 * problem.n_edges)
                nodes = problem.route[problem.route != len(problem.points) + 1]
                np.testing.assert_array_equal(
                    np.sort(nodes), np.arange(1, len(nodes) + 1)
                )

    def test_invalid_mat_fields_fail_at_boundary(self):
        valid = {
            "point": np.array([[30.0, 0.0], [60.0, 0.0]]),
            "bestroute": np.array([1.0, 2.0]),
            "bestbreak": np.array([]),
            "time_windows": np.array([50.0, 100.0]),
        }
        invalid = [
            {"point": [[np.nan, 0.0], [60.0, 0.0]]},
            {"bestroute": [1.5, 2.0]},
            {"bestroute": [1, 1]},
            {"bestroute": [0, 2]},
            {"bestbreak": [0]},
            {"bestbreak": [1, 1]},
            {"bestbreak": [2]},
            {"time_windows": [10.0]},
            {"time_windows": [np.inf, 100.0]},
            {"time_windows": [-1.0, 100.0]},
            {"point": [[30.0, 0.0], [30.0, 0.0]]},
            {"point": [[30.0, 0.0], [35.0, 0.0]]},
        ]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "instance.mat"
            for update in invalid:
                with self.subTest(update=update):
                    savemat(path, valid | update)
                    with self.assertRaises(ValueError):
                        load_problem(path, depot=(0.0, 0.0))
            savemat(path, {"point": valid["point"]})
            with self.assertRaisesRegex(ValueError, "requires"):
                load_problem(path)

    def test_invalid_vehicle_count_and_depot_fail_before_loading(self):
        with self.assertRaisesRegex(ValueError, "start policy"):
            load_problem("missing.mat", mcv_start_policy="unknown")
        for vehicles in (0, -1, 1.5, True):
            with self.subTest(vehicles=vehicles), self.assertRaises(ValueError):
                load_problem("missing.mat", n_vehicle=vehicles)
        for depot in ([0], [0, np.inf]):
            with self.subTest(depot=depot), self.assertRaises(ValueError):
                load_problem("missing.mat", depot=depot)
