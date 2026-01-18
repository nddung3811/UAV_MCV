from pathlib import Path
import tempfile
import unittest
import numpy as np

from src.analysis.metrics import igd, summarize_igd
from src.analysis.runs import load_runs
from src.analysis.igd_vs_paper import load_my_runs


class AnalysisTests(unittest.TestCase):
    def test_summary_uses_sample_standard_deviation(self):
        self.assertEqual(summarize_igd([1.0, 2.0, 3.0]), (1.0, 2.0, 1.0, 3))
        self.assertEqual(summarize_igd([2.0]), (2.0, 2.0, 0.0, 1))
        with self.assertRaises(ValueError):
            summarize_igd([])

    def test_igd_direction_and_identity(self):
        reference = np.array([[0.0, 0.0], [2.0, 0.0]])
        population = np.array([[0.0, 0.0]])
        self.assertEqual(igd(population, reference), 1.0)
        self.assertEqual(igd(reference, population), 0.0)
        self.assertEqual(igd(reference, reference), 0.0)
        self.assertEqual(igd(np.empty((0, 2)), reference), float("inf"))

    def test_igd_rejects_malformed_fronts(self):
        for invalid in (
            np.array([1.0, 2.0]),
            np.array([[np.nan, 0.0]]),
            np.zeros((2, 3)),
        ):
            with self.subTest(shape=invalid.shape), self.assertRaises(ValueError):
                igd(invalid, np.zeros((2, 2)))

    def test_archive_loader_keeps_names_aligned_and_closes_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "a.txt").write_text("ignored")
            np.savez(root / "run_000.npz", unrelated=np.zeros(1))
            np.savez(root / "run_001.npz", pareto_obj=np.array([[1.0, 2.0]]))
            np.savez(root / "other.npz", pareto_obj=np.array([[3.0, 4.0]]))
            runs = load_runs(root)
            self.assertEqual([name for name, _ in runs], ["run_001.npz"])
            (root / "run_001.npz").unlink()
            np.testing.assert_array_equal(runs[0][1], [[1.0, 2.0]])

    def test_missing_instance_returns_two_empty_lists(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(load_my_runs(root, 1), ([], []))

    def test_archive_loader_rejects_nonfinite_values(self):
        with tempfile.TemporaryDirectory() as temp:
            np.savez(Path(temp) / "run_001.npz", pareto_obj=np.array([[np.inf, 0.0]]))
            with self.assertRaises(ValueError):
                load_runs(temp)
