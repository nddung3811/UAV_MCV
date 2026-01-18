import unittest
from unittest.mock import patch

import numpy as np

from src import config
from src.algorithms.moga import (
    SearchResult,
    optimize,
    select_solution,
    candidate_indices,
    validate_settings,
)
from src.algorithms.selection import _truncation, environmental_selection
from src.core.fitness import compute_fitness
from src.core.problem import load_problem


class SearchTests(unittest.TestCase):
    def test_truncation_compares_nearest_neighbors_first(self):
        objectives = np.array([[0.0, 10.0], [1.0, 9.0], [3.0, 7.0], [10.0, 0.0]])
        np.testing.assert_array_equal(
            _truncation(objectives, 1), [False, True, False, False]
        )
        population = np.arange(4)[:, None]
        retained, _ = environmental_selection(
            population, np.full(4, 0.5), 3, objectives
        )
        self.assertEqual(set(retained.ravel()), {0, 2, 3})

    def test_selection_uses_constraints_instead_of_rank_threshold(self):
        result = SearchResult(
            np.zeros((3, 1)),
            np.array([[1.0, 1.0], [10.0, 20.0], [20.0, 30.0]]),
            np.array([[100.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
            np.array([0.1, 1.5, 2.5]),
        )
        np.testing.assert_array_equal(candidate_indices(result), [1])
        self.assertEqual(select_solution(result), 1)

    def test_no_feasible_solution_uses_least_violation(self):
        result = SearchResult(
            np.zeros((3, 1)),
            np.array([[1.0, 1.0], [10.0, 20.0], [20.0, 30.0]]),
            np.array([[10.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]),
            np.array([0.1, 0.2, 0.3]),
        )
        self.assertEqual(select_solution(result), 1)

    def test_search_is_independent_of_global_config_and_rng(self):
        problem = load_problem("data/point4.mat", n_vehicle=2, depot=(250.0, 250.0))
        first = optimize(problem, seed=7, pop_size=4, generations=1)
        state = np.random.get_state()
        with (
            patch.object(config, "N_VEHICLE", 99),
            patch.object(config, "MCV_START_POLICY", "invalid"),
            patch.object(config, "START_POINT", (1e6, 1e6)),
        ):
            second = optimize(problem, seed=7, pop_size=4, generations=1)
        after = np.random.get_state()
        np.testing.assert_array_equal(first.population, second.population)
        np.testing.assert_array_equal(first.objectives, second.objectives)
        np.testing.assert_array_equal(state[1], after[1])
        self.assertEqual(state[2:], after[2:])
        self.assertTrue((first.population >= problem.lower).all())
        self.assertTrue((first.population <= problem.upper).all())

    def test_rejects_noninteger_and_boolean_search_sizes(self):
        for population, generations in [(4.0, 1), (True, 1), (4, 0.5), (4, True)]:
            with (
                self.subTest(population=population, generations=generations),
                self.assertRaises(ValueError),
            ):
                validate_settings(population, generations)

    def test_singleton_fitness_is_finite(self):
        fitness = compute_fitness(np.array([[1.0, 2.0]]), np.zeros((1, 3)))
        np.testing.assert_array_equal(fitness, [0.0])
