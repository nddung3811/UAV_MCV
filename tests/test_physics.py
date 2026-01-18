import unittest
import numpy as np

from src.core.fitness import _mcv_schedule_violation, evaluate_objectives_constraints


class PhysicsTests(unittest.TestCase):
    def test_first_charge_requires_reachable_arrival_from_depot(self):
        violation = _mcv_schedule_violation(
            np.array([[10.0, 0.0]]),
            np.array([2.0]),
            np.array([5.0]),
            np.zeros(2),
            2.0,
            start_policy="depot_at_zero",
        )
        self.assertEqual(violation, 3.0)

    def test_prepositioned_policy_does_not_add_first_trip_deadline(self):
        actual = _mcv_schedule_violation(
            np.array([[10.0, 0.0]]),
            np.array([2.0]),
            np.array([5.0]),
            np.zeros(2),
            2.0,
            start_policy="prepositioned",
        )
        self.assertEqual(actual, 0.0)

    def test_start_policy_changes_only_initial_arrival_feasibility(self):
        population = np.array([[1.0, 0.0, 0.5, 0.5, 5.0, 5.0]])
        arguments = (
            population,
            np.array([2, 1, 2]),
            2,
            1,
            np.array([[120.0, 0.0]]),
            None,
        )
        legacy_obj, legacy_con, *_ = evaluate_objectives_constraints(
            *arguments, depot=np.zeros(2), n_vehicle=1, mcv_start_policy="prepositioned"
        )
        strict_obj, strict_con, *_ = evaluate_objectives_constraints(
            *arguments, depot=np.zeros(2), n_vehicle=1, mcv_start_policy="depot_at_zero"
        )
        np.testing.assert_array_equal(legacy_con, np.zeros((1, 3)))
        np.testing.assert_array_equal(legacy_obj, strict_obj)
        np.testing.assert_array_equal(legacy_con[:, :2], strict_con[:, :2])
        self.assertGreater(strict_con[0, 2], 0)

    def test_travel_between_charges_uses_available_time(self):
        violation = _mcv_schedule_violation(
            np.array([[10.0, 0.0], [20.0, 0.0]]),
            np.array([5.0, 8.0]),
            np.array([7.0, 10.0]),
            np.zeros(2),
            2.0,
        )
        self.assertEqual(violation, 4.0)

    def test_zero_gap_and_overlap_remain_finite(self):
        for second_start, expected in [(5.0, 0.0), (4.0, 1.0)]:
            with (
                self.subTest(second_start=second_start),
                np.errstate(divide="raise", invalid="raise"),
            ):
                actual = _mcv_schedule_violation(
                    np.zeros((2, 2)),
                    np.array([0.0, second_start]),
                    np.array([5.0, 8.0]),
                    np.zeros(2),
                    2.0,
                )
                self.assertEqual(actual, expected)

    def test_unassigned_charge_genes_do_not_create_electricity_cost(self):
        population = np.array(
            [[0.0, 0.0, 0.5, 0.5, 5.0, 30.0], [0.0, 0.0, 0.5, 0.5, 30.0, 5.0]]
        )
        objectives, constraints, *_ = evaluate_objectives_constraints(
            population,
            np.array([2, 1, 2]),
            2,
            2,
            np.array([[30.0, 0.0]]),
            None,
            depot=np.zeros(2),
            n_vehicle=1,
        )
        np.testing.assert_array_equal(objectives[:, 0], [0.0, 0.0])
        np.testing.assert_array_equal(objectives[0], objectives[1])
        np.testing.assert_array_equal(constraints, np.zeros((2, 3)))
