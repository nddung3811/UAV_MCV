"""Two-population MOGA-OBL search without file, plotting or global RNG side effects."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from src.algorithms.selection import tournament_selection, environmental_selection
from src.algorithms.ga import genetic_operator
from src.algorithms.obl import opposition_based_learning
from src.analysis.pareto import get_non_dominated_indices
from src.core.initialize import initialize_population
from src.core.fitness import evaluate_objectives_constraints, compute_fitness
from src.core.problem import RoutingProblem
from src.decision.topsis import topsis_matlab


@dataclass
class SearchResult:
    population: np.ndarray
    objectives: np.ndarray
    constraints: np.ndarray
    fitness: np.ndarray


def validate_settings(pop_size, generations):
    if (
        isinstance(pop_size, bool)
        or not isinstance(pop_size, (int, np.integer))
        or pop_size < 2
        or pop_size % 2
    ):
        raise ValueError("Population size must be an even integer of at least two")
    if (
        isinstance(generations, bool)
        or not isinstance(generations, (int, np.integer))
        or generations < 0
    ):
        raise ValueError("Generations must be a nonnegative integer")


def optimize(
    problem: RoutingProblem, *, seed=0, pop_size=200, generations=200, p_obl=0.8
) -> SearchResult:
    validate_settings(pop_size, generations)
    if not np.isfinite(p_obl) or not 0 <= p_obl <= 1:
        raise ValueError("p_obl must be between zero and one")
    n_edges = problem.n_edges
    lower, upper = problem.lower, problem.upper
    route, points, time_windows = problem.route, problem.points, problem.time_windows
    evaluation_options = {
        "depot": problem.depot,
        "n_vehicle": problem.n_vehicle,
        "mcv_start_policy": problem.mcv_start_policy,
    }
    # Initialization
    rng = np.random.default_rng(seed)
    pop1 = initialize_population(pop_size, n_edges, lower, upper, rng)
    pop2 = initialize_population(pop_size, n_edges, lower, upper, rng)

    obj1, con1, *_ = evaluate_objectives_constraints(
        pop1, route, n_edges, pop_size, points, time_windows, **evaluation_options
    )
    obj2, con2, *_ = evaluate_objectives_constraints(
        pop2, route, n_edges, pop_size, points, time_windows, **evaluation_options
    )

    fitness1 = compute_fitness(obj1, con1)
    fitness2 = compute_fitness(obj2, con2)

    # Evolution
    for it in range(generations):
        print(f"Generation {it + 1}/{generations}")

        pool1 = tournament_selection(2, pop_size, fitness1, rng)
        pool2 = tournament_selection(2, pop_size, fitness2, rng)

        off1 = genetic_operator(pop1[pool1], n_edges, lower, upper, rng)
        off2 = genetic_operator(pop2[pool2], n_edges, lower, upper, rng)

        if rng.random() < p_obl:
            off1 = np.vstack(
                [off1, opposition_based_learning(off1, lower, upper, n_edges, rng)]
            )
            off2 = np.vstack(
                [off2, opposition_based_learning(off2, lower, upper, n_edges, rng)]
            )

        pop_all_1 = np.vstack([pop1, off1, off2])
        pop_all_2 = np.vstack([pop2, off1, off2])

        obj_all_1, con_all_1, *_ = evaluate_objectives_constraints(
            pop_all_1,
            route,
            n_edges,
            pop_all_1.shape[0],
            points,
            time_windows,
            **evaluation_options,
        )
        obj_all_2, con_all_2, *_ = evaluate_objectives_constraints(
            pop_all_2,
            route,
            n_edges,
            pop_all_2.shape[0],
            points,
            time_windows,
            **evaluation_options,
        )

        pop1, fitness1 = environmental_selection(
            pop_all_1,
            compute_fitness(obj_all_1, con_all_1),
            pop_size,
            obj_all_1,
        )
        pop2, fitness2 = environmental_selection(
            pop_all_2,
            compute_fitness(obj_all_2, con_all_2),
            pop_size,
            obj_all_2,
        )

    objectives, constraints, *_ = evaluate_objectives_constraints(
        pop1, route, n_edges, len(pop1), points, time_windows, **evaluation_options
    )
    if not np.isfinite(objectives).all() or not np.isfinite(constraints).all():
        raise ValueError("Search produced nonfinite objective or constraint values")
    return SearchResult(pop1, objectives, constraints, fitness1)


def candidate_indices(result: SearchResult) -> np.ndarray:
    """Pareto candidates among feasible solutions, or the least-violating fallback."""
    violation = np.maximum(result.constraints, 0.0).sum(axis=1)
    feasible = violation == 0
    pool = np.flatnonzero(feasible if feasible.any() else violation == violation.min())
    return pool[get_non_dominated_indices(result.objectives[pool])]


def select_solution(result: SearchResult) -> int:
    candidates = candidate_indices(result)
    _, index, _ = topsis_matlab(result.objectives[candidates])
    return int(candidates[index])
