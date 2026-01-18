"""Optional fixed-assignment feasibility probe; never invoked by the MOGA solver."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from src.core.fitness import evaluate_objectives_constraints
from src.core.problem import load_problem
from src import config


def polish_fixed_assignments(problem, population, *, max_iterations=300):
    if (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, int)
        or max_iterations < 1
    ):
        raise ValueError("max_iterations must be a positive integer")
    population = np.atleast_2d(np.asarray(population, dtype=float))
    n = problem.n_edges
    if (
        population.ndim != 2
        or not len(population)
        or population.shape[1] != 3 * n
        or not np.isfinite(population).all()
        or (population < problem.lower).any()
        or (population > problem.upper).any()
        or not np.equal(population[:, :n], np.round(population[:, :n])).all()
    ):
        raise ValueError(
            "Population must contain valid bounded mixed-integer chromosomes"
        )

    def evaluate(values):
        return evaluate_objectives_constraints(
            values,
            problem.route,
            n,
            len(values),
            problem.points,
            problem.time_windows,
            n_vehicle=problem.n_vehicle,
            depot=problem.depot,
            mcv_start_policy=problem.mcv_start_policy,
        )[:2]

    objectives, constraints = evaluate(population)
    index = int(np.argmin(np.maximum(constraints, 0).sum(axis=1)))
    initial = population[index].copy()
    before = constraints[index].copy()
    calls = 0

    def loss(continuous):
        nonlocal calls
        calls += 1
        candidate = np.concatenate([initial[:n], continuous])[None, :]
        return float(np.maximum(evaluate(candidate)[1], 0).sum())

    best = initial.copy()
    solver_success = True
    if (before > 0).any():
        result = minimize(
            loss,
            initial[n:],
            method="SLSQP",
            bounds=list(zip(problem.lower[n:], problem.upper[n:])),
            options={"maxiter": max_iterations, "ftol": 1e-12},
        )
        solver_success = bool(result.success)
        candidate = np.concatenate(
            [initial[:n], np.clip(result.x, problem.lower[n:], problem.upper[n:])]
        )
        if np.isfinite(candidate).all():
            _, after = evaluate(candidate[None, :])
            if np.maximum(after[0], 0).sum() <= np.maximum(before, 0).sum():
                best = candidate
    objectives, constraints = evaluate(best[None, :])
    info = {
        "method": "SLSQP with fixed MCV assignments; diagnostic only",
        "mcv_start_policy": problem.mcv_start_policy,
        "n_vehicle": problem.n_vehicle,
        "depot": problem.depot.tolist(),
        "before_constraints": before.tolist(),
        "constraints": constraints[0].tolist(),
        "objectives": objectives[0].tolist(),
        "feasible": bool((constraints[0] <= 0).all()),
        "optimizer_success": solver_success,
        "function_calls": calls,
    }
    return best, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--front", type=Path, required=True)
    parser.add_argument("--instance", required=True)
    parser.add_argument("--vehicles", type=int, required=True)
    parser.add_argument("--depot", type=float, nargs=2, default=config.START_POINT)
    parser.add_argument(
        "--mcv-start-policy", choices=["prepositioned", "depot_at_zero"], required=True
    )
    parser.add_argument("--max-iterations", type=int, default=300)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/polish_diagnostic")
    )
    args = parser.parse_args()
    problem = load_problem(
        args.instance,
        n_vehicle=args.vehicles,
        depot=args.depot,
        mcv_start_policy=args.mcv_start_policy,
    )
    with np.load(args.front, allow_pickle=False) as archive:
        population = archive["population"].copy()
    witness, report = polish_fixed_assignments(
        problem, population, max_iterations=args.max_iterations
    )
    report["instance_sha256"] = hashlib.sha256(
        Path(args.instance).read_bytes()
    ).hexdigest()
    report["front_sha256"] = hashlib.sha256(args.front.read_bytes()).hexdigest()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "diagnostic.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    np.savez_compressed(
        args.output_dir / "witness.npz",
        population=witness[None, :],
        objectives=np.asarray([report["objectives"]]),
        constraints=np.asarray([report["constraints"]]),
    )
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
