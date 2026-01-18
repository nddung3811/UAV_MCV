"""Experiment boundary: inputs, solver invocation, artifacts and optional plots."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
from src import config
from src.algorithms.moga import (
    optimize,
    validate_settings,
    candidate_indices,
    select_solution,
)
from src.core.problem import load_problem
from src.core.fitness import evaluate_objectives_constraints


def run_experiment(
    seed: int,
    *,
    instance: str | Path | None = None,
    pop_size: int | None = None,
    generations: int | None = None,
    output_dir: str | Path = "results",
    plots: bool = True,
    n_vehicle: int | None = None,
    depot=None,
    mcv_start_policy: str | None = None,
) -> dict:
    pop_size = config.POP_SIZE if pop_size is None else pop_size
    generations = config.MAX_GEN if generations is None else generations
    validate_settings(pop_size, generations)
    instance = Path(config.INSTANCE if instance is None else instance)
    instance_hash = hashlib.sha256(instance.read_bytes()).hexdigest()
    problem = load_problem(
        instance,
        depot=config.START_POINT if depot is None else depot,
        n_vehicle=config.N_VEHICLE if n_vehicle is None else n_vehicle,
        mcv_start_policy=config.MCV_START_POLICY
        if mcv_start_policy is None
        else mcv_start_policy,
    )
    result = optimize(problem, seed=seed, pop_size=pop_size, generations=generations)
    idx = select_solution(result)
    obj_sel = result.objectives[idx]
    selected_feasible = bool((result.constraints[idx] <= 0).all())
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tag = f"seed{seed}_mcv{problem.n_vehicle}"
    summary = {
        "seed": seed,
        "instance": str(instance),
        "instance_sha256": instance_hash,
        "population_size": pop_size,
        "generations": generations,
        "n_vehicle": problem.n_vehicle,
        "mcv_start_policy": problem.mcv_start_policy,
        "depot": problem.depot.tolist(),
        "best_objective": obj_sel.tolist(),
        "selected_constraints": result.constraints[idx].tolist(),
        "selected_feasible": selected_feasible,
        "feasible_count": int(np.all(result.constraints <= 0, axis=1).sum()),
        "candidate_count": len(candidate_indices(result)),
        "selection": "feasible Pareto TOPSIS or least-violation Pareto fallback",
        "p_obl": 0.8,
        "charging_time_bounds": [5.0, 30.0],
        "crossover_probability": 1.0,
        "mutation_probability": 1.0,
    }
    (output_dir / f"{tag}_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    np.savez_compressed(
        output_dir / f"{tag}_front.npz",
        population=result.population,
        objectives=result.objectives,
        constraints=result.constraints,
        candidate_indices=candidate_indices(result),
    )
    log_line = f"seed={seed}, MCV={problem.n_vehicle}, best_objective={obj_sel.tolist()}, feasible={selected_feasible}"
    print(log_line)
    with (output_dir / "best_objective.log").open("a", encoding="utf-8") as stream:
        stream.write(log_line + "\n")
    if plots:
        from src.visualization.routes import plot_uav_route, plot_mcv_charging_detailed

        *_, assignments = evaluate_objectives_constraints(
            result.population[idx : idx + 1],
            problem.route,
            problem.n_edges,
            1,
            problem.points,
            problem.time_windows,
            depot=problem.depot,
            n_vehicle=problem.n_vehicle,
            mcv_start_policy=problem.mcv_start_policy,
        )
        plot_uav_route(
            problem.points,
            problem.route,
            problem.depot,
            save_path=str(output_dir / f"{tag}_uav_route.png"),
        )
        plot_mcv_charging_detailed(
            problem.points,
            problem.route,
            problem.depot,
            assignments[0],
            title=f"MCV charging (seed={seed}, MCV={problem.n_vehicle}, feasible={selected_feasible})",
            save_path=str(output_dir / f"{tag}_mcv_detail.png"),
        )
    return summary


if __name__ == "__main__":
    run_experiment(seed=config.SEED)
