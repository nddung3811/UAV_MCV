"""Run a budget/start-policy comparison without changing inputs or global settings."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import time

from src.experiments.single_run import run_experiment
from src.algorithms.moga import validate_settings
from src import config


def parse_budget(text):
    try:
        population, generations = map(int, text.lower().split("x"))
        validate_settings(population, generations)
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError(
            "Budget must be EVEN_POPULATIONxGENERATIONS, e.g. 40x100"
        ) from exc
    return population, generations


def source_digest():
    """Hash Python sources, including unpublished edits, without reading private files."""
    digest = hashlib.sha256()
    for path in sorted(Path("src").rglob("*.py")):
        digest.update(path.as_posix().encode() + b"\0")
        digest.update(path.read_text(encoding="utf-8").replace("\r\n", "\n").encode())
        digest.update(b"\0")
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--instances",
        nargs="+",
        default=["data/point3.mat", "data/point4.mat", "data/point5.mat"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument(
        "--budgets", nargs="+", type=parse_budget, default=[(8, 3), (40, 100)]
    )
    parser.add_argument("--vehicles", nargs="+", type=int, default=[3])
    parser.add_argument("--depot", type=float, nargs=2, default=config.START_POINT)
    parser.add_argument(
        "--policies",
        nargs="+",
        choices=["prepositioned", "depot_at_zero"],
        default=["prepositioned", "depot_at_zero"],
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/feasibility_study")
    )
    args = parser.parse_args()
    if len({Path(p).stem for p in args.instances}) != len(args.instances):
        parser.error("Instance stems must be unique within a study")
    if any(n < 1 for n in args.vehicles):
        parser.error("Vehicle counts must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"source_sha256": source_digest(), "runs": []}
    for instance in args.instances:
        for seed in args.seeds:
            for vehicles in args.vehicles:
                for policy in args.policies:
                    for population, generations in args.budgets:
                        tag = f"{Path(instance).stem}_seed{seed}_mcv{vehicles}_{policy}_{population}x{generations}"
                        directory = args.output_dir / tag
                        directory.mkdir(parents=True, exist_ok=True)
                        print(f"Running {tag}", flush=True)
                        start = time.perf_counter()
                        with (directory / "search.log").open(
                            "w", encoding="utf-8", buffering=1
                        ) as log:
                            with contextlib.redirect_stdout(log):
                                summary = run_experiment(
                                    seed,
                                    instance=instance,
                                    pop_size=population,
                                    generations=generations,
                                    n_vehicle=vehicles,
                                    mcv_start_policy=policy,
                                    plots=False,
                                    depot=args.depot,
                                    output_dir=directory,
                                )
                        row = summary | {"elapsed_seconds": time.perf_counter() - start}
                        report["runs"].append(row)
                        (args.output_dir / "report.json").write_text(
                            json.dumps(report, indent=2, allow_nan=False) + "\n",
                            encoding="utf-8",
                        )
                        print(
                            f"  feasible={row['selected_feasible']}, constraints={row['selected_constraints']}",
                            flush=True,
                        )


if __name__ == "__main__":
    main()
