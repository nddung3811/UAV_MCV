from __future__ import annotations
import argparse
from .experiments.single_run import run_experiment
from . import config


def main():
    parser = argparse.ArgumentParser(description="Run a UAV-MCV routing experiment")
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--instance", default=config.INSTANCE)
    parser.add_argument("--population", type=int, default=config.POP_SIZE)
    parser.add_argument("--generations", type=int, default=config.MAX_GEN)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--vehicles", type=int, default=config.N_VEHICLE)
    parser.add_argument(
        "--depot", type=float, nargs=2, default=config.START_POINT, metavar=("X", "Y")
    )
    parser.add_argument(
        "--mcv-start-policy",
        choices=("prepositioned", "depot_at_zero"),
        default=config.MCV_START_POLICY,
    )
    args = parser.parse_args()
    run_experiment(
        seed=args.seed,
        instance=args.instance,
        pop_size=args.population,
        generations=args.generations,
        output_dir=args.output_dir,
        plots=not args.no_plots,
        n_vehicle=args.vehicles,
        depot=args.depot,
        mcv_start_policy=args.mcv_start_policy,
    )


if __name__ == "__main__":
    main()
