# MCV–UAV Cooperative Routing

**Multi-objective genetic search with opposition-based learning for UAV charging schedules and mobile charging vehicle assignment.**

A local Python research implementation of MOGA-OBL. The UAV visit order and route breaks are fixed by each input instance; the search chooses MCV assignments, charging positions along route edges, and charging durations.

[Quick start](#quick-start) · [Architecture](#architecture) · [Reproduction and model](docs/REPRODUCIBILITY.md) · [Data and publication scope](docs/DATA_AND_PUBLICATION.md) · [Feasibility investigation](docs/FEASIBILITY_INVESTIGATION.md)

## What the solver does

- Evolves two interacting populations of mixed discrete/continuous chromosomes.
- Uses tournament selection, genetic crossover/mutation, opposition-based learning and SPEA2-style environmental selection.
- Minimizes operating cost and lateness against point deadlines. Battery and MCV scheduling violations are handled separately by constraint-dominated fitness.
- Selects a feasible Pareto candidate using TOPSIS. If none is feasible, it returns a clearly marked least-violation fallback.

This is a constrained optimization project. It does not learn a policy or optimize the UAV visit order.

## Quick start

Validated with **CPython 3.12.10 on Windows**. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
python -m unittest discover -s tests -v
python -m src.main --seed 42 --population 8 --generations 3 --no-plots --output-dir results/smoke
```

On macOS/Linux, activate with `source .venv/bin/activate`; those platforms have not been verified in this review. `requirements.txt` records dependency ranges and `requirements-lock.txt` records the tested environment. No API keys, external service or data download are required.

Use an even population of at least two. A small smoke budget validates execution, not convergence or feasibility. The initial nine smoke runs (population 8, three generations) did not find feasible solutions. Follow-up checks found feasible schedules for `point3` and `point4` at all three tested seeds (0, 7, 42), with 3 MCVs and budget 40 × 100. `point5` found a feasible schedule with 8 MCVs, seed 42 and budget 80 × 400. These follow-up results use `prepositioned` MCV starts; see the [controlled comparison](docs/FEASIBILITY_INVESTIGATION.md) for resource counts, model assumptions and unsuccessful runs. Check `selected_feasible` and `selected_constraints` before interpreting an objective vector.

To generate figures, omit `--no-plots`. For a headless machine, set `MPLBACKEND=Agg`. The default `--mcv-start-policy prepositioned` preserves the legacy first-appointment convention: MCVs may be positioned before the UAV horizon. Use `--mcv-start-policy depot_at_zero` to require departure from the depot at time zero; this defines a stricter problem and can prevent feasibility on these inputs. The policy is recorded in JSON. Per-run overrides include:

```bash
python -m src.main --instance data/point4.mat --vehicles 2 --depot 250 250 --seed 7 --population 8 --generations 3 --output-dir results/point4_seed7
```

## Architecture

```mermaid
flowchart LR
    A[CLI / run settings] --> B[Validated RoutingProblem]
    B --> C[MOGA-OBL solver with local RNG]
    C --> D[Constraint-aware Pareto and TOPSIS selection]
    D --> E[JSON / numeric NPZ / optional plots]
    F[Legacy objective archives] --> G[Shared IGD and reporting]
```

| Module | Responsibility |
| --- | --- |
| `src/core/problem.py` | MAT schema, route validation and chromosome bounds |
| `src/core/fitness.py` | Physical objective/constraint evaluation and fitness assignment |
| `src/algorithms/moga.py` | Search loop and final candidate selection; no file or plotting I/O |
| `src/algorithms/{ga,obl,selection}.py` | Variation, opposition and environmental selection |
| `src/experiments/single_run.py` | Input hashing, solver invocation and artifact writing |
| `src/analysis/` | Shared IGD definition, safe archive loading and historical reports |
| `src/visualization/` | Route and Pareto figures |
| `tests/` | Input, selection, physical model, reproducibility and analysis regressions |

The normal runner passes depot and MCV count explicitly. Configuration defaults remain available to legacy callers. Each search uses its own NumPy generator and does not reseed the process-wide RNG.

## Inputs and outputs

The three runnable legacy MAT inputs contain 10, 20 and 30 planar points, fixed 1-based routes, route breaks and per-point deadlines. Their original generator and publication linkage are not established here; see [data scope](docs/DATA_AND_PUBLICATION.md). There is no machine-learning train/test split.

New runs write to ignored `results/` directories:

| Artifact | Contents |
| --- | --- |
| `seed*_mcv*_summary.json` | Seed, input SHA-256, settings, MCV start policy, selected objectives, constraints and feasibility |
| `seed*_mcv*_front.npz` | Final first-population chromosomes, objectives, constraints and candidate indices |
| `best_objective.log` | Append-only compact run log |
| `*_uav_route.png`, `*_mcv_detail.png` | Optional selected-solution figures |

Use a separate output directory for each instance/configuration. Reusing the same seed/MCV tag overwrites its JSON, NPZ and figures. This runner does not resume an interrupted search.

## Historical experiment artifacts

The tracked `results/instance_1`–`instance_6` archives contain 21 objective fronts each, with [historical IGD summaries](results/IGD/igd_vs_matlab_all_instances.csv) and [Pareto plots](results/pareto_plots). The shared IGD implementation reproduced all six stored summaries, using their supplied MATLAB references, normalization and sample standard deviation.

These artifacts belong to the earlier solver. The current review corrected nearest-neighbor truncation, inactive charging costs, MCV timing constraints and final feasibility selection. **Historical objective fronts are not results of the corrected solver**, and their six-instance mapping to the three runnable MAT files is not established. They are not evidence of superiority over a paper baseline or a known true Pareto front.

## Scope and verification

30 regression tests pass, including replayable feasible MOGA schedules for all three bundled inputs and an independent fixed-assignment feasibility probe. Review checks exercised budget/policy comparisons, multiple seeds, CLI overrides and headless plot generation. The full paper protocol and MATLAB numerical parity were not reproduced. Physical constants remain research assumptions; feasibility means compliance with the implemented model, not a deployment certificate. See [reproduction notes and corrections](docs/REPRODUCIBILITY.md).


## Lightweight CI

[Offline checks](.github/workflows/offline-ci.yml) run on the standard Ubuntu runner
only while the repository is public. No deployments, API calls, model/data downloads,
research training or artifact uploads are part of this job. Dependencies are installed
before the tests. The workflow has read-only permissions, pinned actions and a timeout.
