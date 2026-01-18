# Reproducibility and model notes

## Environment and execution

Use the pinned `requirements-lock.txt` environment and run from the repository
root. The review used CPython 3.12.10 on Windows. The smoke command in the root
README uses population 8 and three generations; defaults in `src/config.py`
are population 200 and 200 generations and take substantially longer. No
full-budget paper experiments were run during this review.

`--instance`, `--vehicles`, `--depot`, `--seed`, `--population`, `--generations`,
`--mcv-start-policy`, `--output-dir` and `--no-plots` control one run. Depot and MCV count travel through
the validated problem into the evaluator; they do not require global mutation.
The solver uses a local NumPy generator. Use identical code, input SHA-256,
settings and pinned dependencies to reproduce a run. Output summaries intentionally
omit wall-clock duration so deterministic runs can be compared directly.

## Input contract

MAT files require `point` (finite N×2 planar coordinates), `bestroute` (a
permutation of all 1-based point indices) and `bestbreak` (strictly increasing
interior route offsets, or empty). Optional `time_windows` contains one finite
nonnegative deadline per point, not an earliest/latest pair. MCV count must be
a positive integer. The depot has two finite coordinates. Route edges must
allow a charging clearance of six coordinate units at each non-depot endpoint;
zero-length or too-short edges fail instead of producing reversed bounds.

Each chromosome contains three blocks of length E: vehicle assignment (0 means
no charge), charging position ratio, and charging duration (5–30). The UAV route
returns to the depot at supplied breaks. No route order is learned.

## Physical model and selection

The evaluator retains the legacy research constants in `src/core/fitness.py`:
UAV capacity 200, speed 2.2, MCV speed 1.5, charge rate 5, and the original
energy/cost assumptions. Units are inherited model units, not calibrated field
measurements. Objectives are cost and accumulated deadline lateness. Lateness
is an objective; it is not part of the hard feasibility flag.

The three nonnegative constraint components represent low UAV battery, battery
overcharge, and MCV travel-time deficits. The MCV component always checks travel between appointments. The default
`prepositioned` convention allows positioning before the UAV horizon; first-trip
travel still contributes to cost. The optional `depot_at_zero` convention also
checks departure from the depot to the first appointment at time zero. The
previous review imposed this stricter convention without verifying that it
matched the legacy model. See [the investigation](FEASIBILITY_INVESTIGATION.md).
An overlap is a time deficit even for two charges at the same location. There
is no separate deadline for returning the MCV to the depot.

The solver evolves two populations; the reported final archive is population
one, matching the legacy reporting scope. Feasible candidates have all
constraints <= 0. Their nondominated subset enters TOPSIS. If there are no
feasible solutions, only minimum-total-violation candidates enter the Pareto
filter and TOPSIS; the summary explicitly marks that fallback infeasible.
A very small search budget often returns such a fallback.

## Corrections from the previous implementation

- Truncation now compares nearest-neighbor distances first. Previously its
  lexicographic key order prioritized the farthest distances.
- Fitness < 1 identifies the strength/density selection threshold, not physical
  feasibility. Final selection now uses the actual constraints.
- Electricity cost includes charging duration only on assigned charging edges.
- MCV timing now uses nonnegative travel-time deficits instead of dividing
  distance by zero/negative time gaps. Initial depot departure is controlled by
  the explicit start policy rather than unconditionally added to the model.
  This changes the third constraint's units and the relative violation ranking.
- Singleton fitness no longer indexes beyond its distance matrix.

These are behavior changes. Previous objective fronts and numerical claims
cannot be attributed to the corrected solver without rerunning experiments.

## IGD and historical references

`src.analysis.metrics.igd` computes the mean nearest distance from every reference
point to the approximation front. Both fronts must use the same normalization.
It returns infinity for an empty front and rejects nonfinite/mismatched inputs.
All four reporting entry points share this definition. Summary spread is the
sample standard deviation (`ddof=1`), with zero for a single observation.

Legacy `run_*.npz` readers load numeric `pareto_obj` arrays with pickle disabled,
close archives promptly and keep filenames aligned with loaded fronts.
`python -m src.analysis.igd_vs_paper` prints the six historical summaries without
rerunning the search. It uses `data/TPF.mat` and `data/normalize.mat`; their filenames
and cell arrays do not certify a paper's true Pareto front. A union-derived
reference from other analysis scripts is an empirical approximation and must
not be described as an independently known optimum.

The newer `seed*_mcv*_front.npz` schema is separate from legacy run archives.
Use its constraints to filter feasible rows before constructing any new IGD
experiment. A run with no feasible rows must be reported as a feasibility
failure, rather than silently scored as a feasible front.

## Review validation

The 30-test unittest suite covers data boundaries, bounds, truncation, explicit
problem configuration, local RNG isolation, feasible/fallback selection,
inactive charging costs, MCV scheduling edge cases, archive
loading and metric/reporting consistency. Nine bounded runs across three
inputs and three seeds produced finite outputs but no feasible solutions at
that tiny budget. A separate headless CLI run generated both route figures.
All six archived IGD summaries were reproduced from 126 stored fronts; this
checks reporting reproducibility, not the scientific validity of those fronts.

Follow-up feasibility checks increased the budget and isolated the MCV start
assumption. Under prepositioning, point3 and point4 succeeded at seeds 0, 7 and
42 with 3 MCVs and 40 × 100. Point5 succeeded with 8 MCVs, seed 42 and 80 × 400.
The repository retains feasible MOGA chromosomes with input hashes and settings
for exact replay, and an optional SLSQP diagnostic with fixed assignments. This
probe is not part of the default solver. See [the full comparison and commands](FEASIBILITY_INVESTIGATION.md).
