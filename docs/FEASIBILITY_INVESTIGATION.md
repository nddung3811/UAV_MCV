# Feasibility investigation

## Finding

The nine original population-8 / generation-3 runs were integration checks, not
a convergence study. A larger budget found feasible schedules. A second issue
was introduced during the earlier review: requiring each MCV to leave the depot
at time zero changed the legacy first-appointment convention without evidence
that this was the intended experimental assumption. It was a model change, not
an established correction to the original problem.

The assumption is now explicit and appears in every run summary:

| Policy | First charging appointment |
| --- | --- |
| `prepositioned` (default) | No within-horizon deadline for travel from depot to first appointment; compatible with the legacy convention |
| `depot_at_zero` | MCV must reach the first appointment after departing the depot at time zero |

Prepositioning assumes travel can occur before the UAV planning horizon. Its
travel cost is still included. Both policies enforce travel time and nonoverlap
between charging appointments, battery constraints and the same cost model.
This does not establish which assumption was used by an external paper.

## Controlled budget checks

Input files, seed 42, depot `(300, 300)` and physical constants were kept fixed
for the following runs. Feasible means all three implemented constraint sums
are exactly zero, without a relaxed acceptance tolerance.

| Instance | MCVs | Start policy | Population × generations | Feasible | Selected constraint vector |
| --- | ---: | --- | ---: | --- | --- |
| point3 | 3 | prepositioned | 40 × 100 | Yes | [0, 0, 0] |
| point3 | 3 | depot_at_zero | 40 × 100 | No | [0, 0, 52.0863] |
| point4 | 3 | prepositioned | 40 × 100 | Yes | [0, 0, 0] |
| point4 | 3 | depot_at_zero | 40 × 100 | Yes | [0, 0, 0] |
| point5 | 3 | prepositioned | 40 × 100 | No | [94.5320, 142.5378, 634.0598] |
| point5 | 3 | depot_at_zero | 40 × 100 | No | [99.8814, 42.7820, 665.8571] |
| point5 | 3 | prepositioned | 80 × 200 | No | [51.0633, 115.4708, 631.1790] |
| point5 | 8 | prepositioned | 80 × 200 | No | [0, 0, 1.3737] |
| point5 | 8 | prepositioned | 80 × 400 | Yes | [0, 0, 0] |

Point3 and point4 also found feasible schedules at seeds 0 and 7 with 3 MCVs,
population 40, 100 generations and prepositioning: all three tested seeds
succeeded for both inputs. The point5 population-80 / generation-400 result is
a single-seed finding, not a measured success rate or a quality benchmark.
No feasible 3-MCV point5 schedule was found in the tested budgets; that is not
a proof that the 3-MCV problem is infeasible. Increasing MCV count changes the
problem and is reported separately from increasing budget.

[Machine-readable run table](experiments/feasibility_budget_comparison.csv) records
input hashes, resource counts, policies, budgets and constraint components. Its
`source_origin` distinguishes initial-review smoke data, explicit-policy runs
and prepositioning probes whose constraints were replayed exactly under the
explicit evaluator. A source digest identifies the Python source snapshot
where the study runner was used.

## Why the start convention matters

With the current constants, an initially full UAV needs to spend at least 22
energy units before a minimum five-unit charge can avoid overcharge (the
charging delay consumes another 0.5). On a first straight edge from the depot,
this requires at least 48.4 distance units before charging. At that location,
an MCV starting simultaneously at speed 1.5 arrives later than the UAV at
speed 2.2 by at least `48.4 / 1.5 - (48.4 / 2.2 + 0.5) = 9.7667` time units.
Thus a first-edge charge cannot satisfy both requirements under depot-at-zero.

A necessary-condition check examined every possible first-charge edge, using
the battery-admissible ratio interval and minimizing the convex arrival-time
deficit along that interval. It found no reachable first appointment on point3
route 1 and on all four point5 routes under the listed constants. Those routes
also cannot finish on their initial battery alone. This explains why a bigger
search budget cannot resolve that start assumption for these inputs; point4
does have reachable appointments. These conclusions depend on the fixed speed,
minimum charging duration and no-wait timing model. Changing those assumptions
would define another experiment, not an invisible optimization fix.

## Search difficulty and an independent feasibility probe

The 8-MCV point5 result at 80 × 200 was already battery-feasible but retained
a small MCV scheduling deficit. A separate SLSQP probe, holding every discrete
MCV assignment fixed, adjusted only charging ratios and durations and obtained
[0, 0, 0]. This demonstrated an available continuous feasible region near that
candidate. The later unmodified MOGA search at 80 × 400 also found a feasible
schedule, so the final point5 witness does not depend on the probe.

`src.experiments.polish_diagnostic` reproduces the auxiliary probe. It is never
invoked by the default MOGA solver and must not be reported as a raw MOGA result.
The regression input `tests/fixtures/point5_polish_start.json` retains the near-
feasible candidate. Optimizer success is recorded separately from actual
feasibility, and a worse candidate is rejected.

## Relation to archived MATLAB results

The six MATLAB reference-population cells contain vehicle IDs reaching 5, 8
and 10; they do not describe the default 3-MCV smoke setup. Their recorded
constraint arrays are zero, but replaying the populations against a MAT input
chosen by chromosome width does not reproduce those arrays even with the
pre-review Python evaluator. Matching dimensions is insufficient to establish
identical instance data, depot, physical constants and chromosome semantics.
Those references therefore cannot certify numerical parity with this Python
model. The investigation neither assumes they were infeasible in their own
original setup nor claims to have recreated that setup.

## Reproduction

```bash
python -m unittest discover -s tests -v
python -m src.experiments.feasibility_study --instances data/point3.mat data/point4.mat --seeds 0 7 42 --budgets 40x100 --vehicles 3 --policies prepositioned --output-dir results/feasibility_small
python -m src.experiments.feasibility_study --instances data/point3.mat data/point4.mat data/point5.mat --seeds 42 --budgets 40x100 --vehicles 3 --policies prepositioned depot_at_zero --output-dir results/policy_comparison
python -m src.experiments.feasibility_study --instances data/point5.mat --seeds 42 --budgets 80x200 80x400 --vehicles 8 --policies prepositioned --output-dir results/point5_budget
```

Each study writes per-run JSON/NPZ artifacts, a search log and an aggregate
`report.json`. It does not resume interrupted runs. Use a new directory for a
new protocol. These local CPU runs need no external service or API.

The optional probe can be run on the population-80 / generation-200 archive:

```bash
python -m src.experiments.polish_diagnostic --front results/point5_budget/point5_seed42_mcv8_prepositioned_80x200/seed42_mcv8_front.npz --instance data/point5.mat --vehicles 8 --mcv-start-policy prepositioned --output-dir results/point5_probe
```

Three MOGA-produced feasible chromosomes are retained in `tests/fixtures/`,
each with its input hash, MCV count, policy, seed and search budget. Tests replay
them against the real evaluator, validate all gene bounds/assignments and require
exact zero constraints. They provide repeatable feasibility regression coverage
without running hundreds of generations in the test suite.
