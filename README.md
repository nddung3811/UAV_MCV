# MOGA-OBL for UAV–MCV Cooperative Routing

This repository implements a **Multi-Objective Genetic Algorithm with Opposition-Based Learning (MOGA-OBL)**
for a **UAV–MCV cooperative routing and charging problem**.

The code is a clean Python refactor of an original MATLAB-based implementation,
with **no change to the underlying optimization logic**.

---

[Run the Python implementation](#6-running-the-code) · [Benchmark summary](results/IGD/igd_vs_matlab_all_instances.csv)

## Experiment results

The repository includes 21 runs for each of six instances. The summary reports the best, mean and standard deviation of inverted generational distance (IGD) per instance. Lower IGD indicates closer agreement with the reference front used for that instance.

[IGD summary](results/IGD/igd_vs_matlab_all_instances.csv) · [All Pareto plots](results/pareto_plots)

![Pareto plot for instance 1](results/pareto_plots/instance_1_pareto.png)


## 1. Problem Overview

The problem considers:

- **UAV (Unmanned Aerial Vehicle)** performing a reconnaissance route over a set of points.
- **MCVs (Mobile Charging Vehicles)** that travel on the ground to charge the UAV at selected locations.
- The UAV route is **fixed**.
- Decision variables determine:
  - Which MCV (if any) charges the UAV on each route edge.
  - The charging location along the edge.
  - The charging duration.

### Objectives (minimization)

1. **Total operational cost**
2. **Time window violation** (if applicable)

### Constraints

- UAV battery capacity limits
- MCV travel feasibility
- Charging time and energy limits

---

## 2. Algorithm: MOGA-OBL

The solution is based on:

- Multi-Objective Genetic Algorithm (MOGA)
- Opposition-Based Learning (OBL)
- Tournament selection
- Environmental selection (SPEA2-style fitness)
- TOPSIS-based decision making

---

## 3. Project Structure

```
src/
├─ algorithms/
│  ├─ ga.py
│  ├─ obl.py
│  └─ selection.py
│
├─ core/
│  ├─ fitness.py
│  └─ initialize.py
│
├─ decision/
│  └─ topsis.py
│
├─ experiments/
│  └─ single_run.py
│
├─ io/
│  └─ mat.py
│
├─ visualization/
│  ├─ pf.py
│  └─ routes.py
│
├─ config.py
└─ main.py
```

---

## 4. Installation

### Requirements

- Python 3.10+

Install all dependencies used by the runner and analysis scripts from the repository root:

```bash
python -m pip install -r requirements.txt
```

---

## 5. Configuration

Edit `src/config.py` to define problem parameters such as:

- Number of MCVs
- Start location
- Input data file (.mat)

The UAV route and route breaks come from the input file. `POP_SIZE` and `MAX_GEN` configure the search budget. The existing genetic operator uses crossover and mutation probabilities of 1.0; the legacy `CROSS_PROB` and `MUT_PROB` constants are unused by this runner.

---

## 6. Running the Code

Run a small reproducible smoke experiment first:

```bash
python -m src.main --seed 42 --population 4 --generations 1 --no-plots --output-dir results/smoke
python -m unittest discover -s tests -v
```

`--instance`, `--population`, `--generations`, `--seed` and `--output-dir` override the defaults for one run. Use an even population of at least two. `--no-plots` skips plotting dependencies and figure generation. The runner writes a JSON summary containing the seed, input SHA-256, experiment parameters, selected objectives and constraints. Give each experiment its own output directory to retain results from different configurations.

Run a single experiment from the project root:

```
python -m src.main
```

or

```
python -m src.experiments.single_run
```

---

## 7. Output

Results are saved in the `results/` directory, including:

- Best objective values
- UAV route plots
- MCV charging route plots
- Pareto front visualization

---

## 8. Reproducibility

Use the configured random seed, input instance, and dependency versions when reproducing an experiment. Compare IGD values as recorded for each instance and its own reference front.

---

## 9. Algorithm Name

**MOGA-OBL**
(Multi-Objective Genetic Algorithm with Opposition-Based Learning)

---

## 10. License

For academic and research use.
