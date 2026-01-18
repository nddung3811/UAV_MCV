"""Load legacy objective fronts without pickle or dangling archive handles."""

from pathlib import Path
import numpy as np


def load_runs(directory) -> list[tuple[str, np.ndarray]]:
    runs = []
    for path in sorted(Path(directory).glob("run_*.npz")):
        with np.load(path, allow_pickle=False) as data:
            if "pareto_obj" not in data:
                continue
            values = np.asarray(data["pareto_obj"], dtype=float).copy()
        if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
            raise ValueError(f"Invalid objective front: {path.name}")
        runs.append((path.name, values))
    return runs
