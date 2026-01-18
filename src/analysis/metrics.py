"""Shared IGD definition: mean reference-to-approximation nearest distance."""

import numpy as np
from scipy.spatial.distance import cdist


def igd(pop_obj: np.ndarray, pf: np.ndarray) -> float:
    population = np.asarray(pop_obj, dtype=float)
    reference = np.asarray(pf, dtype=float)
    if (
        population.ndim != 2
        or reference.ndim != 2
        or population.shape[1] != reference.shape[1]
        or not population.shape[1]
    ):
        raise ValueError("IGD fronts must be 2D arrays with matching objective columns")
    if not np.isfinite(population).all() or not np.isfinite(reference).all():
        raise ValueError("IGD fronts must contain finite values")
    if not len(population) or not len(reference):
        return float("inf")
    return float(cdist(reference, population).min(axis=1).mean())


def summarize_igd(scores):
    """Best, mean, sample standard deviation and count (singleton std = 0)."""
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("IGD summary requires a nonempty finite vector")
    return (
        float(values.min()),
        float(values.mean()),
        float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        len(values),
    )
