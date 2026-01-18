"""Validated routing inputs and chromosome bounds, independent of output/CLI state."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.io.mat import load_mat


@dataclass(frozen=True)
class RoutingProblem:
    points: np.ndarray
    route: np.ndarray
    time_windows: np.ndarray | None
    depot: np.ndarray
    n_vehicle: int
    lower: np.ndarray
    upper: np.ndarray
    mcv_start_policy: str = "prepositioned"

    @property
    def n_edges(self) -> int:
        return len(self.route) - 1


def _build_route(bestroute, bestbreak, depot_id):
    breaks = np.concatenate(([0], bestbreak, [len(bestroute)]))
    route = [depot_id]
    for start, stop in zip(breaks[:-1], breaks[1:]):
        route.extend(bestroute[start:stop].tolist())
        route.append(depot_id)
    return np.asarray(route, dtype=int)


def _bounds_for_edges(
    route, points, depot, n_vehicle, t_charge_min=5.0, t_charge_max=30.0, scope=6.0
):
    n_edges = len(route) - 1
    depot_id = len(points) + 1
    coordinates = np.vstack([points, depot])
    lower = np.zeros(3 * n_edges)
    upper = np.zeros(3 * n_edges)
    upper[:n_edges] = n_vehicle
    for i, (u, v) in enumerate(zip(route[:-1], route[1:])):
        distance = float(np.linalg.norm(coordinates[u - 1] - coordinates[v - 1]))
        required = scope * (int(u != depot_id) + int(v != depot_id))
        if distance <= 0 or distance < required:
            raise ValueError("Route edge is too short for the charging clearance")
        lo = 0.0 if u == depot_id else scope / distance
        hi = 1.0 if v == depot_id else (distance - scope) / distance
        lower[n_edges + i] = lo
        upper[n_edges + i] = hi
    lower[2 * n_edges :] = t_charge_min
    upper[2 * n_edges :] = t_charge_max
    return lower, upper


def _integer_vector(value, name):
    raw = np.asarray(value, dtype=float).ravel()
    if not np.isfinite(raw).all() or not np.equal(raw, np.floor(raw)).all():
        raise ValueError(f"{name} must contain finite integer indices")
    return raw.astype(int)


def load_problem(
    path: str | Path,
    *,
    depot=(300.0, 300.0),
    n_vehicle=3,
    mcv_start_policy="prepositioned",
) -> RoutingProblem:
    if mcv_start_policy not in ("prepositioned", "depot_at_zero"):
        raise ValueError("Unknown MCV start policy")
    if (
        isinstance(n_vehicle, bool)
        or not isinstance(n_vehicle, (int, np.integer))
        or n_vehicle < 1
    ):
        raise ValueError("n_vehicle must be a positive integer")
    depot = np.asarray(depot, dtype=float)
    if depot.shape != (2,) or not np.isfinite(depot).all():
        raise ValueError("Depot must contain two finite coordinates")
    data = load_mat(path)
    if not {"point", "bestroute", "bestbreak"}.issubset(data):
        raise ValueError("Instance requires point, bestroute and bestbreak fields")
    points = np.asarray(data["point"], dtype=float)
    if (
        points.ndim != 2
        or points.shape[1] != 2
        or not len(points)
        or not np.isfinite(points).all()
    ):
        raise ValueError("point must be a finite, nonempty (N, 2) matrix")
    nodes = _integer_vector(data["bestroute"], "bestroute")
    if not np.array_equal(np.sort(nodes), np.arange(1, len(points) + 1)):
        raise ValueError("bestroute must visit each 1-based point exactly once")
    breaks = _integer_vector(data["bestbreak"], "bestbreak")
    if (
        (breaks <= 0).any()
        or (breaks >= len(nodes)).any()
        or (np.diff(breaks) <= 0).any()
    ):
        raise ValueError("bestbreak must be strictly increasing interior route offsets")
    windows = None
    if "time_windows" in data:
        windows = np.asarray(data["time_windows"], dtype=float).ravel()
        if (
            windows.shape != (len(points),)
            or not np.isfinite(windows).all()
            or (windows < 0).any()
        ):
            raise ValueError(
                "time_windows must contain one finite nonnegative deadline per point"
            )
    route = _build_route(nodes, breaks, len(points) + 1)
    lower, upper = _bounds_for_edges(route, points, depot, n_vehicle)
    return RoutingProblem(
        points, route, windows, depot, int(n_vehicle), lower, upper, mcv_start_policy
    )
