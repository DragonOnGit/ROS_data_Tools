"""Bounded, browser-friendly previews for large CSV-backed datasets."""

from __future__ import annotations

import gzip
import math
from typing import Any, Dict, Iterable, Iterator, Optional, Tuple

import numpy as np

from bag_parser import PoseData


def sample_indices(size: int, maximum: int) -> np.ndarray:
    size = max(0, int(size))
    maximum = max(1, int(maximum))
    if size <= maximum:
        return np.arange(size, dtype=np.int64)
    return np.linspace(0, size - 1, maximum, dtype=np.int64)


def pose_series(data: PoseData, maximum: int = 5000) -> Dict[str, list]:
    count = min(*(len(getattr(data, key)) for key in ("timestamp", "x", "y", "z")))
    indices = sample_indices(count, maximum)
    result: Dict[str, list] = {}
    for key in ("timestamp", "x", "y", "z", "roll", "pitch", "yaw"):
        values = np.asarray(getattr(data, key), dtype=float)[:count]
        result[key] = values[indices].tolist()
    result["total_points"] = int(count)
    result["sampled_points"] = int(len(indices))
    return result


def pointcloud_preview(
    chunks: Iterable[np.ndarray], maximum: int = 100_000,
    bbox: Optional[Tuple[float, float, float, float, float, float]] = None,
) -> np.ndarray:
    """Return at most ``maximum`` XYZ rows using deterministic stride sampling."""
    reservoir = np.empty((0, 3), dtype=np.float32)
    priorities = np.empty(0, dtype=np.float64)
    rng = np.random.default_rng(500)
    for chunk in chunks:
        values = np.asarray(chunk, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] < 3:
            continue
        values = values[:, :3]
        values = values[np.isfinite(values).all(axis=1)]
        if bbox is not None and len(values):
            xmin, xmax, ymin, ymax, zmin, zmax = bbox
            mask = ((values[:, 0] >= xmin) & (values[:, 0] <= xmax) &
                    (values[:, 1] >= ymin) & (values[:, 1] <= ymax) &
                    (values[:, 2] >= zmin) & (values[:, 2] <= zmax))
            values = values[mask]
        if not len(values):
            continue
        keys = rng.random(len(values))
        if len(values) > maximum:
            selected = np.argpartition(keys, maximum - 1)[:maximum]
            values, keys = values[selected], keys[selected]
        combined = np.concatenate((reservoir, values), axis=0)
        combined_keys = np.concatenate((priorities, keys), axis=0)
        if len(combined) > maximum:
            selected = np.argpartition(combined_keys, maximum - 1)[:maximum]
            reservoir, priorities = combined[selected], combined_keys[selected]
        else:
            reservoir, priorities = combined, combined_keys
    if not len(reservoir):
        return np.empty((0, 3), dtype=np.float32)
    return reservoir[np.argsort(priorities)]


def grid_metadata(grid_map: Any) -> Dict[str, Any]:
    grid = np.asarray(grid_map.grid if grid_map is not None else np.empty((0, 0)))
    return {
        "width": int(grid.shape[1]) if grid.ndim == 2 else 0,
        "height": int(grid.shape[0]) if grid.ndim == 2 else 0,
        "origin": np.asarray(getattr(grid_map, "origin", [0.0, 0.0]), dtype=float).tolist(),
        "resolution": float(getattr(getattr(grid_map, "config", None), "resolution", 0.0)),
        "dtype": "int8",
        "occupied_value": 100,
        "free_value": 0,
        "unknown_value": -1,
    }


def compressed_grid(grid_map: Any) -> bytes:
    grid = np.asarray(grid_map.grid, dtype=np.int8, order="C")
    return gzip.compress(grid.tobytes(order="C"), compresslevel=6)
