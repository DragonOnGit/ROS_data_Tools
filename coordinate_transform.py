# -*- coding: utf-8 -*-
"""Three-dimensional TF graph and streamed point-cloud conversion."""

from __future__ import annotations

import bisect
import json
import math
import tempfile
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

from csv_topic_store import CsvTopicStore


def _normalize_quaternion(q: Iterable[float]) -> np.ndarray:
    value = np.asarray(list(q), dtype=float)
    norm = np.linalg.norm(value)
    if norm <= 1e-15:
        raise ValueError("Quaternion has zero length")
    return value / norm


def _quaternion_matrix(q: Iterable[float]) -> np.ndarray:
    x, y, z, w = _normalize_quaternion(q)
    return np.array(
        [
            [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
            [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
            [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
        ], dtype=float,
    )


def _matrix_quaternion(m: np.ndarray) -> np.ndarray:
    trace = float(np.trace(m))
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s,
             (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    else:
        i = int(np.argmax(np.diag(m)))
        if i == 0:
            s = math.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
            q = [0.25*s, (m[0, 1]+m[1, 0])/s, (m[0, 2]+m[2, 0])/s,
                 (m[2, 1]-m[1, 2])/s]
        elif i == 1:
            s = math.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
            q = [(m[0, 1]+m[1, 0])/s, 0.25*s, (m[1, 2]+m[2, 1])/s,
                 (m[0, 2]-m[2, 0])/s]
        else:
            s = math.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
            q = [(m[0, 2]+m[2, 0])/s, (m[1, 2]+m[2, 1])/s, 0.25*s,
                 (m[1, 0]-m[0, 1])/s]
    return _normalize_quaternion(q)


def _slerp(q0: np.ndarray, q1: np.ndarray, fraction: float) -> np.ndarray:
    q0, q1 = _normalize_quaternion(q0), _normalize_quaternion(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        return _normalize_quaternion(q0 + fraction * (q1 - q0))
    theta = math.acos(max(-1.0, min(1.0, dot)))
    return (math.sin((1-fraction)*theta)*q0 + math.sin(fraction*theta)*q1) / math.sin(theta)


@dataclass(frozen=True)
class RigidTransform:
    translation: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    quaternion_xyzw: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)

    @classmethod
    def from_rpy_degrees(
        cls, translation: Iterable[float], roll: float, pitch: float, yaw: float
    ) -> "RigidTransform":
        r, p, y = (math.radians(v) / 2 for v in (roll, pitch, yaw))
        cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
        q = (sr*cp*cy - cr*sp*sy, cr*sp*cy + sr*cp*sy,
             cr*cp*sy - sr*sp*cy, cr*cp*cy + sr*sp*sy)
        return cls(tuple(float(v) for v in translation), tuple(_normalize_quaternion(q)))

    @property
    def matrix(self) -> np.ndarray:
        value = np.eye(4)
        value[:3, :3] = _quaternion_matrix(self.quaternion_xyzw)
        value[:3, 3] = self.translation
        return value

    @classmethod
    def from_matrix(cls, matrix: np.ndarray) -> "RigidTransform":
        return cls(tuple(matrix[:3, 3]), tuple(_matrix_quaternion(matrix[:3, :3])))

    def inverse(self) -> "RigidTransform":
        return RigidTransform.from_matrix(np.linalg.inv(self.matrix))

    def compose(self, other: "RigidTransform") -> "RigidTransform":
        """Return self after other (matrix product self @ other)."""
        return RigidTransform.from_matrix(self.matrix @ other.matrix)

    def apply(self, points: np.ndarray) -> np.ndarray:
        values = np.asarray(points, dtype=float)
        return values @ self.matrix[:3, :3].T + self.matrix[:3, 3]


@dataclass
class ManualTransformRule:
    topic: str
    source_frame: str
    target_frame: str
    tx: float = 0.0
    ty: float = 0.0
    tz: float = 0.0
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    mode: str = "override"
    enabled: bool = True

    def transform(self) -> RigidTransform:
        return RigidTransform.from_rpy_degrees(
            (self.tx, self.ty, self.tz), self.roll, self.pitch, self.yaw
        )


@dataclass
class _Sample:
    timestamp: float
    transform: RigidTransform
    is_static: bool


class TransformGraph:
    def __init__(self):
        self._edges: Dict[Tuple[str, str], List[_Sample]] = defaultdict(list)
        self._parents: Dict[str, str] = {}

    @property
    def frames(self) -> List[str]:
        return sorted({frame for edge in self._edges for frame in edge})

    @property
    def relationships(self) -> List[Tuple[str, str, bool, int]]:
        return sorted(
            (child, parent, any(sample.is_static for sample in samples), len(samples))
            for (child, parent), samples in self._edges.items()
        )

    def add_transform(
        self, parent: str, child: str, timestamp: float, transform: RigidTransform,
        is_static: bool = False,
    ) -> None:
        parent, child = parent.strip(), child.strip()
        if not parent or not child or parent == child:
            raise ValueError("TF parent and child frames must be distinct")
        previous = self._parents.get(child)
        if previous is not None and previous != parent:
            raise ValueError(f"Frame '{child}' has multiple parents: '{previous}' and '{parent}'")
        self._parents[child] = parent
        self._edges[(child, parent)].append(_Sample(float(timestamp), transform, is_static))

    def validate(self) -> None:
        for child in self._parents:
            seen = set()
            node = child
            while node in self._parents:
                if node in seen:
                    raise ValueError(f"TF graph contains a cycle at '{node}'")
                seen.add(node)
                node = self._parents[node]
        for samples in self._edges.values():
            samples.sort(key=lambda item: item.timestamp)

    def _at(self, edge: Tuple[str, str], timestamp: float) -> RigidTransform:
        samples = self._edges[edge]
        static = [sample for sample in samples if sample.is_static]
        if static:
            return static[-1].transform
        times = [sample.timestamp for sample in samples]
        pos = bisect.bisect_left(times, timestamp)
        if pos < len(samples) and math.isclose(times[pos], timestamp, abs_tol=1e-9):
            return samples[pos].transform
        if pos == 0 or pos == len(samples):
            raise ValueError(f"No TF time coverage for {edge[0]} -> {edge[1]} at {timestamp:.6f}")
        before, after = samples[pos-1], samples[pos]
        fraction = (timestamp-before.timestamp) / (after.timestamp-before.timestamp)
        translation = tuple(
            (1-fraction)*a + fraction*b
            for a, b in zip(before.transform.translation, after.transform.translation)
        )
        quaternion = tuple(_slerp(
            np.asarray(before.transform.quaternion_xyzw),
            np.asarray(after.transform.quaternion_xyzw), fraction,
        ))
        return RigidTransform(translation, quaternion)

    def resolve(self, source: str, target: str, timestamp: float) -> RigidTransform:
        if source == target:
            return RigidTransform()
        queue = deque([(source, RigidTransform())])
        visited = {source}
        while queue:
            node, accumulated = queue.popleft()
            for child, parent in self._edges:
                if node == child:
                    neighbor = parent
                    step = self._at((child, parent), timestamp)
                elif node == parent:
                    neighbor = child
                    step = self._at((child, parent), timestamp).inverse()
                else:
                    continue
                if neighbor in visited:
                    continue
                resolved = step.compose(accumulated)
                if neighbor == target:
                    return resolved
                visited.add(neighbor)
                queue.append((neighbor, resolved))
        raise ValueError(f"No TF path from '{source}' to '{target}'")

    @classmethod
    def from_store(cls, store: CsvTopicStore) -> "TransformGraph":
        graph = cls()
        if not store.manifest:
            store.load()
        for topic, entry in store.manifest.get("topics", {}).items():
            if entry.get("schema") != "tf":
                continue
            for chunk in store.iter_topic_chunks(topic):
                for row in chunk.itertuples(index=False):
                    graph.add_transform(
                        str(row.parent_frame), str(row.child_frame), float(row.header_timestamp),
                        RigidTransform(
                            (float(row.tx), float(row.ty), float(row.tz)),
                            (float(row.qx), float(row.qy), float(row.qz), float(row.qw)),
                        ), bool(row.is_static),
                    )
        graph.validate()
        return graph


class PointCloudTransformer:
    def __init__(self, store: CsvTopicStore, graph: TransformGraph):
        self.store = store
        self.graph = graph

    def transform_topic(
        self, topic: str, target_frame: str,
        rule: Optional[ManualTransformRule] = None, chunk_size: int = 50000,
        progress: Optional[Callable[[int], None]] = None,
        cancelled: Optional[Callable[[], bool]] = None,
    ) -> Path:
        entry = self.store.manifest["topics"].get(topic)
        if not entry or entry.get("schema") != "pointcloud":
            raise ValueError(f"Topic '{topic}' is not a PointCloud2 topic")
        temp_handle = tempfile.NamedTemporaryFile(
            prefix="pointcloud-transform-", suffix=".csv", delete=False,
            dir=str(self.store.cache_dir),
        )
        temp_path = Path(temp_handle.name)
        temp_handle.close()
        first = True
        processed = 0
        try:
            for chunk in self.store.iter_topic_chunks(topic, chunk_size=chunk_size):
                if cancelled and cancelled():
                    raise RuntimeError("Point-cloud conversion cancelled")
                required = {"header_timestamp", "frame_id", "x", "y", "z"}
                if not required.issubset(chunk.columns):
                    raise ValueError(f"Point-cloud CSV lacks columns: {sorted(required - set(chunk.columns))}")
                output_parts = []
                for (timestamp, source), group in chunk.groupby(["header_timestamp", "frame_id"], sort=False):
                    source = str(source)
                    if rule and rule.enabled and rule.topic == topic:
                        if rule.source_frame and source != rule.source_frame:
                            raise ValueError(
                                f"Topic '{topic}' contains frame '{source}', expected '{rule.source_frame}'"
                            )
                        if rule.target_frame != target_frame:
                            raise ValueError("Manual rule target does not match selected target frame")
                        if rule.mode == "override":
                            transform = rule.transform()
                        elif rule.mode == "append":
                            transform = rule.transform().compose(
                                self.graph.resolve(source, target_frame, float(timestamp))
                            )
                        else:
                            raise ValueError(f"Unsupported manual rule mode: {rule.mode}")
                    else:
                        transform = self.graph.resolve(source, target_frame, float(timestamp))
                    points = group[["x", "y", "z"]].to_numpy(dtype=float)
                    converted = transform.apply(points)
                    result = group.copy()
                    result["original_frame"] = source
                    result["frame_id"] = target_frame
                    for axis, values in zip(("x", "y", "z"), converted.T):
                        result[axis] = values.astype(float)
                    output_parts.append(result)
                if output_parts:
                    output = __import__("pandas").concat(output_parts).sort_index()
                    output.to_csv(temp_path, mode="w" if first else "a", header=first, index=False,
                                  encoding="utf-8-sig" if first else "utf-8")
                    first = False
                    processed += len(output)
                    if progress:
                        progress(processed)
            if first:
                raise ValueError(f"Point-cloud topic '{topic}' contains no rows")
            metadata = {
                "target_frame": target_frame,
                "point_count": processed,
                "rule": asdict(rule) if rule else None,
                "formula": "p_target = R * p_source + t",
            }
            return self.store.register_transformed(topic, temp_path, metadata)
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise
