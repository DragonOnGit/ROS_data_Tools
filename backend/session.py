"""Application state and operations used by the HTTP layer."""

from __future__ import annotations

import json
import shutil
import tempfile
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

from bag_parser import BagParser, PoseData, TopicInfo
from coordinate_transform import ManualTransformRule, PointCloudTransformer, TransformGraph
from occupancy_grid import OccupancyGridConfig, OccupancyGridMap
from trajectory_io import adjust_pose_timestamps, load_reference_trajectory_xml

from .preview import compressed_grid, grid_metadata, pointcloud_preview, pose_series
from .settings import SettingsStore


def topic_dict(info: TopicInfo) -> Dict[str, Any]:
    value = asdict(info)
    value["duration"] = float(info.duration)
    return value


class ApplicationSession:
    def __init__(self, settings: Optional[SettingsStore] = None):
        self.settings = settings or SettingsStore()
        self.parser: Optional[BagParser] = None
        self.reference: Optional[PoseData] = None
        self.reference_raw: Optional[PoseData] = None
        self.reference_offsets = np.array([], dtype=float)
        self.reference_source: Dict[str, Any] = {}
        self.maps: Dict[str, OccupancyGridMap] = {}
        self._graph: Optional[TransformGraph] = None
        self.logs: List[Dict[str, Any]] = []

    @property
    def ready(self) -> bool:
        return self.parser is not None

    def open_bag(
        self, path: str, cache_dir: Optional[str] = None,
        force_rebuild: bool = False, progress=None, cancelled=None,
    ) -> Dict[str, Any]:
        parser = BagParser(path, cache_dir=cache_dir or self.settings.data.get("cache_dir") or None)
        parser.parse_bag(force_rebuild=force_rebuild, progress=progress, cancelled=cancelled)
        self.parser = parser
        self._graph = None
        self.reference = None
        self.reference_raw = None
        self.reference_offsets = np.array([], dtype=float)
        self.reference_source = {}
        self.log("info", f"已加载 {path}")
        return self.current_bag()

    def log(self, level: str, message: str) -> None:
        self.logs.append({"level": level, "message": str(message)})
        if len(self.logs) > 2000:
            del self.logs[:-2000]

    def current_bag(self) -> Dict[str, Any]:
        if not self.parser:
            return {"ready": False, "topics": [], "cache_dir": ""}
        return {
            "ready": True,
            "path": self.parser.bag_file_path,
            "backend": self.parser.backend,
            "cache_dir": self.parser.cache_dir,
            "cache_reused": bool(self.parser.cache_reused),
            "topics": [topic_dict(item) for item in self.parser.topics_info.values()],
        }

    def topics(self, query: str = "", page: int = 1, page_size: int = 100) -> Dict[str, Any]:
        values = list(self.parser.topics_info.values()) if self.parser else []
        query = query.strip().lower()
        if query:
            values = [item for item in values if query in " ".join(
                (item.name, item.msg_type, " ".join(item.frame_ids))).lower()]
        page = max(1, int(page)); page_size = max(1, min(1000, int(page_size)))
        start = (page - 1) * page_size
        return {"items": [topic_dict(item) for item in values[start:start + page_size]],
                "page": page, "page_size": page_size, "total": len(values)}

    def pose(self, topic: str, maximum: int = 5000) -> Dict[str, Any]:
        self._require_parser()
        value = self.parser.extract_pose_data(topic)
        if value is None:
            raise ValueError(f"Topic '{topic}' does not contain pose data")
        return pose_series(value, maximum)

    def pointcloud(self, topic: str, variant: str = "raw", maximum: int = 100000, bbox=None) -> np.ndarray:
        self._require_parser()
        return pointcloud_preview(self.parser.iter_pointcloud_arrays(topic, variant), maximum, bbox)

    def graph(self) -> Dict[str, Any]:
        self._require_parser()
        if self._graph is None:
            self._graph = TransformGraph.from_store(self.parser.store)
        self._graph.validate()
        return {"frames": self._graph.frames,
                "relationships": [
                    {"child": child, "parent": parent, "static": static, "samples": samples}
                    for child, parent, static, samples in self._graph.relationships
                ]}

    def validate_transform(self, target_frame: str, topics: List[str], rules: List[Dict[str, Any]]) -> Dict[str, Any]:
        graph = self._graph or TransformGraph.from_store(self._require_parser().store)
        graph.validate()
        rule_values = [ManualTransformRule(**rule) for rule in rules if rule.get("enabled", True)]
        diagnostics: List[str] = []
        for topic in topics:
            entry = self.parser.store.manifest["topics"].get(topic)
            if not entry or entry.get("schema") != "pointcloud":
                diagnostics.append(f"{topic}: 不是PointCloud2话题")
                continue
            matched = next((rule for rule in rule_values if rule.topic == topic), None)
            for chunk in self.parser.iter_topic_chunks(topic, usecols=["header_timestamp", "frame_id"]):
                for row in chunk.itertuples(index=False):
                    try:
                        if matched and matched.mode == "override":
                            continue
                        graph.resolve(str(row.frame_id), target_frame, float(row.header_timestamp))
                    except ValueError as exc:
                        diagnostics.append(f"{topic}: {exc}")
                        break
                if diagnostics:
                    break
        if diagnostics:
            raise ValueError("\n".join(diagnostics[:20]))
        self._graph = graph
        return self.graph()

    def transform(self, target_frame: str, topics: List[str], rules: List[Dict[str, Any]], progress=None, cancelled=None) -> List[str]:
        graph = self._graph or TransformGraph.from_store(self._require_parser().store)
        transformer = PointCloudTransformer(self.parser.store, graph)
        values = [ManualTransformRule(**rule) for rule in rules if rule.get("enabled", True)]
        outputs = []
        for index, topic in enumerate(topics, start=1):
            if cancelled and cancelled():
                raise RuntimeError("Point-cloud conversion cancelled")
            rule = next((value for value in values if value.topic == topic), None)
            outputs.append(str(transformer.transform_topic(topic, target_frame, rule=rule, cancelled=cancelled)))
            if progress:
                progress(index, len(topics), f"已转换 {topic}")
        return outputs

    def load_reference(self, source: str, topic: str = "", xml_path: str = "", offsets: Optional[List[float]] = None) -> Dict[str, Any]:
        self._require_parser()
        if source == "xml":
            data = load_reference_trajectory_xml(xml_path)
        else:
            data = self.parser.extract_pose_data(topic)
            if data is None:
                raise ValueError(f"Topic '{topic}' does not contain pose data")
        self.reference_raw = data
        self.reference_offsets = (np.asarray(offsets, dtype=float) if offsets is not None
                                  else np.zeros(len(data.timestamp), dtype=float))
        data = adjust_pose_timestamps(data, self.reference_offsets)
        self.reference = data
        starts = [item.start_time for item in self.parser.topics_info.values() if item.message_count]
        self.reference_source = {"source": source, "topic": topic, "xml_path": xml_path,
                                 "bag_start": min(starts) if starts else 0.0}
        return self.reference_payload()

    def configure_reference(self, offsets: List[float]) -> Dict[str, Any]:
        if self.reference_raw is None:
            raise RuntimeError("No reference trajectory is loaded")
        values = np.asarray(offsets, dtype=float)
        adjusted = adjust_pose_timestamps(self.reference_raw, values)
        if len(adjusted.timestamp) > 1 and np.any(np.diff(adjusted.timestamp) <= 0):
            raise ValueError("调整后的参考轨迹时间必须严格递增")
        self.reference_offsets = values
        self.reference = adjusted
        return self.reference_payload()

    def reference_payload(self) -> Dict[str, Any]:
        if self.reference is None or self.reference_raw is None:
            raise RuntimeError("No reference trajectory is loaded")
        return {"source": self.reference_source,
                "point_times": np.asarray(self.reference_raw.timestamp, dtype=float).tolist(),
                "offsets": self.reference_offsets.tolist(),
                **pose_series(self.reference)}

    def build_global(self, topic: str, config: Dict[str, Any], progress=None, cancelled=None) -> str:
        self._require_parser()
        values = dict(config); variant = values.pop("variant", "raw")
        ogm = OccupancyGridMap(OccupancyGridConfig(**values))
        factory = lambda: self.parser.iter_pointcloud_arrays(topic, variant)
        ogm.build_from_chunks(factory, sensor_positions=None)
        map_id = str(uuid.uuid4()); self.maps[map_id] = ogm
        if progress:
            progress(1, 1, "全局占据网格生成完成")
        return map_id

    def build_local(self, topic: str, center: Iterable[float], config: Dict[str, Any], progress=None, cancelled=None) -> str:
        self._require_parser()
        values = dict(config); variant = values.pop("variant", "raw")
        ogm = OccupancyGridMap(OccupancyGridConfig(**values))
        factory = lambda: self.parser.iter_pointcloud_arrays(topic, variant)
        ogm.build_local_from_chunks(factory, np.asarray(list(center), dtype=float))
        map_id = str(uuid.uuid4()); self.maps[map_id] = ogm
        if progress:
            progress(1, 1, "局部占据网格生成完成")
        return map_id

    def map_metadata(self, map_id: str) -> Dict[str, Any]:
        if map_id not in self.maps:
            raise KeyError(f"Unknown map '{map_id}'")
        return {"map_id": map_id, **grid_metadata(self.maps[map_id]),
                "statistics": self.maps[map_id].get_statistics()}

    def map_grid(self, map_id: str) -> bytes:
        if map_id not in self.maps:
            raise KeyError(f"Unknown map '{map_id}'")
        return compressed_grid(self.maps[map_id])

    def export(self, destination: str) -> Dict[str, Any]:
        parser = self._require_parser()
        if not parser.export_topics_to_csv(destination):
            raise OSError(f"Unable to export data to {destination}")
        self.log("info", f"已导出数据至 {destination}")
        return {"destination": str(Path(destination).expanduser().resolve())}

    def clear_cache(self) -> Dict[str, Any]:
        parser = self._require_parser()
        parser.store.clear()
        self.parser = None
        self._graph = None
        self.reference = None
        self.reference_raw = None
        self.maps.clear()
        self.log("info", "当前缓存已清理")
        return {"cleared": True}

    def _require_parser(self) -> BagParser:
        if not self.parser:
            raise RuntimeError("No bag is loaded")
        return self.parser
