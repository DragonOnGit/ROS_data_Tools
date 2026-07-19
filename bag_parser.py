# -*- coding: utf-8 -*-
"""ROS1 bag importer backed by per-topic CSV files.

Version 4 deliberately keeps messages off the Python heap. A bag is scanned once,
each decoded message is immediately normalized to CSV, and later reads come from
the disk-backed :class:`CsvTopicStore`.
"""

from __future__ import annotations

import base64
import json
import math
import os
import shutil
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

from csv_topic_store import CsvTopicStore


def _try_import_rosbag() -> bool:
    try:
        import rosbag  # noqa: F401
        return True
    except ImportError:
        return False


def _try_import_rosbags() -> bool:
    try:
        from rosbags.highlevel import AnyReader  # noqa: F401
        return True
    except ImportError:
        return False


AVAILABLE_BACKENDS: List[str] = []
if _try_import_rosbag():
    AVAILABLE_BACKENDS.append("rosbag")
if _try_import_rosbags():
    AVAILABLE_BACKENDS.append("rosbags")


@dataclass
class TopicInfo:
    name: str
    msg_type: str
    message_count: int = 0
    start_time: float = 0.0
    end_time: float = 0.0
    duration: float = 0.0
    frame_ids: List[str] = field(default_factory=list)
    csv_path: str = ""
    csv_row_count: int = 0
    cache_state: str = "ready"

    def __post_init__(self) -> None:
        self.duration = max(0.0, self.end_time - self.start_time)


@dataclass
class PoseData:
    timestamp: np.ndarray = field(default_factory=lambda: np.array([]))
    x: np.ndarray = field(default_factory=lambda: np.array([]))
    y: np.ndarray = field(default_factory=lambda: np.array([]))
    z: np.ndarray = field(default_factory=lambda: np.array([]))
    roll: np.ndarray = field(default_factory=lambda: np.array([]))
    pitch: np.ndarray = field(default_factory=lambda: np.array([]))
    yaw: np.ndarray = field(default_factory=lambda: np.array([]))
    quaternion_w: np.ndarray = field(default_factory=lambda: np.array([]))
    quaternion_x: np.ndarray = field(default_factory=lambda: np.array([]))
    quaternion_y: np.ndarray = field(default_factory=lambda: np.array([]))
    quaternion_z: np.ndarray = field(default_factory=lambda: np.array([]))


POSE_COLUMNS = [
    "timestamp", "header_timestamp", "frame_id", "child_frame_id",
    "x", "y", "z", "qw", "qx", "qy", "qz", "roll", "pitch", "yaw",
]
POINT_COLUMNS = [
    "timestamp", "header_timestamp", "frame_id", "message_index", "point_index",
    "x", "y", "z",
]
TF_COLUMNS = [
    "timestamp", "header_timestamp", "parent_frame", "child_frame",
    "tx", "ty", "tz", "qx", "qy", "qz", "qw", "is_static",
]
GENERIC_COLUMNS = ["timestamp", "header_timestamp", "frame_id", "data_json"]


class BagParser:
    SUPPORTED_MSG_TYPES = [
        "nav_msgs/Odometry", "geometry_msgs/PoseStamped",
        "geometry_msgs/PoseWithCovarianceStamped", "nav_msgs/Path",
        "geometry_msgs/Twist", "geometry_msgs/TwistStamped",
        "geometry_msgs/Vector3Stamped", "sensor_msgs/Imu",
        "sensor_msgs/PointCloud2", "tf2_msgs/TFMessage",
    ]

    def __init__(
        self, bag_file_path: str, backend: Optional[str] = None,
        cache_dir: Optional[str] = None,
    ):
        self.bag_file_path = str(Path(bag_file_path).expanduser().resolve())
        self.topics_info: Dict[str, TopicInfo] = {}
        self.store = CsvTopicStore(self.bag_file_path, cache_dir)
        self.cache_reused = False
        self.backend = backend or self._select_backend()
        if self.backend not in AVAILABLE_BACKENDS:
            raise ValueError(
                f"Backend '{self.backend}' is unavailable. Available: {AVAILABLE_BACKENDS or 'none'}"
            )
        self._validate_bag_file()

    @property
    def cache_dir(self) -> str:
        return str(self.store.cache_dir)

    def _select_backend(self) -> str:
        if "rosbag" in AVAILABLE_BACKENDS:
            return "rosbag"
        if "rosbags" in AVAILABLE_BACKENDS:
            return "rosbags"
        raise ValueError(
            "No ROS bag reader is installed. Configure ROS1 rosbag or install rosbags."
        )

    def _validate_bag_file(self) -> None:
        if not os.path.isfile(self.bag_file_path):
            raise FileNotFoundError(f"Bag file does not exist: {self.bag_file_path}")
        if Path(self.bag_file_path).suffix.lower() != ".bag":
            raise ValueError(f"Expected a .bag file: {self.bag_file_path}")

    def parse_bag(
        self, force_rebuild: bool = False,
        progress: Optional[Callable[[str, int, int], None]] = None,
        cancelled: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, TopicInfo]:
        if not force_rebuild and self.store.is_valid():
            self.cache_reused = True
            self._load_topic_info()
            if progress:
                progress("cache", 1, 1)
            return self.topics_info

        self.cache_reused = False
        self.store.begin(self.backend)
        try:
            if self.backend == "rosbag":
                self._parse_with_rosbag(progress, cancelled)
            else:
                self._parse_with_rosbags(progress, cancelled)
            self.store.finalize()
            self._load_topic_info()
            return self.topics_info
        except Exception:
            self.store.abort()
            raise

    def _parse_with_rosbag(self, progress, cancelled) -> None:
        import rosbag

        with rosbag.Bag(self.bag_file_path, "r") as bag:
            info = bag.get_type_and_topic_info()
            type_by_topic = {name: value.msg_type for name, value in info.topics.items()}
            total = sum(value.message_count for value in info.topics.values())
            for index, (topic, msg, stamp) in enumerate(bag.read_messages(), start=1):
                if cancelled and cancelled():
                    raise RuntimeError("Bag import cancelled")
                self._write_message(topic, type_by_topic.get(topic, type(msg).__name__), msg,
                                    float(stamp.to_sec()), index)
                if progress and (index == total or index % 100 == 0):
                    progress("import", index, total)
            self._ensure_empty_topics(type_by_topic)

    def _parse_with_rosbags(self, progress, cancelled) -> None:
        from rosbags.highlevel import AnyReader

        with AnyReader([Path(self.bag_file_path)]) as reader:
            type_by_topic = {connection.topic: connection.msgtype for connection in reader.connections}
            total = sum(connection.msgcount for connection in reader.connections)
            for index, (connection, timestamp, rawdata) in enumerate(reader.messages(), start=1):
                if cancelled and cancelled():
                    raise RuntimeError("Bag import cancelled")
                msg = reader.deserialize(rawdata, connection.msgtype)
                self._write_message(connection.topic, connection.msgtype, msg,
                                    float(timestamp) / 1e9, index)
                if progress and (index == total or index % 100 == 0):
                    progress("import", index, total)
            self._ensure_empty_topics(type_by_topic)

    @staticmethod
    def _canonical_type(msg_type: str) -> str:
        value = msg_type.replace("/msg/", "/")
        return value

    def _schema_for_type(self, msg_type: str) -> str:
        value = self._canonical_type(msg_type)
        if "PointCloud2" in value:
            return "pointcloud"
        if value in ("tf2_msgs/TFMessage", "tf/tfMessage"):
            return "tf"
        if any(token in value for token in (
            "Odometry", "Pose", "Path", "Twist", "Vector3Stamped", "Imu"
        )):
            return "pose"
        return "generic"

    def _ensure_empty_topics(self, types: Dict[str, str]) -> None:
        for topic, msg_type in types.items():
            if topic in self.store.manifest["topics"]:
                continue
            schema = self._schema_for_type(msg_type)
            fields = {"pointcloud": POINT_COLUMNS, "tf": TF_COLUMNS,
                      "pose": POSE_COLUMNS}.get(schema, GENERIC_COLUMNS)
            self.store.open_topic(topic, self._canonical_type(msg_type), schema, fields)

    def _write_message(
        self, topic: str, msg_type: str, msg: Any, timestamp: float, message_index: int
    ) -> None:
        msg_type = self._canonical_type(msg_type)
        schema = self._schema_for_type(msg_type)
        frame_id = self._frame_id(msg)
        if schema == "pointcloud":
            point_fields = [
                str(getattr(value, "name", "")) for value in getattr(msg, "fields", [])
                if str(getattr(value, "name", "")) not in POINT_COLUMNS
            ]
            writer = self.store.open_topic(
                topic, msg_type, schema, POINT_COLUMNS + point_fields
            )
            writer.writerows(self._pointcloud_rows(msg, timestamp, message_index, frame_id))
        elif schema == "tf":
            writer = self.store.open_topic(topic, msg_type, schema, TF_COLUMNS)
            writer.writerows(self._tf_rows(msg, timestamp, topic == "/tf_static"))
        elif schema == "pose":
            writer = self.store.open_topic(topic, msg_type, schema, POSE_COLUMNS)
            row = self._pose_row(msg, timestamp, frame_id)
            if row is not None:
                writer.writerow(row)
        else:
            writer = self.store.open_topic(topic, msg_type, schema, GENERIC_COLUMNS)
            flat: Dict[str, Any] = {}
            self._flatten_value(msg, "", flat)
            writer.writerow({
                "timestamp": timestamp,
                "header_timestamp": self._header_timestamp(msg, timestamp),
                "frame_id": frame_id,
                "data_json": json.dumps(flat, ensure_ascii=False, separators=(",", ":")),
            })
        self.store.record_message(topic, timestamp, frame_id)

    @staticmethod
    def _stamp_seconds(stamp: Any, default: float) -> float:
        if stamp is None:
            return default
        if hasattr(stamp, "to_sec"):
            return float(stamp.to_sec())
        sec = getattr(stamp, "secs", getattr(stamp, "sec", 0))
        nsec = getattr(stamp, "nsecs", getattr(stamp, "nanosec", 0))
        return float(sec) + float(nsec) / 1e9

    def _header_timestamp(self, msg: Any, default: float) -> float:
        return self._stamp_seconds(getattr(getattr(msg, "header", None), "stamp", None), default)

    @staticmethod
    def _frame_id(msg: Any) -> str:
        return str(getattr(getattr(msg, "header", None), "frame_id", "") or "")

    @staticmethod
    def _vector(value: Any) -> Tuple[float, float, float]:
        return (float(value.x), float(value.y), float(value.z))

    @staticmethod
    def _quaternion(value: Any) -> Tuple[float, float, float, float]:
        return (float(value.w), float(value.x), float(value.y), float(value.z))

    def _pose_row(self, msg: Any, timestamp: float, frame_id: str) -> Optional[Dict[str, Any]]:
        header_timestamp = self._header_timestamp(msg, timestamp)
        child_frame = str(getattr(msg, "child_frame_id", "") or "")
        pose = msg
        if hasattr(pose, "poses"):
            if not pose.poses:
                return None
            pose = pose.poses[-1]
        if hasattr(pose, "pose"):
            pose = pose.pose
        if hasattr(pose, "pose"):
            pose = pose.pose

        position = getattr(pose, "position", None)
        orientation = getattr(pose, "orientation", None)
        if position is not None and orientation is not None:
            x, y, z = self._vector(position)
            qw, qx, qy, qz = self._quaternion(orientation)
            roll, pitch, yaw = self._quaternion_to_euler_values(qw, qx, qy, qz)
        else:
            twist = getattr(msg, "twist", msg)
            if hasattr(twist, "twist"):
                twist = twist.twist
            if hasattr(twist, "linear") and hasattr(twist, "angular"):
                x, y, z = self._vector(twist.linear)
                roll, pitch, yaw = self._vector(twist.angular)
                qw, qx, qy, qz = 1.0, roll, pitch, yaw
            elif hasattr(msg, "vector"):
                x, y, z = self._vector(msg.vector)
                qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
                roll = pitch = yaw = 0.0
            elif hasattr(msg, "orientation"):
                x = y = z = 0.0
                qw, qx, qy, qz = self._quaternion(msg.orientation)
                roll, pitch, yaw = self._quaternion_to_euler_values(qw, qx, qy, qz)
            else:
                return None
        return dict(zip(POSE_COLUMNS, [
            timestamp, header_timestamp, frame_id, child_frame,
            x, y, z, qw, qx, qy, qz, roll, pitch, yaw,
        ]))

    def _tf_rows(self, msg: Any, timestamp: float, is_static: bool) -> Iterator[Dict[str, Any]]:
        for transform_stamped in getattr(msg, "transforms", []):
            transform = transform_stamped.transform
            tx, ty, tz = self._vector(transform.translation)
            qw, qx, qy, qz = self._quaternion(transform.rotation)
            yield dict(zip(TF_COLUMNS, [
                timestamp, self._header_timestamp(transform_stamped, timestamp),
                self._frame_id(transform_stamped), str(transform_stamped.child_frame_id),
                tx, ty, tz, qx, qy, qz, qw, bool(is_static),
            ]))

    def _pointcloud_rows(
        self, msg: Any, timestamp: float, message_index: int, frame_id: str
    ) -> Iterator[Dict[str, Any]]:
        fields = list(getattr(msg, "fields", []))
        by_name = {str(field.name): field for field in fields}
        if not {"x", "y", "z"}.issubset(by_name):
            return
        raw = getattr(msg, "data", b"")
        raw_bytes = raw.tobytes() if hasattr(raw, "tobytes") else bytes(raw)
        point_step = int(getattr(msg, "point_step", 0))
        row_step = int(getattr(msg, "row_step", 0))
        width = int(getattr(msg, "width", 0))
        height = int(getattr(msg, "height", 0))
        if point_step <= 0 or width <= 0 or height <= 0:
            return
        row_step = row_step or width * point_step
        endian = ">" if bool(getattr(msg, "is_bigendian", False)) else "<"
        formats = {1: "b", 2: "B", 3: "h", 4: "H", 5: "i", 6: "I", 7: "f", 8: "d"}
        header_timestamp = self._header_timestamp(msg, timestamp)
        point_index = 0
        for row in range(height):
            for col in range(width):
                base = row * row_step + col * point_step
                values: Dict[str, Any] = {}
                valid = True
                for field in fields:
                    fmt = formats.get(int(field.datatype))
                    if not fmt:
                        continue
                    count = max(1, int(getattr(field, "count", 1)))
                    try:
                        unpacked = struct.unpack_from(
                            endian + fmt * count, raw_bytes, base + int(field.offset)
                        )
                    except (struct.error, ValueError):
                        valid = False
                        break
                    values[str(field.name)] = unpacked[0] if count == 1 else json.dumps(unpacked)
                if valid:
                    try:
                        xyz = [float(values[name]) for name in ("x", "y", "z")]
                    except (KeyError, TypeError, ValueError):
                        valid = False
                    if valid and all(math.isfinite(value) for value in xyz):
                        yield {
                            "timestamp": timestamp, "header_timestamp": header_timestamp,
                            "frame_id": frame_id, "message_index": message_index,
                            "point_index": point_index, **values,
                        }
                point_index += 1

    def _flatten_value(self, value: Any, prefix: str, output: Dict[str, Any]) -> None:
        key = prefix or "value"
        if value is None or isinstance(value, (str, int, float, bool)):
            output[key] = value
        elif isinstance(value, (bytes, bytearray, memoryview)):
            output[key] = {"base64": base64.b64encode(bytes(value)).decode("ascii")}
        elif isinstance(value, np.ndarray):
            output[key] = value.tolist()
        elif isinstance(value, (list, tuple)):
            output[key] = [self._json_value(item) for item in value]
        else:
            names = getattr(value, "__slots__", None)
            if names is None and hasattr(value, "__dict__"):
                names = value.__dict__.keys()
            if names:
                for name in names:
                    child = str(name).lstrip("_")
                    self._flatten_value(getattr(value, name, None), f"{prefix}.{child}".strip("."), output)
            else:
                output[key] = str(value)

    def _json_value(self, value: Any) -> Any:
        flat: Dict[str, Any] = {}
        self._flatten_value(value, "", flat)
        return flat.get("value", flat)

    def _load_topic_info(self) -> None:
        manifest = self.store.load()
        self.topics_info.clear()
        for topic, entry in manifest["topics"].items():
            start = float(entry.get("start_time") or 0.0)
            end = float(entry.get("end_time") or start)
            self.topics_info[topic] = TopicInfo(
                name=topic, msg_type=entry.get("msg_type", ""),
                message_count=int(entry.get("message_count", 0)),
                start_time=start, end_time=end,
                frame_ids=list(entry.get("frame_ids", [])),
                csv_path=str(self.store.cache_dir / entry["raw_csv"]),
                csv_row_count=int(entry.get("csv_row_count", 0)),
                cache_state="reused" if self.cache_reused else "ready",
            )

    def get_all_topics(self) -> List[TopicInfo]:
        return list(self.topics_info.values())

    def get_topic_names(self) -> List[str]:
        return list(self.topics_info)

    def get_topic_info(self, topic_name: str) -> Optional[TopicInfo]:
        return self.topics_info.get(topic_name)

    def is_topic_supported(self, topic_name: str) -> bool:
        info = self.topics_info.get(topic_name)
        return bool(info and (
            self._canonical_type(info.msg_type) in self.SUPPORTED_MSG_TYPES
            or "PointCloud2" in info.msg_type
        ))

    def iter_topic_chunks(
        self, topic_name: str, variant: str = "raw", chunk_size: int = 50000,
        usecols: Optional[List[str]] = None,
    ) -> Iterator[pd.DataFrame]:
        return self.store.iter_topic_chunks(topic_name, variant, chunk_size, usecols)

    def extract_pose_data(self, topic_name: str) -> Optional[PoseData]:
        info = self.topics_info.get(topic_name)
        if info is None or self.store.manifest["topics"][topic_name]["schema"] != "pose":
            return None
        columns = ["timestamp", "x", "y", "z", "roll", "pitch", "yaw",
                   "qw", "qx", "qy", "qz"]
        parts = {column: [] for column in columns}
        for chunk in self.iter_topic_chunks(topic_name, usecols=columns):
            for column in columns:
                parts[column].append(chunk[column].to_numpy(dtype=float))
        if not parts["timestamp"]:
            return None
        values = {key: np.concatenate(items) for key, items in parts.items()}
        return PoseData(
            timestamp=values["timestamp"], x=values["x"], y=values["y"], z=values["z"],
            roll=values["roll"], pitch=values["pitch"], yaw=values["yaw"],
            quaternion_w=values["qw"], quaternion_x=values["qx"],
            quaternion_y=values["qy"], quaternion_z=values["qz"],
        )

    def iter_pointcloud_arrays(
        self, topic_name: str, variant: str = "raw", chunk_size: int = 50000
    ) -> Iterator[np.ndarray]:
        for chunk in self.iter_topic_chunks(
            topic_name, variant, chunk_size, usecols=["x", "y", "z"]
        ):
            yield chunk[["x", "y", "z"]].to_numpy(dtype=np.float32)

    def extract_pointcloud2_data(
        self, topic_name: str, variant: str = "raw"
    ) -> Optional[np.ndarray]:
        parts = list(self.iter_pointcloud_arrays(topic_name, variant))
        return np.concatenate(parts, axis=0) if parts else None

    @staticmethod
    def _quaternion_to_euler_values(w: float, x: float, y: float, z: float):
        roll = math.atan2(2*(w*x+y*z), 1-2*(x*x+y*y))
        pitch = math.asin(max(-1.0, min(1.0, 2*(w*y-z*x))))
        yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
        return roll, pitch, yaw

    @staticmethod
    def _quaternion_to_euler(w, x, y, z):
        sinr = 2 * (w*x + y*z)
        cosr = 1 - 2 * (x*x + y*y)
        sinp = np.clip(2 * (w*y - z*x), -1.0, 1.0)
        siny = 2 * (w*z + x*y)
        cosy = 1 - 2 * (y*y + z*z)
        return np.arctan2(sinr, cosr), np.arcsin(sinp), np.arctan2(siny, cosy)

    def export_topics_to_csv(self, output_dir: str = "./exported_data") -> bool:
        try:
            destination = Path(output_dir)
            destination.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.store.cache_dir / "topics_summary.csv", destination)
            for topic, entry in self.store.manifest["topics"].items():
                shutil.copy2(self.store.cache_dir / entry["raw_csv"], destination / Path(entry["raw_csv"]).name)
                if entry.get("transformed_csv"):
                    source = self.store.cache_dir / entry["transformed_csv"]
                    shutil.copy2(source, destination / f"transformed_{source.name}")
            return True
        except OSError as exc:
            print(f"CSV export failed: {exc}")
            return False

    def get_statistics_report(self) -> str:
        lines = [
            "=" * 72, "ROS Bag CSV analysis report", "=" * 72,
            f"Bag: {self.bag_file_path}", f"Backend: {self.backend}",
            f"Cache: {self.cache_dir}", f"Cache reused: {self.cache_reused}",
            f"Topics: {len(self.topics_info)}", "",
        ]
        for topic, info in sorted(self.topics_info.items()):
            frames = ", ".join(info.frame_ids) or "(none)"
            lines.extend([
                f"{topic} [{info.msg_type}]", f"  messages: {info.message_count}",
                f"  CSV rows: {info.csv_row_count}", f"  frames: {frames}",
                f"  time: {info.start_time:.6f} - {info.end_time:.6f}", "",
            ])
        return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description="Import a ROS1 bag into a CSV cache")
    cli.add_argument("bag")
    cli.add_argument("--cache-dir")
    cli.add_argument("--force", action="store_true")
    args = cli.parse_args()
    parser = BagParser(args.bag, cache_dir=args.cache_dir)
    parser.parse_bag(force_rebuild=args.force)
    print(parser.get_statistics_report())
