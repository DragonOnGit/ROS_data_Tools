# -*- coding: utf-8 -*-
"""Readers for the user-supplied reference trajectory XML format."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

import numpy as np

from bag_parser import PoseData


class TrajectoryXmlError(ValueError):
    """Raised when a reference trajectory XML file is invalid."""


def load_reference_trajectory_xml(path: str) -> PoseData:
    """Load ``<trajectory><point ... /></trajectory>`` into ``PoseData``.

    Each point supplies ``t`` in seconds relative to the bag start. XML
    trajectories have no frame metadata, so the caller supplies the inherited
    frame through the same alignment used for the actual trajectory.
    """
    source = Path(path).expanduser()
    if not source.is_file():
        raise TrajectoryXmlError(f"参考轨迹XML不存在: {source}")
    try:
        root = ET.parse(source).getroot()
    except (ET.ParseError, OSError) as exc:
        raise TrajectoryXmlError(f"无法解析参考轨迹XML: {exc}") from exc
    if root.tag != "trajectory":
        raise TrajectoryXmlError("XML根节点必须为 <trajectory>")

    required = ("t", "x", "y", "z", "qx", "qy", "qz", "qw")
    values = {name: [] for name in required}
    for index, point in enumerate(root.findall("point"), start=1):
        missing = [name for name in required if point.get(name) is None]
        if missing:
            raise TrajectoryXmlError(
                f"第 {index} 个 point 缺少属性: {', '.join(missing)}")
        parsed = {}
        for name in required:
            try:
                value = float(point.get(name))
            except (TypeError, ValueError) as exc:
                raise TrajectoryXmlError(
                    f"第 {index} 个 point 的 {name} 不是有效数字") from exc
            if not math.isfinite(value):
                raise TrajectoryXmlError(
                    f"第 {index} 个 point 的 {name} 必须为有限数值")
            parsed[name] = value
        if parsed["t"] < 0:
            raise TrajectoryXmlError(f"第 {index} 个 point 的 t 不能小于零")
        if values["t"] and parsed["t"] <= values["t"][-1]:
            raise TrajectoryXmlError("point 的 t 必须按文件顺序严格递增")
        quaternion = np.array(
            [parsed["qx"], parsed["qy"], parsed["qz"], parsed["qw"]],
            dtype=float)
        norm = float(np.linalg.norm(quaternion))
        if norm <= 1e-12:
            raise TrajectoryXmlError(f"第 {index} 个 point 的四元数长度为零")
        quaternion /= norm
        parsed["qx"], parsed["qy"], parsed["qz"], parsed["qw"] = quaternion
        for name in required:
            values[name].append(parsed[name])

    if not values["x"]:
        raise TrajectoryXmlError("参考轨迹XML中没有 <point> 数据")

    qx = np.asarray(values["qx"], dtype=float)
    qy = np.asarray(values["qy"], dtype=float)
    qz = np.asarray(values["qz"], dtype=float)
    qw = np.asarray(values["qw"], dtype=float)
    roll, pitch, yaw = _quaternion_to_euler(qw, qx, qy, qz)
    count = len(values["x"])
    return PoseData(
        timestamp=np.asarray(values["t"], dtype=float),
        x=np.asarray(values["x"], dtype=float),
        y=np.asarray(values["y"], dtype=float),
        z=np.asarray(values["z"], dtype=float),
        roll=roll, pitch=pitch, yaw=yaw,
        quaternion_w=qw, quaternion_x=qx,
        quaternion_y=qy, quaternion_z=qz,
    )


def _quaternion_to_euler(qw, qx, qy, qz):
    sinr = 2.0 * (qw * qx + qy * qz)
    cosr = 1.0 - 2.0 * (qx * qx + qy * qy)
    sinp = np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0)
    siny = 2.0 * (qw * qz + qx * qy)
    cosy = 1.0 - 2.0 * (qy * qy + qz * qz)
    return np.arctan2(sinr, cosr), np.arcsin(sinp), np.arctan2(siny, cosy)


def interpolate_pose_position(data: PoseData, query_time: float) -> Optional[np.ndarray]:
    """Linearly interpolate XYZ at ``query_time`` without extrapolation."""
    if data is None or not math.isfinite(query_time):
        return None
    timestamp = np.asarray(data.timestamp, dtype=float)
    x = np.asarray(data.x, dtype=float)
    y = np.asarray(data.y, dtype=float)
    z = np.asarray(data.z, dtype=float)
    count = min(len(timestamp), len(x), len(y), len(z))
    if count == 0:
        return None
    timestamp, x, y, z = timestamp[:count], x[:count], y[:count], z[:count]
    valid = np.isfinite(timestamp) & np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if not np.any(valid):
        return None
    timestamp, x, y, z = timestamp[valid], x[valid], y[valid], z[valid]
    order = np.argsort(timestamp, kind="stable")
    timestamp, x, y, z = timestamp[order], x[order], y[order], z[order]
    timestamp, unique_indices = np.unique(timestamp, return_index=True)
    x, y, z = x[unique_indices], y[unique_indices], z[unique_indices]
    if query_time < timestamp[0] or query_time > timestamp[-1]:
        return None
    if len(timestamp) == 1:
        return np.array([x[0], y[0], z[0]], dtype=float)
    return np.array([
        np.interp(query_time, timestamp, x),
        np.interp(query_time, timestamp, y),
        np.interp(query_time, timestamp, z),
    ], dtype=float)


def adjust_pose_timestamps(
    data: PoseData, offsets: np.ndarray, bag_start: float = 0.0,
    relative_to_bag: bool = False,
) -> PoseData:
    """Return a PoseData view with per-point time adjustments applied."""
    timestamps = np.asarray(data.timestamp, dtype=float)
    adjustments = np.asarray(offsets, dtype=float)
    if len(adjustments) != len(timestamps):
        raise ValueError("时间微调数量必须与参考轨迹点数一致")
    if not np.all(np.isfinite(adjustments)):
        raise ValueError("时间微调必须为有限数值")
    adjusted = timestamps + adjustments
    if relative_to_bag:
        adjusted = adjusted + float(bag_start)
    return PoseData(
        timestamp=adjusted,
        x=np.asarray(data.x), y=np.asarray(data.y), z=np.asarray(data.z),
        roll=np.asarray(data.roll), pitch=np.asarray(data.pitch), yaw=np.asarray(data.yaw),
        quaternion_w=np.asarray(data.quaternion_w),
        quaternion_x=np.asarray(data.quaternion_x),
        quaternion_y=np.asarray(data.quaternion_y),
        quaternion_z=np.asarray(data.quaternion_z),
    )
