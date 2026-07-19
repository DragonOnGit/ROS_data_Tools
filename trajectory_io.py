# -*- coding: utf-8 -*-
"""Readers for the user-supplied reference trajectory XML format."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from bag_parser import PoseData


class TrajectoryXmlError(ValueError):
    """Raised when a reference trajectory XML file is invalid."""


def load_reference_trajectory_xml(path: str) -> PoseData:
    """Load ``<trajectory><point ... /></trajectory>`` into ``PoseData``.

    XML trajectories have no timestamp or frame metadata. Their point order is
    represented by synthetic timestamps; the caller supplies the inherited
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

    required = ("x", "y", "z", "qx", "qy", "qz", "qw")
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
        timestamp=np.arange(count, dtype=float),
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
