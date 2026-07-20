# -*- coding: utf-8 -*-
import tempfile
import unittest
from pathlib import Path

import numpy as np

from trajectory_io import (
    TrajectoryXmlError, adjust_pose_timestamps, interpolate_pose_position,
    load_reference_trajectory_xml,
)


class TestReferenceTrajectoryXml(unittest.TestCase):
    def _write(self, text):
        directory = tempfile.TemporaryDirectory()
        path = Path(directory.name) / "trajectory.xml"
        path.write_text(text, encoding="utf-8")
        self.addCleanup(directory.cleanup)
        return path

    def test_loads_points_in_order_and_normalizes_quaternion(self):
        path = self._write("""<?xml version="1.0"?>
<trajectory>
  <point t="0" x="0" y="1" z="2" qx="0" qy="0" qz="0" qw="2" />
  <point t="1.5" x="3" y="4" z="5" qx="0" qy="0" qz="1" qw="1" />
</trajectory>""")
        data = load_reference_trajectory_xml(str(path))
        np.testing.assert_allclose(data.timestamp, [0, 1.5])
        np.testing.assert_allclose(data.x, [0, 3])
        np.testing.assert_allclose(data.y, [1, 4])
        np.testing.assert_allclose(data.z, [2, 5])
        norms = np.sqrt(data.quaternion_w ** 2 + data.quaternion_x ** 2 +
                        data.quaternion_y ** 2 + data.quaternion_z ** 2)
        np.testing.assert_allclose(norms, [1, 1])

    def test_uses_explicit_point_times(self):
        path = self._write("""<trajectory>
  <point t="0" x="0" y="0" z="0" qx="0" qy="0" qz="0" qw="1" />
  <point t="0.25" x="1" y="2" z="3" qx="0" qy="0" qz="0" qw="1" />
</trajectory>""")
        data = load_reference_trajectory_xml(str(path))
        np.testing.assert_allclose(data.timestamp, [0.0, 0.25])

    def test_rejects_missing_time(self):
        path = self._write(
            '<trajectory><point x="0" y="0" z="0" qx="0" qy="0" qz="0" qw="1" /></trajectory>')
        with self.assertRaisesRegex(TrajectoryXmlError, "缺少属性.*t"):
            load_reference_trajectory_xml(str(path))

    def test_rejects_invalid_or_nonmonotonic_time(self):
        for body, message in (
            ('<point t="-1" x="0" y="0" z="0" qx="0" qy="0" qz="0" qw="1" />', "不能小于零"),
            ('<point t="nan" x="0" y="0" z="0" qx="0" qy="0" qz="0" qw="1" />', "有限数值"),
        ):
            with self.subTest(body=body):
                with self.assertRaisesRegex(TrajectoryXmlError, message):
                    load_reference_trajectory_xml(str(self._write(f"<trajectory>{body}</trajectory>")))
        path = self._write(
            '<trajectory><point t="1" x="0" y="0" z="0" qx="0" qy="0" qz="0" qw="1" />'
            '<point t="1" x="0" y="0" z="0" qx="0" qy="0" qz="0" qw="1" /></trajectory>')
        with self.assertRaisesRegex(TrajectoryXmlError, "严格递增"):
            load_reference_trajectory_xml(str(path))

    def test_rejects_wrong_root(self):
        with self.assertRaisesRegex(TrajectoryXmlError, "根节点"):
            load_reference_trajectory_xml(str(self._write("<path />")))

    def test_rejects_missing_attribute(self):
        path = self._write('<trajectory><point x="0" y="0" z="0" qx="0" qy="0" qz="0" /></trajectory>')
        with self.assertRaisesRegex(TrajectoryXmlError, "缺少属性"):
            load_reference_trajectory_xml(str(path))

    def test_rejects_nonfinite_value(self):
        path = self._write('<trajectory><point t="0" x="nan" y="0" z="0" qx="0" qy="0" qz="0" qw="1" /></trajectory>')
        with self.assertRaisesRegex(TrajectoryXmlError, "有限数值"):
            load_reference_trajectory_xml(str(path))

    def test_rejects_zero_quaternion(self):
        path = self._write('<trajectory><point t="0" x="0" y="0" z="0" qx="0" qy="0" qz="0" qw="0" /></trajectory>')
        with self.assertRaisesRegex(TrajectoryXmlError, "四元数长度为零"):
            load_reference_trajectory_xml(str(path))

    def test_rejects_empty_trajectory(self):
        with self.assertRaisesRegex(TrajectoryXmlError, "没有"):
            load_reference_trajectory_xml(str(self._write("<trajectory />")))

    def test_rejects_malformed_xml(self):
        with self.assertRaisesRegex(TrajectoryXmlError, "无法解析"):
            load_reference_trajectory_xml(str(self._write("<trajectory>")))


class TestPosePositionInterpolation(unittest.TestCase):
    def test_interpolates_xyz_and_includes_endpoints(self):
        from bag_parser import PoseData
        data = PoseData(
            timestamp=np.array([10.0, 12.0]),
            x=np.array([0.0, 4.0]), y=np.array([2.0, 6.0]),
            z=np.array([1.0, 3.0]))
        np.testing.assert_allclose(interpolate_pose_position(data, 10.0), [0, 2, 1])
        np.testing.assert_allclose(interpolate_pose_position(data, 11.0), [2, 4, 2])
        np.testing.assert_allclose(interpolate_pose_position(data, 12.0), [4, 6, 3])

    def test_does_not_extrapolate(self):
        from bag_parser import PoseData
        data = PoseData(timestamp=np.array([1.0, 2.0]),
                        x=np.array([0.0, 1.0]), y=np.zeros(2), z=np.zeros(2))
        self.assertIsNone(interpolate_pose_position(data, 0.9))
        self.assertIsNone(interpolate_pose_position(data, 2.1))

    def test_applies_per_point_offsets_and_bag_start(self):
        from bag_parser import PoseData
        data = PoseData(timestamp=np.array([0.0, 2.0]),
                        x=np.array([1.0, 2.0]), y=np.zeros(2), z=np.zeros(2))
        adjusted = adjust_pose_timestamps(
            data, np.array([0.1, -0.2]), bag_start=100.0,
            relative_to_bag=True)
        np.testing.assert_allclose(adjusted.timestamp, [100.1, 101.8])
        np.testing.assert_allclose(adjusted.x, data.x)
