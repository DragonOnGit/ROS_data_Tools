# -*- coding: utf-8 -*-
import tempfile
import unittest
from pathlib import Path

import numpy as np

from trajectory_io import TrajectoryXmlError, load_reference_trajectory_xml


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
  <point x="0" y="1" z="2" qx="0" qy="0" qz="0" qw="2" />
  <point x="3" y="4" z="5" qx="0" qy="0" qz="1" qw="1" />
</trajectory>""")
        data = load_reference_trajectory_xml(str(path))
        np.testing.assert_allclose(data.timestamp, [0, 1])
        np.testing.assert_allclose(data.x, [0, 3])
        np.testing.assert_allclose(data.y, [1, 4])
        np.testing.assert_allclose(data.z, [2, 5])
        norms = np.sqrt(data.quaternion_w ** 2 + data.quaternion_x ** 2 +
                        data.quaternion_y ** 2 + data.quaternion_z ** 2)
        np.testing.assert_allclose(norms, [1, 1])

    def test_rejects_wrong_root(self):
        with self.assertRaisesRegex(TrajectoryXmlError, "根节点"):
            load_reference_trajectory_xml(str(self._write("<path />")))

    def test_rejects_missing_attribute(self):
        path = self._write('<trajectory><point x="0" y="0" z="0" qx="0" qy="0" qz="0" /></trajectory>')
        with self.assertRaisesRegex(TrajectoryXmlError, "缺少属性"):
            load_reference_trajectory_xml(str(path))

    def test_rejects_nonfinite_value(self):
        path = self._write('<trajectory><point x="nan" y="0" z="0" qx="0" qy="0" qz="0" qw="1" /></trajectory>')
        with self.assertRaisesRegex(TrajectoryXmlError, "有限数值"):
            load_reference_trajectory_xml(str(path))

    def test_rejects_zero_quaternion(self):
        path = self._write('<trajectory><point x="0" y="0" z="0" qx="0" qy="0" qz="0" qw="0" /></trajectory>')
        with self.assertRaisesRegex(TrajectoryXmlError, "四元数长度为零"):
            load_reference_trajectory_xml(str(path))

    def test_rejects_empty_trajectory(self):
        with self.assertRaisesRegex(TrajectoryXmlError, "没有"):
            load_reference_trajectory_xml(str(self._write("<trajectory />")))

    def test_rejects_malformed_xml(self):
        with self.assertRaisesRegex(TrajectoryXmlError, "无法解析"):
            load_reference_trajectory_xml(str(self._write("<trajectory>")))
