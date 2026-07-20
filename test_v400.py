# -*- coding: utf-8 -*-
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from bag_parser import BagParser, POINT_COLUMNS, PoseData
from coordinate_transform import (
    ManualTransformRule, PointCloudTransformer, RigidTransform, TransformGraph,
)
from csv_topic_store import CsvTopicStore
from octree_map import OctreeConfig, OctreeMap
from occupancy_grid import CoordinateTransformer, OccupancyGridConfig, OccupancyGridMap


class TestCsvTopicStore(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.bag = self.root / "sample.bag"
        self.bag.write_bytes(b"bag-data")

    def tearDown(self):
        self.temp.cleanup()

    def _build_store(self):
        store = CsvTopicStore(str(self.bag), str(self.root / "cache"))
        store.begin("fake")
        writer = store.open_topic(
            "/robot/cloud", "sensor_msgs/PointCloud2", "pointcloud", POINT_COLUMNS
        )
        for index in range(5):
            writer.writerow({
                "timestamp": 1.0, "header_timestamp": 1.0, "frame_id": "sensor",
                "message_index": 1, "point_index": index,
                "x": index, "y": index + 1, "z": index + 2,
            })
        store.record_message("/robot/cloud", 1.0, "sensor")
        store.finalize()
        return store

    def test_cache_manifest_and_chunked_read(self):
        store = self._build_store()
        self.assertTrue(store.is_valid())
        chunks = list(store.iter_topic_chunks("/robot/cloud", chunk_size=2))
        self.assertEqual([len(chunk) for chunk in chunks], [2, 2, 1])
        self.assertEqual(store.manifest["topics"]["/robot/cloud"]["message_count"], 1)
        self.assertEqual(store.manifest["topics"]["/robot/cloud"]["csv_row_count"], 5)

    def test_fingerprint_changes_with_bag(self):
        first = CsvTopicStore(str(self.bag), str(self.root / "cache")).fingerprint
        self.bag.write_bytes(b"changed-bag-data")
        second = CsvTopicStore(str(self.bag), str(self.root / "cache")).fingerprint
        self.assertNotEqual(first, second)

    def test_abort_removes_partial_directory(self):
        store = CsvTopicStore(str(self.bag), str(self.root / "cache"))
        store.begin("fake")
        work = store._work_dir
        store.abort()
        self.assertFalse(work.exists())


class TestRigidTransform(unittest.TestCase):
    def test_translation_and_yaw(self):
        transform = RigidTransform.from_rpy_degrees((1, 2, 3), 0, 0, 90)
        result = transform.apply(np.array([[1.0, 0.0, 0.0]]))[0]
        np.testing.assert_allclose(result, [1, 3, 3], atol=1e-7)

    def test_inverse_round_trip(self):
        transform = RigidTransform.from_rpy_degrees((2, -1, 0.5), 15, -20, 45)
        points = np.array([[1.0, 2.0, 3.0], [-2.0, 0.0, 4.0]])
        np.testing.assert_allclose(
            transform.inverse().apply(transform.apply(points)), points, atol=1e-7
        )

    def test_composition_order(self):
        first = RigidTransform.from_rpy_degrees((1, 0, 0), 0, 0, 0)
        second = RigidTransform.from_rpy_degrees((0, 2, 0), 0, 0, 0)
        combined = second.compose(first)
        np.testing.assert_allclose(combined.apply([[0, 0, 0]])[0], [1, 2, 0])


class TestTransformGraph(unittest.TestCase):
    def test_dynamic_interpolation_and_chain(self):
        graph = TransformGraph()
        graph.add_transform("map", "base", 0, RigidTransform((0, 0, 0)), False)
        graph.add_transform("map", "base", 10, RigidTransform((10, 0, 0)), False)
        graph.add_transform("base", "sensor", 0, RigidTransform((0, 1, 0)), True)
        graph.validate()
        result = graph.resolve("sensor", "map", 5).apply([[0, 0, 0]])[0]
        np.testing.assert_allclose(result, [5, 1, 0], atol=1e-7)

    def test_no_extrapolation(self):
        graph = TransformGraph()
        graph.add_transform("map", "base", 2, RigidTransform(), False)
        graph.add_transform("map", "base", 3, RigidTransform(), False)
        graph.validate()
        with self.assertRaisesRegex(ValueError, "time coverage"):
            graph.resolve("base", "map", 1)

    def test_multiple_parent_rejected(self):
        graph = TransformGraph()
        graph.add_transform("map", "sensor", 0, RigidTransform(), True)
        with self.assertRaisesRegex(ValueError, "multiple parents"):
            graph.add_transform("odom", "sensor", 0, RigidTransform(), True)


class TestPointCloudTransformer(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        bag = root / "sample.bag"
        bag.write_bytes(b"bag")
        self.store = CsvTopicStore(str(bag), str(root / "cache"))
        self.store.begin("fake")
        writer = self.store.open_topic(
            "/cloud", "sensor_msgs/PointCloud2", "pointcloud", POINT_COLUMNS
        )
        for index, point in enumerate(((0, 0, 0), (1, 0, 0))):
            writer.writerow({
                "timestamp": 1, "header_timestamp": 1, "frame_id": "sensor",
                "message_index": 1, "point_index": index,
                "x": point[0], "y": point[1], "z": point[2],
            })
        self.store.record_message("/cloud", 1, "sensor")
        self.store.finalize()

    def tearDown(self):
        self.temp.cleanup()

    def test_manual_override_preserves_raw(self):
        graph = TransformGraph()
        rule = ManualTransformRule(
            topic="/cloud", source_frame="sensor", target_frame="map",
            tx=1, ty=2, tz=3, yaw=90, mode="override",
        )
        path = PointCloudTransformer(self.store, graph).transform_topic(
            "/cloud", "map", rule, chunk_size=1
        )
        transformed = list(self.store.iter_topic_chunks("/cloud", "transformed"))[0]
        raw = list(self.store.iter_topic_chunks("/cloud", "raw"))[0]
        np.testing.assert_allclose(transformed[["x", "y", "z"]], [[1, 2, 3], [1, 3, 3]])
        np.testing.assert_allclose(raw[["x", "y", "z"]], [[0, 0, 0], [1, 0, 0]])
        self.assertEqual(set(transformed.frame_id), {"map"})
        self.assertTrue(path.is_file())

    def test_missing_tf_does_not_register_output(self):
        with self.assertRaisesRegex(ValueError, "No TF path"):
            PointCloudTransformer(self.store, TransformGraph()).transform_topic(
                "/cloud", "map"
            )
        self.assertIsNone(self.store.manifest["topics"]["/cloud"]["transformed_csv"])


class TestPointCloudDecoding(unittest.TestCase):
    def test_little_endian_fields_and_invalid_point(self):
        fields = [
            SimpleNamespace(name="x", offset=0, datatype=7, count=1),
            SimpleNamespace(name="y", offset=4, datatype=7, count=1),
            SimpleNamespace(name="z", offset=8, datatype=7, count=1),
            SimpleNamespace(name="intensity", offset=12, datatype=4, count=1),
        ]
        raw = struct.pack("<fffHxxfffHxx", 1, 2, 3, 7, float("nan"), 5, 6, 8)
        msg = SimpleNamespace(
            fields=fields, data=raw, point_step=16, row_step=32, width=2, height=1,
            is_bigendian=False,
            header=SimpleNamespace(frame_id="lidar", stamp=None),
        )
        parser = BagParser.__new__(BagParser)
        rows = list(parser._pointcloud_rows(msg, 10.0, 3, "lidar"))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["intensity"], 7)
        self.assertEqual(rows[0]["point_index"], 0)


class TestRosbagsIntegration(unittest.TestCase):
    def test_real_ros1_bag_import_and_cache_reuse(self):
        try:
            from rosbags.rosbag1 import Writer
            from rosbags.typesys import Stores, get_typestore, get_types_from_msg
        except ImportError:
            self.skipTest("rosbags is not installed")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bag = root / "real.bag"
            typestore = get_typestore(Stores.ROS1_NOETIC)
            typestore.register(get_types_from_msg(
                "geometry_msgs/TransformStamped[] transforms\n",
                "tf2_msgs/msg/TFMessage",
            ))
            message_type = "std_msgs/msg/String"
            message_class = typestore.types[message_type]
            point_type = "sensor_msgs/msg/PointCloud2"
            point_class = typestore.types[point_type]
            field_class = typestore.types["sensor_msgs/msg/PointField"]
            header_class = typestore.types["std_msgs/msg/Header"]
            time_class = typestore.types["builtin_interfaces/msg/Time"]
            point3_class = typestore.types["geometry_msgs/msg/Point"]
            vector_class = typestore.types["geometry_msgs/msg/Vector3"]
            quaternion_class = typestore.types["geometry_msgs/msg/Quaternion"]
            pose_class = typestore.types["geometry_msgs/msg/Pose"]
            pose_stamped_class = typestore.types["geometry_msgs/msg/PoseStamped"]
            transform_class = typestore.types["geometry_msgs/msg/Transform"]
            transform_stamped_class = typestore.types["geometry_msgs/msg/TransformStamped"]
            tf_class = typestore.types["tf2_msgs/msg/TFMessage"]
            with Writer(bag) as writer:
                connection = writer.add_connection(
                    "/chatter", message_type, typestore=typestore
                )
                point_connection = writer.add_connection(
                    "/points", point_type, typestore=typestore
                )
                pose_type = "geometry_msgs/msg/PoseStamped"
                pose_connection = writer.add_connection("/pose", pose_type, typestore=typestore)
                tf_type = "tf2_msgs/msg/TFMessage"
                tf_connection = writer.add_connection("/tf", tf_type, typestore=typestore)
                for index, text in enumerate(("one", "two"), start=1):
                    message = message_class(data=text)
                    writer.write(
                        connection, index * 1_000_000_000,
                        typestore.serialize_ros1(message, message_type),
                    )
                fields = [
                    field_class(name=name, offset=offset, datatype=7, count=1)
                    for name, offset in (("x", 0), ("y", 4), ("z", 8))
                ]
                point_message = point_class(
                    header=header_class(seq=1, stamp=time_class(sec=2, nanosec=0), frame_id="lidar"),
                    height=1, width=2, fields=fields, is_bigendian=False,
                    point_step=12, row_step=24,
                    data=np.frombuffer(struct.pack("<ffffff", 1, 2, 3, 4, 5, 6), dtype=np.uint8).copy(),
                    is_dense=True,
                )
                writer.write(
                    point_connection, 2_000_000_000,
                    typestore.serialize_ros1(point_message, point_type),
                )
                pose_message = pose_stamped_class(
                    header=header_class(seq=1, stamp=time_class(sec=2, nanosec=0), frame_id="map"),
                    pose=pose_class(
                        position=point3_class(x=7.0, y=8.0, z=9.0),
                        orientation=quaternion_class(x=0.0, y=0.0, z=0.0, w=1.0),
                    ),
                )
                writer.write(
                    pose_connection, 2_000_000_000,
                    typestore.serialize_ros1(pose_message, pose_type),
                )
                for second, tx in ((1, 0.0), (3, 2.0)):
                    stamped = transform_stamped_class(
                        header=header_class(
                            seq=second, stamp=time_class(sec=second, nanosec=0), frame_id="map"),
                        child_frame_id="lidar",
                        transform=transform_class(
                            translation=vector_class(x=tx, y=0.0, z=0.0),
                            rotation=quaternion_class(x=0.0, y=0.0, z=0.0, w=1.0),
                        ),
                    )
                    tf_message = tf_class(transforms=[stamped])
                    writer.write(
                        tf_connection, second * 1_000_000_000,
                        typestore.serialize_ros1(tf_message, tf_type),
                    )
            parser = BagParser(str(bag), backend="rosbags", cache_dir=str(root / "cache"))
            parser.parse_bag()
            self.assertEqual(parser.topics_info["/chatter"].message_count, 2)
            chunks = list(parser.iter_topic_chunks("/chatter"))
            self.assertEqual(len(chunks), 1)
            payloads = [json.loads(value) for value in chunks[0].data_json]
            self.assertEqual([payload["data"] for payload in payloads], ["one", "two"])
            point_info = parser.topics_info["/points"]
            self.assertEqual(point_info.message_count, 1)
            self.assertEqual(point_info.csv_row_count, 2)
            self.assertEqual(point_info.frame_ids, ["lidar"])
            points = parser.extract_pointcloud2_data("/points")
            np.testing.assert_allclose(points, [[1, 2, 3], [4, 5, 6]])
            pose = parser.extract_pose_data("/pose")
            np.testing.assert_allclose([pose.x[0], pose.y[0], pose.z[0]], [7, 8, 9])
            graph = TransformGraph.from_store(parser.store)
            PointCloudTransformer(parser.store, graph).transform_topic("/points", "map")
            transformed = parser.extract_pointcloud2_data("/points", "transformed")
            np.testing.assert_allclose(transformed, [[2, 2, 3], [5, 5, 6]])

            reused = BagParser(str(bag), backend="rosbags", cache_dir=str(root / "cache"))
            reused.parse_bag()
            self.assertTrue(reused.cache_reused)


class TestChunkedMapping(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.points = rng.uniform(-5, 5, size=(600, 3)).astype(np.float32)

    def _factory(self):
        return iter((self.points[:137], self.points[137:411], self.points[411:]))

    def test_octree_uses_memmap_staging(self):
        octree = OctreeMap(OctreeConfig(voxel_size=0.2, max_depth=5))
        octree.build_from_chunks(self._factory)
        self.assertIsInstance(octree.filtered_points, np.memmap)
        self.assertGreater(octree.total_leaves, 0)
        self.assertEqual(sum(v["point_count"] for v in octree.get_leaf_voxels()), 600)

    def test_global_grid_matches_array_build_without_raycast(self):
        config = OccupancyGridConfig(resolution=0.2, occupancy_threshold=2, use_raycast=False)
        expected = OccupancyGridMap(config)
        expected.build(self.points)
        actual = OccupancyGridMap(config)
        actual.build_from_chunks(self._factory)
        np.testing.assert_allclose(actual.origin, expected.origin)
        np.testing.assert_array_equal(actual.grid, expected.grid)


class TestOccupancyGridRendering(unittest.TestCase):
    def test_status_colors_are_discrete_black_white_gray(self):
        from matplotlib.colors import to_rgba
        ogm = OccupancyGridMap(OccupancyGridConfig(resolution=1.0))
        ogm.grid = np.array([[-1, 0, 100]], dtype=np.int8)
        ogm.origin = np.zeros(2)
        ogm.grid_size = (1, 3)
        figure = ogm.visualize()
        image = figure.axes[0].images[0]
        self.assertEqual(tuple(image.cmap(0)[:3]), to_rgba('#808080')[:3])
        self.assertEqual(tuple(image.cmap(1)[:3]), to_rgba('#FFFFFF')[:3])
        self.assertEqual(tuple(image.cmap(2)[:3]), to_rgba('#000000')[:3])
        self.assertEqual(image.norm(0), 0)
        self.assertEqual(image.norm(1), 1)
        self.assertEqual(image.norm(2), 2)

    def test_current_position_switch_hides_single_and_dual_markers(self):
        config = OccupancyGridConfig(resolution=1.0)
        global_map = OccupancyGridMap(config)
        local_map = OccupancyGridMap(config)
        points = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
        global_map.build(points)
        local_map.build_local(points, np.array([0.0, 0.0]), sensor_position=np.array([0.0, 0.0]))
        from occupancy_grid import TrajectoryOverlay
        hidden = TrajectoryOverlay(show_current_position=False)
        single = global_map.visualize(center=np.array([0.0, 0.0]), trajectory_overlay=hidden)
        self.assertNotIn("无人机位置", [line.get_label() for line in single.axes[0].lines])
        dual = local_map.visualize_dual(global_map, trajectory_overlay=hidden)
        for axis in dual.axes[:2]:
            self.assertNotIn("无人机位置", [line.get_label() for line in axis.lines])

    def test_reference_current_marker_is_drawn_in_single_and_dual_views(self):
        from occupancy_grid import TrajectoryOverlay
        config = OccupancyGridConfig(resolution=1.0)
        global_map = OccupancyGridMap(config)
        local_map = OccupancyGridMap(config)
        points = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
        global_map.build(points)
        local_map.build_local(points, np.array([0.0, 0.0]),
                              sensor_position=np.array([0.0, 0.0]))
        overlay = TrajectoryOverlay(
            expected_xy=np.array([[0.0, 0.0], [1.0, 1.0]]),
            expected_current_xy=np.array([0.5, 0.5]))
        single = global_map.visualize(trajectory_overlay=overlay)
        self.assertIn("参考当前位置",
                      [item.get_label() for item in single.axes[0].collections])
        dual = local_map.visualize_dual(global_map, trajectory_overlay=overlay)
        for axis in dual.axes[:2]:
            self.assertIn("参考当前位置",
                          [item.get_label() for item in axis.collections])


class TestMainWindowUi(unittest.TestCase):
    SETTING_KEYS = (
        "reference_source", "reference_topic", "reference_xml_path",
        "reference_time_offset", "pose_show_reference_curve",
        "show_current_position", "show_local_grid",
    )

    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="ros-tools-mpl-"))
        try:
            from PyQt5.QtWidgets import QApplication
            from main import MainWindow
        except ImportError as exc:
            raise unittest.SkipTest(str(exc))
        cls.app = QApplication.instance() or QApplication([])
        from PyQt5.QtCore import QSettings
        for settings in (QSettings("ROSDataTools", "ROSDataTools"),
                         QSettings("ROSBagAnalyzer", "TrajectorySettings")):
            for key in cls.SETTING_KEYS:
                settings.remove(key)
        cls.window_class = MainWindow

    def setUp(self):
        self._clear_reference_settings()

    def tearDown(self):
        self._clear_reference_settings()

    def _clear_reference_settings(self):
        from PyQt5.QtCore import QSettings
        for settings in (QSettings("ROSDataTools", "ROSDataTools"),
                         QSettings("ROSBagAnalyzer", "TrajectorySettings")):
            for key in self.SETTING_KEYS:
                settings.remove(key)

    def test_v4_workflow_controls(self):
        window = self.window_class()
        try:
            self.assertEqual(window.windowTitle(), "ROS Data Tools 5.0-alpha")
            self.assertFalse(window.windowIcon().isNull())
            self.assertEqual(window.topic_table.columnCount(), 6)
            self.assertEqual(window.tab_widget.count(), 7)
            self.assertFalse(window.btn_validate_tf.isEnabled())
            self.assertFalse(window.btn_run_transform.isEnabled())
            self.assertEqual(window.combo_map_variant.count(), 3)
            self.assertFalse(window.group_octree.isVisible())
            self.assertFalse(window.tab_widget.isTabVisible(4))
            self.assertTrue(window.chk_show_current_position.isChecked())
            self.assertTrue(window.chk_show_local_grid.isChecked())
            self.assertEqual(window.combo_reference_source.currentData(), "topic")
            self.assertTrue(window.chk_traj_expected.text().startswith("参考轨迹"))
            self.assertEqual(window.dspin_reference_time_offset.value(), 0.0)
            self.assertEqual(window.dspin_pose_reference_time_offset.value(), 0.0)
            self.assertFalse(window.edit_pose_reference_xml.isEnabled())
            self.assertTrue(window.chk_pose_show_reference_curve.isChecked())
            self.assertEqual(window.reference_time_model.rowCount(), 0)
            window.combo_reference_source.setCurrentIndex(
                window.combo_reference_source.findData("xml"))
            self.assertTrue(window.edit_pose_reference_xml.isEnabled())
        finally:
            window.close()

    def test_time_changes_use_debounced_refresh(self):
        from PyQt5.QtTest import QTest
        window = self.window_class()
        try:
            window._gt_time_range = (0.0, 2.0)
            window.spin_time_point.setRange(0.0, 2.0)
            window.spin_time_point.setValue(1.0)
            self.assertTrue(window._time_refresh_timer.isActive())
            QTest.qWait(120)
            self.assertFalse(window._time_refresh_timer.isActive())
        finally:
            window.close()

    def test_xml_reference_is_full_and_uses_actual_alignment(self):
        window = self.window_class()
        directory = tempfile.TemporaryDirectory()
        try:
            xml = Path(directory.name) / "reference.xml"
            xml.write_text(
                '<trajectory><point t="0" x="1" y="2" z="0" qx="0" qy="0" qz="0" qw="1" />'
                '<point t="1" x="3" y="4" z="0" qx="0" qy="0" qz="0" qw="1" /></trajectory>',
                encoding="utf-8")
            actual = PoseData(
                timestamp=np.array([100.0, 101.0, 102.0]),
                x=np.array([0.0, 1.0, 2.0]), y=np.array([0.0, 1.0, 2.0]),
                z=np.zeros(3), roll=np.zeros(3), pitch=np.zeros(3), yaw=np.zeros(3),
                quaternion_w=np.ones(3), quaternion_x=np.zeros(3),
                quaternion_y=np.zeros(3), quaternion_z=np.zeros(3))
            window.combo_local_traj_topic.addItem("/actual", "/actual")
            window.parser = SimpleNamespace(topics_info={
                "/bag/topic": SimpleNamespace(
                    start_time=100.0, message_count=1),
            })
            window.combo_reference_source.setCurrentIndex(
                window.combo_reference_source.findData("xml"))
            window.reference_xml_path = str(xml)
            window.edit_reference_xml.setText(str(xml))
            window._load_reference_data()
            window.current_pose_data["/actual"] = actual
            window.spin_time_point.setValue(101.0)
            window.coord_transformer = CoordinateTransformer(
                flip_x=False, flip_y=False, offset_x=10.0, offset_y=-2.0)
            overlay = window._build_trajectory_overlay()
            self.assertEqual(len(overlay.expected_xy), 2)
            np.testing.assert_allclose(overlay.expected_xy,
                                       [[11.0, 0.0], [13.0, 2.0]])
            np.testing.assert_allclose(overlay.expected_current_xy, [13.0, 2.0])
            self.assertEqual(len(overlay.actual_xy), 2)
            self.assertEqual(window.reference_time_model.rowCount(), 2)
            self.assertEqual(
                window.reference_time_model.data(
                    window.reference_time_model.index(1, 1)), "1.000000")

            adjustment_index = window.reference_time_model.index(1, 2)
            self.assertTrue(window.reference_time_model.setData(adjustment_index, -0.25))
            self.assertFalse(window.reference_time_model.setData(adjustment_index, -2.0))
            window.reference_time_model.setData(adjustment_index, 0.0)

            window.dspin_reference_time_offset.setValue(-0.5)
            overlay = window._build_trajectory_overlay()
            self.assertEqual(len(overlay.expected_xy), 2)
            np.testing.assert_allclose(overlay.expected_current_xy, [12.0, 1.0])
            window.plot_2d()
            labels_2d = window.plot_canvas.figure.axes[0].get_legend_handles_labels()[1]
            self.assertIn("实际轨迹", labels_2d)
            self.assertIn("参考轨迹", labels_2d)
            self.assertIn("参考当前位置", labels_2d)
            window.plot_position()
            labels_position = window.plot_canvas.figure.axes[0].get_legend_handles_labels()[1]
            self.assertIn("XML参考轨迹", labels_position)
            self.assertIn("XML指定点", labels_position)
            reference_line = next(
                line for line in window.plot_canvas.figure.axes[0].lines
                if line.get_label() == "XML参考轨迹")
            np.testing.assert_allclose(reference_line.get_xdata(), [0.5, 1.5])
            window.chk_pose_show_reference_curve.setChecked(False)
            labels_hidden = window.plot_canvas.figure.axes[0].get_legend_handles_labels()[1]
            self.assertNotIn("XML参考轨迹", labels_hidden)
            window.chk_pose_show_reference_curve.setChecked(True)
            window.plot_3d()
            labels_3d = window.canvas_3d.figure.axes[0].get_legend_handles_labels()[1]
            self.assertIn("实际轨迹", labels_3d)
            self.assertIn("参考轨迹", labels_3d)
            self.assertIn("参考当前位置", labels_3d)

            window.dspin_reference_time_offset.setValue(10.0)
            overlay = window._build_trajectory_overlay()
            self.assertEqual(len(overlay.expected_xy), 2)
            self.assertIsNone(overlay.expected_current_xy)
            self.assertIn("超出范围", window.lbl_reference_time_status.text())
        finally:
            directory.cleanup()
            window.close()

    def test_topic_reference_uses_absolute_timestamps_and_offset(self):
        window = self.window_class()
        try:
            def pose(timestamp, x, y, z):
                size = len(timestamp)
                return PoseData(
                    timestamp=np.asarray(timestamp, dtype=float),
                    x=np.asarray(x, dtype=float), y=np.asarray(y, dtype=float),
                    z=np.asarray(z, dtype=float), roll=np.zeros(size),
                    pitch=np.zeros(size), yaw=np.zeros(size),
                    quaternion_w=np.ones(size), quaternion_x=np.zeros(size),
                    quaternion_y=np.zeros(size), quaternion_z=np.zeros(size))

            window.combo_local_traj_topic.addItem("/actual", "/actual")
            window.combo_reference_topic.addItem("/reference", "/reference")
            window.combo_reference_source.setCurrentIndex(
                window.combo_reference_source.findData("topic"))
            window.combo_reference_topic.setCurrentIndex(
                window.combo_reference_topic.findData("/reference"))
            window.current_pose_data["/actual"] = pose(
                [100, 101, 102], [0, 1, 2], [0, 0, 0], [0, 0, 0])
            window.current_pose_data["/reference"] = pose(
                [100, 102], [10, 14], [1, 3], [2, 4])
            window.spin_time_point.setValue(101.0)
            window.dspin_reference_time_offset.setValue(0.5)
            window.coord_transformer = CoordinateTransformer(
                flip_x=False, flip_y=False)
            overlay = window._build_trajectory_overlay()
            np.testing.assert_allclose(
                window._reference_current_xyz, [13.0, 2.5, 3.5])
            np.testing.assert_allclose(overlay.expected_current_xy, [13.0, 2.5])
        finally:
            window.close()

    def test_reference_timing_settings_persist_across_windows(self):
        first = self.window_class()
        try:
            first.dspin_reference_time_offset.setValue(-2.5)
            first.chk_pose_show_reference_curve.setChecked(False)
            first._save_traj_settings()
        finally:
            first.close()
        second = self.window_class()
        try:
            self.assertEqual(second.dspin_reference_time_offset.value(), -2.5)
            self.assertEqual(second.dspin_pose_reference_time_offset.value(), -2.5)
            self.assertFalse(second.chk_pose_show_reference_curve.isChecked())
        finally:
            second.close()


if __name__ == "__main__":
    unittest.main()
