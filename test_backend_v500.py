import gzip
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from bag_parser import PoseData
from backend.jobs import JobManager
from backend.preview import compressed_grid, pointcloud_preview, pose_series, sample_indices
from backend.settings import SETTING_DEFAULTS, SettingsStore
from backend.session import ApplicationSession


class TestV500Settings(unittest.TestCase):
    def test_defaults_are_persisted_with_known_keys_only(self):
        with tempfile.TemporaryDirectory() as directory:
            store = SettingsStore(Path(directory) / "settings.json")
            result = store.update({"language": "en-US", "unknown": "ignored"})
            self.assertEqual(result["language"], "en-US")
            self.assertNotIn("unknown", result)
            reloaded = SettingsStore(store.path)
            self.assertEqual(reloaded.data["language"], "en-US")
            self.assertEqual(set(reloaded.data), set(SETTING_DEFAULTS))


class TestV500Jobs(unittest.TestCase):
    def test_job_completes_and_reports_result(self):
        manager = JobManager(max_workers=1)
        try:
            job = manager.submit("preview", lambda token, progress: (
                progress(1, 1, "done"), {"ok": True})[1])
            self.assertEqual(job.future.result(timeout=2), {"ok": True})
            self.assertEqual(job.status, "completed")
            self.assertEqual(job.current, 1)
        finally:
            manager.close()

    def test_job_cancellation_is_visible(self):
        manager = JobManager(max_workers=1)
        try:
            def task(token, progress):
                while not token.is_cancelled():
                    time.sleep(0.005)
                token.raise_if_cancelled()

            job = manager.submit("map", task)
            manager.cancel(job.id)
            with self.assertRaises(RuntimeError):
                job.future.result(timeout=2)
            self.assertEqual(job.status, "cancelled")
        finally:
            manager.close()


class TestV500Preview(unittest.TestCase):
    @staticmethod
    def pose(count=10):
        values = np.arange(count, dtype=float)
        return PoseData(
            timestamp=values, x=values, y=values + 1, z=values + 2,
            roll=values * 0, pitch=values * 0, yaw=values * 0,
            quaternion_w=np.ones(count), quaternion_x=np.zeros(count),
            quaternion_y=np.zeros(count), quaternion_z=np.zeros(count))

    def test_pose_preview_is_bounded_and_keeps_endpoints(self):
        result = pose_series(self.pose(), maximum=4)
        self.assertEqual(result["total_points"], 10)
        self.assertEqual(result["sampled_points"], 4)
        self.assertEqual(result["timestamp"][0], 0.0)
        self.assertEqual(result["timestamp"][-1], 9.0)

    def test_pointcloud_preview_respects_bbox_and_limit(self):
        chunks = [np.arange(90, dtype=np.float32).reshape(30, 3)]
        result = pointcloud_preview(chunks, maximum=5, bbox=(0, 60, 0, 61, 0, 62))
        self.assertLessEqual(len(result), 5)
        self.assertTrue(np.all(result[:, 0] <= 60))

    def test_grid_payload_is_int8_row_major_gzip(self):
        value = SimpleNamespace(grid=np.array([[-1, 0], [100, -1]], dtype=np.int16))
        decoded = np.frombuffer(gzip.decompress(compressed_grid(value)), dtype=np.int8)
        np.testing.assert_array_equal(decoded, [-1, 0, 100, -1])


class TestV500ReferenceConfig(unittest.TestCase):
    def test_xml_reference_offsets_are_revalidated_and_reloaded(self):
        with tempfile.TemporaryDirectory() as directory:
            xml = Path(directory) / "reference.xml"
            xml.write_text(
                '<trajectory><point t="0" x="0" y="0" z="0" qx="0" qy="0" qz="0" qw="1" />'
                '<point t="1" x="1" y="0" z="0" qx="0" qy="0" qz="0" qw="1" /></trajectory>',
                encoding="utf-8")
            session = ApplicationSession(SettingsStore(Path(directory) / "settings.json"))
            session.parser = SimpleNamespace(topics_info={}, bag_file_path="", store=None)
            loaded = session.load_reference("xml", xml_path=str(xml))
            self.assertEqual(loaded["point_times"], [0.0, 1.0])
            updated = session.configure_reference([0.0, 0.25])
            self.assertEqual(updated["offsets"], [0.0, 0.25])
            with self.assertRaises(ValueError):
                session.configure_reference([0.0, -2.0])


class TestV500Api(unittest.TestCase):
    def setUp(self):
        try:
            from fastapi.testclient import TestClient
            from backend.app import create_app
            from backend.session import ApplicationSession
        except (ImportError, RuntimeError) as exc:
            self.skipTest(str(exc))
        self.directory = tempfile.TemporaryDirectory()
        settings = SettingsStore(Path(self.directory.name) / "settings.json")
        self.session = ApplicationSession(settings)
        self.client = TestClient(create_app(self.session, token="test-token"))
        self.headers = {"X-Sidecar-Token": "test-token"}

    def tearDown(self):
        if hasattr(self, "client"):
            self.client.close()
        if hasattr(self, "directory"):
            self.directory.cleanup()

    def test_health_is_public_and_settings_require_token(self):
        response = self.client.get("/api/v1/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["protocol"], 1)
        self.assertEqual(self.client.get("/api/v1/settings").status_code, 401)
        settings = self.client.get("/api/v1/settings", headers=self.headers)
        self.assertEqual(settings.status_code, 200)
        self.assertEqual(settings.json()["language"], "zh-CN")

    def test_route_contract_contains_planned_workflows(self):
        paths = {route.path for route in self.client.app.routes}
        expected = {
            "/api/v1/bags/open", "/api/v1/topics", "/api/v1/tf/graph",
            "/api/v1/transforms/validate", "/api/v1/transforms/run",
            "/api/v1/reference/load", "/api/v1/maps/global",
            "/api/v1/maps/local", "/api/v1/exports", "/ws/events",
        }
        self.assertTrue(expected.issubset(paths))


if __name__ == "__main__":
    unittest.main()
