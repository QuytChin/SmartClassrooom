"""Pure policies used to keep a virtual phone camera connected."""
from pathlib import Path
import unittest

from vision.camera_connection import CameraReadMonitor, reconnect_due


class CameraReadMonitorTests(unittest.TestCase):
    def test_short_frame_drop_does_not_disconnect_camera(self):
        monitor = CameraReadMonitor(failure_limit=3)
        self.assertTrue(monitor.observe(False))
        self.assertTrue(monitor.observe(False))
        self.assertTrue(monitor.observe(True))
        self.assertEqual(monitor.consecutive_failures, 0)

    def test_sustained_frame_loss_requests_reconnect(self):
        monitor = CameraReadMonitor(failure_limit=3)
        self.assertTrue(monitor.observe(False))
        self.assertTrue(monitor.observe(False))
        self.assertFalse(monitor.observe(False))

    def test_reconnect_interval_uses_monotonic_elapsed_time(self):
        self.assertFalse(reconnect_due(now=11.9, last_attempt=10.0, interval=2.0))
        self.assertTrue(reconnect_due(now=12.0, last_attempt=10.0, interval=2.0))

    def test_smart_room_retries_camo_and_does_not_retry_over_user_image(self):
        source = Path("smart_room.py").read_text(encoding="utf-8")
        self.assertIn("camera is None and camera_retry_enabled", source)
        self.assertIn("open_camera(camera_index)", source)
        self.assertIn("CAMERA_RESCAN_INTERVAL_SECONDS", source)
        image_action = source[source.index('elif action == "open_image":'):]
        self.assertIn("camera_retry_enabled = False", image_action)


if __name__ == "__main__":
    unittest.main()
