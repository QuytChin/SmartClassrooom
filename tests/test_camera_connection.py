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

    def test_smart_room_retries_camo_without_interrupting_captured_scan(self):
        source = Path("smart_room.py").read_text(encoding="utf-8")
        self.assertIn("camera is None and camera_retry_enabled", source)
        self.assertIn("open_camera(camera_index)", source)
        self.assertIn("CAMERA_RESCAN_INTERVAL_SECONDS", source)
        scan_action_start = source.index('if action == "capture_scan" and mode == "camera"')
        scan_action_end = source.index('elif action == "camera":', scan_action_start)
        scan_action = source[scan_action_start:scan_action_end]
        self.assertIn('mode = "image"', scan_action)
        self.assertNotIn("camera.release()", scan_action)

    def test_camera_window_offers_debug_and_hides_attendance_roster(self):
        source = Path("smart_room.py").read_text(encoding="utf-8")
        self.assertIn('("debug", "TẮT DEBUG" if debug_mode else "DEBUG")', source)
        self.assertNotIn("DIEM DANH HOM NAY", source)
        self.assertIn("D DEBUG", source)
        self.assertIn("cv2.imshow(DEBUG_WINDOW_NAME, panel)", source)

    def test_camera_requests_thirty_fps(self):
        source = Path("smart_room.py").read_text(encoding="utf-8")
        config = Path("config.py").read_text(encoding="utf-8")
        self.assertIn("cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)", source)
        self.assertIn("CAMERA_FPS = 30", config)


if __name__ == "__main__":
    unittest.main()
