"""Pure policies used to keep a virtual phone camera connected."""
import unittest

from vision.camera_connection import (
    CameraReadMonitor,
    reconnect_due,
    should_attempt_reconnect,
)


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

    def test_reconnect_policy_retries_dropped_camo_but_respects_pinned_static_scan(self):
        # Camera dropped while streaming -> retry after interval
        self.assertTrue(
            should_attempt_reconnect(
                camera_open=False,
                retry_enabled=True,
                user_inspecting_static_image=False,
                now=15.0,
                last_attempt=12.0,
                interval=2.0,
            )
        )
        # Before interval elapses -> wait
        self.assertFalse(
            should_attempt_reconnect(
                camera_open=False,
                retry_enabled=True,
                user_inspecting_static_image=False,
                now=13.5,
                last_attempt=12.0,
                interval=2.0,
            )
        )
        # User is inspecting a captured static scan -> do not override view with background reconnect
        self.assertFalse(
            should_attempt_reconnect(
                camera_open=False,
                retry_enabled=False,
                user_inspecting_static_image=True,
                now=25.0,
                last_attempt=12.0,
                interval=2.0,
            )
        )
        # Already open -> no reconnect needed
        self.assertFalse(
            should_attempt_reconnect(
                camera_open=True,
                retry_enabled=True,
                user_inspecting_static_image=False,
                now=25.0,
                last_attempt=12.0,
                interval=2.0,
            )
        )


if __name__ == "__main__":
    unittest.main()
