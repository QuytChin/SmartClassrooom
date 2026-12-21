import unittest

from config import INATTENTIVE_AFTER_SECONDS
from vision.head_pose import AttentionMonitor


class HeadPoseMonitorTests(unittest.TestCase):
    def test_threshold_event_reports_observed_duration_at_trigger(self):
        monitor = AttentionMonitor()
        tracks = [{"id": 7, "box": (0, 0, 100, 100)}]
        faces = [{"center": (50, 50), "yaw": 50.0, "pitch": 0.0}]

        first, _ = monitor.update(tracks, faces, now=10.0)
        self.assertFalse(first[7]["new_inattentive_event"])

        triggered, _ = monitor.update(
            tracks, faces, now=10.0 + INATTENTIVE_AFTER_SECONDS + 0.2
        )
        self.assertTrue(triggered[7]["new_inattentive_event"])
        self.assertAlmostEqual(triggered[7]["observed_duration_sec"],
                               INATTENTIVE_AFTER_SECONDS + 0.2)

        later, _ = monitor.update(tracks, faces, now=15.0)
        self.assertFalse(later[7]["new_inattentive_event"])
        self.assertGreater(later[7]["observed_duration_sec"],
                           triggered[7]["observed_duration_sec"])


if __name__ == "__main__":
    unittest.main()
