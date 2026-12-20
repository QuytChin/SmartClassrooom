import unittest
from unittest.mock import patch
from vision.liveness import check_eye_sequence, ClassroomLivenessTracker


def frames(ears):
    return [{"matched": True, "ear": ear, "yaw": 0} for ear in ears]


class LivenessTests(unittest.TestCase):
    def test_static_open_and_static_closed_fail(self):
        self.assertFalse(check_eye_sequence(frames([.30] * 16)))
        self.assertFalse(check_eye_sequence(frames([.14] * 16)))

    def test_head_movement_alone_fails(self):
        records = frames([.30] * 16)
        for i, record in enumerate(records):
            record["yaw"] = i
        self.assertFalse(check_eye_sequence(records))

    def test_ordered_eye_action_passes_heuristic(self):
        self.assertTrue(check_eye_sequence(frames([.30] * 5 + [.13] * 3 + [.30] * 4)))

    def test_missing_identity_breaks_action(self):
        records = frames([.30] * 5 + [.13] * 3 + [.30] * 4)
        records[8]["matched"] = False
        self.assertFalse(check_eye_sequence(records))

    @patch("vision.liveness.detect_phone_screen_bezel", return_value=(False, None))
    def test_identity_switch_revokes_evidence(self, _):
        tracker = ClassroomLivenessTracker()
        track = {"id": 1, "box": (0, 0, 100, 100), "detected": True, "student_id": "A"}
        for i, ear in enumerate([.30] * 5 + [.13] * 3 + [.30] * 4):
            result = tracker.update(None, [track], {1: {"ear": ear, "yaw": 0}}, i * .1)
        self.assertTrue(result[1]["can_trust_identity"])
        track["student_id"] = "B"
        result = tracker.update(None, [track], {}, 1.3)
        self.assertFalse(result[1]["can_trust_identity"])


if __name__ == "__main__":
    unittest.main()
