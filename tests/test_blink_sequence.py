import unittest

from vision.liveness import verify_checkin_liveness, verify_true_blink_sequence


class BlinkTests(unittest.TestCase):
    def test_complete_blink_between_partial_blinks(self):
        self.assertTrue(verify_true_blink_sequence([.09, .29, .14, .28, .10])[0])

    def test_static_incomplete_or_insufficient_motion(self):
        for samples in ([.27] * 12, [.11, .12, .28, .29], [.29, .28, .11, .10],
                        [.10, .23, .20, .23], [.28, .11, .28]):
            with self.subTest(samples=samples):
                self.assertFalse(verify_true_blink_sequence(samples)[0])

    def test_blink_only_replay_does_not_pass_checkin_liveness(self):
        ears = [.29] * 4 + [.12, .11] + [.29] * 6
        self.assertTrue(verify_true_blink_sequence(ears)[0])
        self.assertFalse(verify_checkin_liveness(ears, [0.0] * 12)[0])

    def test_checkin_requires_blink_and_turn_back_to_center(self):
        ears = [.29] * 4 + [.12, .11] + [.29] * 6
        yaws = [0, 1, -1, 0, 2, 11, 13, 7, 2, 1, 0, 1]
        self.assertTrue(verify_checkin_liveness(ears, yaws)[0])
        self.assertFalse(verify_checkin_liveness(ears, [0, 1, 0, 10, 13, 12, 11, 12, 13, 12, 12, 11])[0])
