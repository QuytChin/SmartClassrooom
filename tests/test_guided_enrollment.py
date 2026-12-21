import unittest

from vision.enrollment import face_position, matches_step


class GuidedEnrollmentTests(unittest.TestCase):
    def test_mirrored_directions_are_not_interchangeable(self):
        front = (0, .55)
        for step, (x, y) in enumerate([(240, 255), (260, 255), (220, 255),
                                        (240, 240), (240, 270)]):
            face = {"box": (110, 80, 370, 400),
                    "landmarks_5": [(190, 200), (290, 200), (x, y), (205, 300), (275, 300)]}
            position, hint = face_position(face, 480, 480)
            self.assertFalse(hint)
            self.assertTrue(matches_step(step, position, front))
            for other in range(1, 5):
                if step != other:
                    self.assertFalse(matches_step(other, position, front))

    def test_reject_off_center_or_too_small(self):
        for box in [(0, 0, 180, 180), (200, 200, 280, 280)]:
            self.assertIsNone(face_position({"box": box}, 480, 480)[0])
