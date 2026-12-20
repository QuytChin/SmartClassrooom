import unittest

import numpy as np

from orientation import fit, summarize


def axis(deg):
    return np.array([np.sin(np.radians(deg)), 0., np.cos(np.radians(deg))])


class OrientationTests(unittest.TestCase):
    def setUp(self):
        self.head = ((0, 0, 100, 110), .9)
        self.face = (20, 25, 80, 90)
        self.profile = fit([axis(0)] * 12, [axis(40)] * 12, (640, 480))

    def test_angle_and_unknown_band(self):
        for degrees, expected in [(0, "board_count"), (20, "unknown_count"), (60, "other_count")]:
            row = summarize([self.head], [(self.face, axis(degrees))], self.profile)
            self.assertEqual(row[expected], 1)
            self.assertEqual(sum(v for k, v in row.items() if k.endswith("_count")), 1)

    def test_missing_or_ambiguous(self):
        faces = [(self.face, axis(60))]
        for n, found, profile in [(1, [], self.profile), (1, faces, None),
                                  (2, faces, self.profile), (1, faces * 2, self.profile)]:
            row = summarize([self.head] * n, found, profile)
            self.assertEqual(row["unknown_count"], n)
            self.assertEqual(row["unknown_rate"], 1)
        self.assertEqual(summarize([], faces, self.profile)["unknown_rate"], "")

    def test_overlapping_calibration_rejected(self):
        with self.assertRaises(ValueError):
            fit([axis(0)] * 12, [axis(2)] * 12, (640, 480))
