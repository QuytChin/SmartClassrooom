import unittest
from types import SimpleNamespace

import numpy as np

from orientation import classify_heads, extract, fit, summarize, summarize_predictions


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

    def test_per_head_labels_support_anonymous_pose_log(self):
        detections = [self.head, ((100, 0, 200, 110), .8)]
        faces = [(self.face, axis(0))]
        predictions = classify_heads(detections, faces, self.profile)
        self.assertEqual([row["pose_label"] for row in predictions], ["board", "unknown"])
        self.assertEqual(predictions[0]["box"], tuple(map(float, self.head[0])))
        self.assertEqual(summarize_predictions(predictions), {
            "matched_faces": 1, "board_count": 1, "other_count": 0,
            "unknown_count": 1, "unknown_rate": .5,
        })

    def test_overlapping_calibration_rejected(self):
        with self.assertRaises(ValueError):
            fit([axis(0)] * 12, [axis(2)] * 12, (640, 480))

    def test_extract_removes_uniform_transform_scale(self):
        points = [SimpleNamespace(x=.3 + (i % 20) * .02,
                                  y=.3 + (i // 20) * .02) for i in range(468)]
        yaw = np.radians(30)
        rotation = np.array([[np.cos(yaw), 0, np.sin(yaw)],
                             [0, 1, 0],
                             [-np.sin(yaw), 0, np.cos(yaw)]])
        transform = np.eye(4)
        transform[:3, :3] = 2.5 * rotation
        result = SimpleNamespace(face_landmarks=[points],
                                 facial_transformation_matrixes=[transform])
        faces = extract(result, 640, 480)
        self.assertEqual(len(faces), 1)
        np.testing.assert_allclose(faces[0][1], axis(30), atol=1e-6)

    def test_extract_rejects_nonuniform_transform_scale(self):
        points = [SimpleNamespace(x=.3 + (i % 20) * .02,
                                  y=.3 + (i // 20) * .02) for i in range(468)]
        transform = np.diag([1., 1., 1.2, 1.])
        result = SimpleNamespace(face_landmarks=[points],
                                 facial_transformation_matrixes=[transform])
        self.assertEqual(extract(result, 640, 480), [])
