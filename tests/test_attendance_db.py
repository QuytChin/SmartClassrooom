"""Database and identity-link tests using synthetic embeddings and a disposable DB."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from database.attendance_db import AttendanceDB
from vision.face_recognizer import FaceRecognitionEngine


class CosineMatcher:
    @staticmethod
    def match(query, reference, _distance_type):
        query = query.reshape(-1)
        reference = reference.reshape(-1)
        return float(np.dot(query, reference) /
                     (np.linalg.norm(query) * np.linalg.norm(reference)))


class AttendanceDatabaseTests(unittest.TestCase):
    def test_approved_profile_is_recognized_and_attendance_is_unique_per_session(self):
        with tempfile.TemporaryDirectory() as directory:
            db = AttendanceDB(Path(directory) / "test.db")
            sid, _ = db.create_session("TEST_CLASS")
            db.upsert_student("TEST001", "Demo Student", "TEST_CLASS", "pending")
            embedding = np.zeros(128, dtype=np.float32)
            embedding[7] = 1.0
            db.add_embedding("TEST001", embedding, 42.0)

            self.assertEqual(db.load_gallery(only_active=True), {})
            self.assertTrue(db.set_profile_status("TEST001", "active"))
            gallery = db.load_gallery(only_active=True)
            self.assertEqual(gallery["TEST001"]["full_name"], "Demo Student")

            engine = FaceRecognitionEngine.__new__(FaceRecognitionEngine)
            engine.recognizer = CosineMatcher()
            engine.cosine_threshold = .8
            self.assertEqual(engine.match_embedding(embedding, gallery),
                             ("TEST001", "Demo Student", 1.0))
            self.assertEqual(engine.verify_1to1(embedding, "TEST001", gallery),
                             (True, 1.0))

            self.assertTrue(db.mark_attendance(sid, "TEST001", 1.0))
            self.assertFalse(db.mark_attendance(sid, "TEST001", 1.0))
            self.assertTrue(db.has_checked_in(sid, "TEST001"))
            next_session, _ = db.create_session("TEST_CLASS")
            self.assertFalse(db.has_checked_in(next_session, "TEST001"))


if __name__ == "__main__":
    unittest.main()
