"""Database and identity-link tests using synthetic embeddings and a disposable DB."""
import csv
import sqlite3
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
    def test_name_lookup_ignores_case_and_repeated_whitespace(self):
        with tempfile.TemporaryDirectory() as directory:
            db = AttendanceDB(Path(directory) / "test.db")
            db.upsert_student("TEST001", "Nguyen Van An", "TEST_CLASS", "pending")
            match = db.find_student_by_name("  NGUYEN   VAN an ")
            self.assertEqual(match["student_id"], "TEST001")
            self.assertIsNone(db.find_student_by_name("Nguyen Van Binh"))

    def test_latest_session_reports_closed_state(self):
        with tempfile.TemporaryDirectory() as directory:
            db = AttendanceDB(Path(directory) / "test.db")
            sid, _ = db.create_session("TEST_CLASS")
            self.assertEqual(db.get_latest_open_session()["id"], sid)
            db.finish_session(sid, 3, 2.5)
            self.assertIsNone(db.get_latest_open_session())
            latest = db.get_latest_session()
            self.assertEqual(latest["id"], sid)
            self.assertTrue(latest["ended_at"])

    def test_session_summary_contains_only_aggregate_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            db = AttendanceDB(Path(directory) / "test.db")
            sid, _ = db.create_session("TEST_CLASS")
            db.upsert_student("PRIVATE001", "Private Test Name", "TEST_CLASS", "active")
            db.mark_attendance(sid, "PRIVATE001", 0.95)
            db.log_behavior_event(
                sid, "TURN", student_id="PRIVATE001", event_id="summary-event-0001"
            )

            summary = db.get_session_summary(sid)

            self.assertEqual(summary["attendance_count"], 1)
            self.assertEqual(summary["behavior_event_count"], 1)
            self.assertEqual(
                set(summary),
                {"session_id", "started_at", "ended_at", "attendance_count", "behavior_event_count"},
            )
            self.assertNotIn("PRIVATE001", repr(summary))
            self.assertNotIn("Private Test Name", repr(summary))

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

    def test_attendance_source_and_note_are_returned_and_exported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            db = AttendanceDB(root / "test.db")
            sid, _ = db.create_session("TEST_CLASS")
            db.upsert_student("TEST002", "Second Demo", "TEST_CLASS", "active")
            self.assertTrue(db.mark_attendance(
                sid, "TEST002", 0.91, source="classroom_cam", note="Camera verified"
            ))

            attendance = db.get_session_attendance(sid)
            self.assertEqual(attendance[0]["source"], "classroom_cam")
            self.assertEqual(attendance[0]["note"], "Camera verified")
            exported = db.export_session_csv(sid, "TEST_CLASS", root / "exports")
            self.assertIsNotNone(exported)
            with exported.open("r", encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[0]["nguon_diem_danh"], "classroom_cam")
            self.assertEqual(rows[0]["ghi_chu"], "Camera verified")
            report = db.export_session_csv(sid, "TEST_CLASS", root / "vi", localized=True)
            with report.open("r", encoding="utf-8-sig", newline="") as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row["Nguồn điểm danh"], "Camera lớp")
            self.assertEqual(row["Ghi chú"], "Camera verified")

    def test_behavior_event_id_makes_retry_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            db = AttendanceDB(Path(directory) / "test.db")
            sid, _ = db.create_session("TEST_CLASS")
            first = db.log_behavior_event(
                sid, "TURN", duration_sec=4.0, track_id=3, event_id="event-12345678"
            )
            retry = db.log_behavior_event(
                sid, "TURN", duration_sec=4.0, track_id=3, event_id="event-12345678"
            )
            self.assertTrue(first)
            self.assertFalse(retry)
            self.assertEqual(len(db.get_behavior_events(sid)), 1)

    def test_event_id_schema_migrates_an_existing_database(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "old.db"
            conn = sqlite3.connect(path)
            try:
                conn.execute(
                    """CREATE TABLE behavior_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id INTEGER NOT NULL,
                        student_id TEXT,
                        track_id INTEGER DEFAULT 0,
                        event_type TEXT NOT NULL,
                        duration_sec REAL DEFAULT 0.0,
                        created_at TEXT NOT NULL
                    )"""
                )
                conn.commit()
            finally:
                conn.close()
            db = AttendanceDB(path)
            with db._connect() as conn:
                columns = {row["name"] for row in conn.execute(
                    "PRAGMA table_info(behavior_events)"
                )}
                index = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='index' "
                    "AND name='idx_behavior_events_event_id'"
                ).fetchone()
            self.assertIn("event_id", columns)
            self.assertIsNotNone(index)

    def test_camera_outbox_persists_idempotent_items_and_enforces_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            db = AttendanceDB(Path(directory) / "outbox.db")
            event = {"session_id": 3, "event_id": "persisted-event-0001", "event_type": "TURN"}
            checkin = {"session_id": 3, "student_id": "S001", "similarity": .9}
            self.assertTrue(db.enqueue_camera_message("event", event, limit=1))
            self.assertFalse(db.enqueue_camera_message("event", event, limit=1))
            with self.assertRaises(OverflowError):
                db.enqueue_camera_message(
                    "event", {**event, "event_id": "persisted-event-0002"}, limit=1
                )
            self.assertTrue(db.enqueue_camera_message("checkin", checkin, limit=1))
            self.assertFalse(db.enqueue_camera_message("checkin", checkin, limit=1))
            self.assertEqual(db.list_camera_messages("event"), [event])
            self.assertEqual(db.list_camera_messages("checkin"), [checkin])
            self.assertTrue(db.delete_camera_message("event", event))
            self.assertEqual(db.list_camera_messages("event"), [])

    def test_class_scoped_roster_gallery_attendance_and_events(self):
        with tempfile.TemporaryDirectory() as directory:
            db = AttendanceDB(Path(directory) / "test.db")
            sid, _ = db.create_session("CLASS_A")
            embedding = np.zeros(128, dtype=np.float32)
            embedding[0] = 1.0
            for student_id, class_name in (("A001", "CLASS_A"), ("B001", "CLASS_B")):
                db.upsert_student(student_id, student_id, class_name, "active")
                db.add_embedding(student_id, embedding, 40.0)
                db.mark_attendance(sid, student_id, .9)
                db.create_manual_request(sid, student_id, "review")
                db.log_behavior_event(sid, "TURN", student_id=student_id)

            self.assertEqual(set(db.load_gallery(class_name="CLASS_A")), {"A001"})
            self.assertEqual([row["student_id"] for row in db.list_students("CLASS_A")], ["A001"])
            self.assertEqual(db.get_gallery_signature("CLASS_A")[:2], (1, 1))
            self.assertEqual([row["student_id"] for row in db.get_session_attendance(sid, "CLASS_A")], ["A001"])
            self.assertEqual([row["student_id"] for row in db.list_manual_requests(sid, "CLASS_A")], ["A001"])
            self.assertEqual([row["student_id"] for row in db.get_behavior_events(sid, class_name="CLASS_A")], ["A001"])


if __name__ == "__main__":
    unittest.main()
