"""Kiểm thử toàn diện đa lớp, vòng đời buổi học, chốt vắng/có phép, migration idempotent và xóa hồ sơ an toàn."""

import ast
import csv
from datetime import datetime
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from fastapi import HTTPException
from fastapi.responses import JSONResponse

from database.attendance_db import AttendanceDB


def _load_server_deletion_helpers(db_instance, faces_dir: Path):
    """Trích xuất các hàm xóa file & endpoint delete_student từ server.py trên thư mục tạm."""
    import re
    tree = ast.parse(Path("server.py").read_text(encoding="utf-8"))
    wanted = {"_resolve_face_paths", "delete_student_face_artifacts", "delete_student"}
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            node.decorator_list = []
            nodes.append(node)
    from typing import List, Optional, Tuple
    ns = {
        "Path": Path,
        "Optional": Optional,
        "Tuple": Tuple,
        "List": List,
        "FACES_PREVIEW_DIR": faces_dir,
        "_SAFE_STUDENT_ID_RE": re.compile(r"^[A-Za-z0-9_-]{1,64}$"),
        "HTTPException": HTTPException,
        "JSONResponse": JSONResponse,
        "Query": lambda default=False: default,
        "db": db_instance,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "server_delete_helpers", "exec"), ns)
    return ns


class MultiClassSessionAndDeletionTests(unittest.TestCase):
    def test_one_student_in_two_classes_checks_in_independently_and_shares_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = AttendanceDB(Path(tmp) / "multi.db")
            emb = np.ones(128, dtype=np.float32) * 0.25
            db.upsert_student("24110165", "Lam Huy Bach", "XLAS_2026", "active")
            db.add_embedding("24110165", emb, 48.0)
            self.assertTrue(db.add_class_member("AI_2026", "24110165"))

            self.assertEqual(db.list_student_classes("24110165"), ["AI_2026", "XLAS_2026"])
            self.assertIn("24110165", db.load_gallery(only_active=True, class_name="XLAS_2026"))
            self.assertIn("24110165", db.load_gallery(only_active=True, class_name="AI_2026"))
            self.assertEqual(db.load_gallery(only_active=True, class_name="WEB_2026"), {})

            s_xlas, _ = db.create_session("Xử lý ảnh số", room="A5-302", class_id="XLAS_2026")
            s_ai, _ = db.create_session("Trí tuệ nhân tạo", room="B1-101", class_id="AI_2026")
            s_web, _ = db.create_session("Lập trình Web", class_id="WEB_2026")

            self.assertTrue(db.is_student_in_session(s_xlas, "24110165"))
            self.assertTrue(db.is_student_in_session(s_ai, "24110165"))
            self.assertFalse(db.is_student_in_session(s_web, "24110165"))

            self.assertTrue(db.mark_attendance(s_xlas, "24110165", 0.92, "Co mat", "mobile_1to1"))
            self.assertTrue(db.has_checked_in(s_xlas, "24110165"))
            self.assertFalse(db.has_checked_in(s_ai, "24110165"))

            self.assertTrue(db.mark_attendance(s_ai, "24110165", 0.89, "Di muon", "mobile_1to1"))
            self.assertTrue(db.has_checked_in(s_ai, "24110165"))

    def test_open_vs_closed_absence_excuse_snapshot_isolation_and_full_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = AttendanceDB(root / "roster.db")
            for sid, name in (("S01", "Present SV"), ("S02", "Absent SV"), ("S03", "Excused SV")):
                db.upsert_student(sid, name, "XLAS_01", "active")

            sess_id, _ = db.create_session("XLAS_01", room="C201", late_after_min=15)
            db.mark_attendance(sess_id, "S01", 0.93, status="Co mat", source="mobile_1to1")
            db.log_behavior_event(sess_id, "QUAN SAT: QUAY NGANG", duration_sec=6.4,
                                  student_id="S01", track_id=1, event_id="ep-s01-001")

            # Khi buổi đang mở: người chưa check-in phải là 'Chua diem danh' và không có checked_in_at giả
            open_roster = {r["student_id"]: r for r in db.get_session_roster_attendance(sess_id)}
            self.assertEqual(open_roster["S01"]["status"], "Co mat")
            self.assertEqual(open_roster["S02"]["status"], "Chua diem danh")
            self.assertEqual(open_roster["S02"]["checked_in_at"], "")
            self.assertFalse(open_roster["S02"]["checked_in"])

            # Đóng buổi lần 1 -> chốt Vắng; đóng lại lần 2 -> idempotent, không tạo bản ghi check-in giả
            self.assertTrue(db.finish_session(sess_id, max_people=3, avg_people=2.5))
            self.assertFalse(db.finish_session(sess_id, max_people=99, avg_people=99.0))
            self.assertEqual(len(db.get_session_attendance(sess_id)), 1)

            # Sửa S03 sang Có phép kèm lý do; thử sửa S01 (đã có mặt) phải báo ValueError
            self.assertTrue(db.set_absence_excuse(sess_id, "S03", excused=True, note="Ốm có giấy viện"))
            with self.assertRaises(ValueError):
                db.set_absence_excuse(sess_id, "S01", excused=True, note="Sai nghiệp vụ")

            # Thay đổi danh sách lớp SAU KHI buổi đã đóng không được làm thay đổi lịch sử buổi cũ
            db.upsert_student("S04_NEW", "Joined Tomorrow", "XLAS_01", "active")
            db.remove_class_member("XLAS_01", "S02")

            closed_roster = {r["student_id"]: r for r in db.get_session_roster_attendance(sess_id)}
            self.assertEqual(set(closed_roster.keys()), {"S01", "S02", "S03"})
            self.assertEqual(closed_roster["S02"]["status"], "Vang")
            self.assertEqual(closed_roster["S02"]["checked_in_at"], "")
            self.assertEqual(closed_roster["S03"]["status"], "Co phep")
            self.assertEqual(closed_roster["S03"]["note"], "Ốm có giấy viện")
            self.assertEqual(closed_roster["S03"]["checked_in_at"], "")

            # Xuất CSV phải có đủ cả 3 thành viên buổi học (Có mặt, Vắng, Có phép) + số liệu hành vi đúng
            csv_path = db.export_session_csv(sess_id, "XLAS_01", root / "exports")
            self.assertIsNotNone(csv_path)
            with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
                csv_rows = {r["mssv"]: r for r in csv.DictReader(f)}
            self.assertEqual(set(csv_rows.keys()), {"S01", "S02", "S03"})
            self.assertEqual(csv_rows["S01"]["trang_thai"], "Co mat")
            self.assertEqual(csv_rows["S01"]["so_lan_quan_sat_hanh_vi"], "1")
            self.assertEqual(csv_rows["S01"]["tong_giay_quan_sat_hanh_vi"], "6.4")
            self.assertEqual(csv_rows["S02"]["trang_thai"], "Vang")
            self.assertEqual(csv_rows["S02"]["thoi_gian_diem_danh"], "")
            self.assertEqual(csv_rows["S02"]["do_tuong_dong"], "")
            self.assertEqual(csv_rows["S03"]["trang_thai"], "Co phep")
            self.assertEqual(csv_rows["S03"]["ghi_chu"], "Ốm có giấy viện")

    def test_restart_preserves_scheduled_start_lateness_and_closed_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "restart.db"
            db1 = AttendanceDB(db_path)
            sid, _ = db1.create_session(
                "XLAS_2026",
                room="A101",
                scheduled_start="2026-12-22 07:00:00",
                late_after_min=20,
            )
            # Khởi tạo instance mới mô phỏng server restart
            db2 = AttendanceDB(db_path)
            recovered = db2.get_latest_open_session()
            self.assertEqual(recovered["id"], sid)
            self.assertEqual(recovered["scheduled_start"], "2026-12-22 07:00:00")
            self.assertEqual(recovered["late_after_min"], 20)
            self.assertEqual(recovered["room"], "A101")

            db2.finish_session(sid, 5, 4.0)
            db3 = AttendanceDB(db_path)
            self.assertIsNone(db3.get_latest_open_session())
            self.assertEqual(db3.get_latest_session()["status"], "closed")

    def test_migration_runs_twice_idempotently_merging_legacy_enrollments_and_class_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy.db"
            conn = sqlite3.connect(db_path)
            try:
                conn.executescript(
                    """
                    CREATE TABLE classes (
                        class_id TEXT PRIMARY KEY,
                        class_name TEXT NOT NULL,
                        room TEXT DEFAULT '',
                        late_after_min INTEGER DEFAULT 15,
                        created_at TEXT NOT NULL
                    );
                    CREATE TABLE students (
                        student_id TEXT PRIMARY KEY,
                        full_name TEXT NOT NULL,
                        class_name TEXT DEFAULT '',
                        created_at TEXT NOT NULL,
                        profile_status TEXT DEFAULT 'active'
                    );
                    CREATE TABLE enrollments (
                        class_id TEXT NOT NULL,
                        student_id TEXT NOT NULL,
                        enrolled_at TEXT NOT NULL,
                        PRIMARY KEY (class_id, student_id)
                    );
                    CREATE TABLE face_embeddings (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        student_id TEXT NOT NULL,
                        embedding BLOB NOT NULL,
                        sharpness REAL DEFAULT 0.0,
                        created_at TEXT NOT NULL
                    );
                    CREATE TABLE sessions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        class_name TEXT NOT NULL,
                        started_at TEXT NOT NULL,
                        ended_at TEXT,
                        max_people INTEGER DEFAULT 0,
                        avg_people REAL DEFAULT 0.0
                    );
                    CREATE TABLE attendance_records (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id INTEGER NOT NULL,
                        student_id TEXT NOT NULL,
                        checked_in_at TEXT NOT NULL,
                        status TEXT NOT NULL,
                        similarity REAL NOT NULL
                    );
                    CREATE TABLE behavior_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id INTEGER NOT NULL,
                        student_id TEXT,
                        track_id INTEGER DEFAULT 0,
                        event_type TEXT NOT NULL,
                        duration_sec REAL DEFAULT 0.0,
                        created_at TEXT NOT NULL
                    );
                    INSERT INTO classes VALUES ('CLS_OLD', 'Old Class', 'B202', 15, '2026-12-18 08:00:00');
                    INSERT INTO students VALUES ('SV1', 'Nguyen A', 'CLS_LEGACY_COL', '2026-12-18 08:00:00', 'active');
                    INSERT INTO enrollments VALUES ('CLS_OLD', 'SV1', '2026-12-18 08:05:00');
                    INSERT INTO sessions (id, class_name, started_at, ended_at)
                        VALUES (1, 'CLS_OLD', '2026-12-18 07:00:00', '2026-12-18 09:00:00');
                    INSERT INTO attendance_records VALUES (1, 1, 'SV1', '2026-12-18 07:05:00', 'Co mat', 0.91);
                    """
                )
                conn.commit()
            finally:
                conn.close()

            # Chạy migration 2 lần liên tiếp
            db_first = AttendanceDB(db_path)
            db_second = AttendanceDB(db_path)

            self.assertEqual(db_first.list_student_classes("SV1"), ["CLS_LEGACY_COL", "CLS_OLD"])
            self.assertEqual(db_second.list_student_classes("SV1"), ["CLS_LEGACY_COL", "CLS_OLD"])
            sess = db_second.get_session(1)
            self.assertEqual(sess["status"], "closed")
            self.assertEqual(sess["class_id"], "CLS_OLD")
            self.assertEqual(len(db_second.get_session_attendance(1)), 1)

            with db_second._connect() as check_conn:
                has_legacy_table = check_conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='enrollments'"
                ).fetchone()
                self.assertIsNone(has_legacy_table)
                self.assertEqual(check_conn.execute("PRAGMA foreign_key_check").fetchall(), [])

    def test_remove_from_class_vs_safe_global_delete_and_retryable_file_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            faces_dir = root / "faces"
            faces_dir.mkdir()
            db = AttendanceDB(root / "del.db")
            helpers = _load_server_deletion_helpers(db, faces_dir)

            # 1. Chặn path traversal trong MSSV
            self.assertIsNone(helpers["_resolve_face_paths"]("../outside"))
            self.assertIsNone(helpers["_resolve_face_paths"]("a/../../b"))
            self.assertIsNone(helpers["_resolve_face_paths"]("bad\\id"))
            with self.assertRaises(HTTPException) as bad_req:
                helpers["delete_student"]("../outside", force=True)
            self.assertEqual(bad_req.exception.status_code, 400)

            # 2. Gỡ khỏi 1 lớp không xóa hồ sơ dùng ở lớp khác
            db.upsert_student("SV_MULTI", "Multi Class Student", "CLASS_1", "active")
            db.add_embedding("SV_MULTI", np.ones(128, dtype=np.float32), 50.0)
            db.add_class_member("CLASS_2", "SV_MULTI")
            s1, _ = db.create_session("CLASS_1")
            db.mark_attendance(s1, "SV_MULTI", 0.9)

            self.assertTrue(db.remove_class_member("CLASS_1", "SV_MULTI"))
            self.assertEqual(db.list_student_classes("SV_MULTI"), ["CLASS_2"])
            self.assertIn("SV_MULTI", db.load_gallery(class_name="CLASS_2"))

            # 3. Xóa toàn hệ thống khi có lịch sử điểm danh mà force=False phải trả 409
            (faces_dir / "SV_MULTI.jpg").write_bytes(b"jpg")
            pose_dir = faces_dir / "SV_MULTI"
            pose_dir.mkdir()
            for idx in range(1, 6):
                (pose_dir / f"pose_{idx}.jpg").write_bytes(b"crop")

            with self.assertRaises(HTTPException) as conflict_err:
                helpers["delete_student"]("SV_MULTI", force=False)
            self.assertEqual(conflict_err.exception.status_code, 409)
            self.assertIsNotNone(db.get_student("SV_MULTI"))
            self.assertTrue((faces_dir / "SV_MULTI.jpg").is_file())

            # 4. Nếu DB xóa xong nhưng xóa file gặp OSError -> báo lỗi 500 retryable, KHÔNG báo ok giả
            orig_unlink = Path.unlink

            def flaky_unlink(path_obj, *args, **kwargs):
                if path_obj.name == "pose_3.jpg":
                    raise OSError("Simulated file lock")
                return orig_unlink(path_obj, *args, **kwargs)

            with patch.object(Path, "unlink", autospec=True, side_effect=flaky_unlink):
                resp = helpers["delete_student"]("SV_MULTI", force=True)
            self.assertIsInstance(resp, JSONResponse)
            self.assertEqual(resp.status_code, 500)
            self.assertIsNone(db.get_student("SV_MULTI"))
            self.assertTrue((pose_dir / "pose_3.jpg").is_file())

            # Gọi lại lần 2 sau khi hết lock file -> dọn sạch hoàn toàn cả thư mục ảnh tư thế
            retry_resp = helpers["delete_student"]("SV_MULTI", force=True)
            self.assertEqual(retry_resp, {"ok": True, "deleted_student_id": "SV_MULTI"})
            self.assertFalse((faces_dir / "SV_MULTI.jpg").exists())
            self.assertFalse(pose_dir.exists())


if __name__ == "__main__":
    unittest.main()
