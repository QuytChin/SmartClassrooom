"""Kiểm thử kịch bản Import CSV theo lớp, thời gian có mặt/làm riêng, chế độ tiết học và báo cáo tổng hợp lớp."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from database.attendance_db import AttendanceDB
from vision.head_pose import AttentionMonitor


class ScenarioImportPresenceReportTests(unittest.TestCase):
    def test_csv_import_creates_unregistered_and_links_existing_student(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = AttendanceDB(Path(tmp) / "import.db")
            emb = np.ones(128, dtype=np.float32) * 0.1
            db.upsert_student("24110001", "Nguyen Van A", "CLASS_OLD", "active")
            db.add_embedding("24110001", emb, 40.0)

            csv_text = "\ufeffMSSV,Họ và tên\n24110001,Nguyen Van A\n24110002,Tran Thi B\n24110002,Tran Thi B\nBAD ID,Invalid Name\n"
            res = db.import_class_roster_csv("XLAS_2026", csv_text, class_name="Xu ly anh so", room="A5-302")
            self.assertEqual(res["created_new"], 1)
            self.assertEqual(res["linked_existing"], 1)
            self.assertEqual(res["already_in_class"], 1)
            self.assertEqual(res["skipped_invalid"], 1)

            s1 = db.get_student("24110001")
            self.assertEqual(s1["profile_status"], "active")
            self.assertEqual(s1["sample_count"], 1)
            self.assertEqual(s1["classes"], ["CLASS_OLD", "XLAS_2026"])

            s2 = db.get_student("24110002")
            self.assertEqual(s2["profile_status"], "unregistered")
            self.assertEqual(s2["sample_count"], 0)
            self.assertEqual(s2["classes"], ["XLAS_2026"])

            # Mở buổi mới: SV đã import (chưa đăng ký mặt) vẫn có trong danh sách lớp để theo dõi vắng/có mặt
            sess_id, _ = db.create_session("XLAS_2026", class_id="XLAS_2026")
            roster = {r["student_id"]: r for r in db.get_session_roster_attendance(sess_id)}
            self.assertEqual(set(roster.keys()), {"24110001", "24110002"})
            self.assertEqual(roster["24110002"]["status"], "Chua diem danh")

            # Sau khi import thêm SV mới trong lúc buổi đang mở -> tự vào session_members
            res2 = db.import_class_roster_csv("XLAS_2026", "24110003;Le Van C")
            self.assertEqual(res2["created_new"], 1)
            roster_after = {r["student_id"]: r for r in db.get_session_roster_attendance(sess_id)}
            self.assertIn("24110003", roster_after)

    def test_presence_tracking_scenario_flags_and_full_session_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = AttendanceDB(root / "presence.db")
            for sid, name in (("S1", "Co mat & Cam thay"), ("S2", "Check-in khong thay Cam"), ("S3", "Co tren Cam chua check-in")):
                db.upsert_student(sid, name, "XLAS_01", "active")

            sess_id, _ = db.create_session("XLAS_01", class_id="XLAS_01")
            db.mark_attendance(sess_id, "S1", 0.91, "Co mat", "mobile_1to1")
            db.mark_attendance(sess_id, "S2", 0.88, "Co mat", "mobile_1to1")

            db.accumulate_session_presence(
                sess_id,
                [
                    {"student_id": "S1", "presence_sec": 12.0, "facing_sec": 8.0, "head_down_sec": 2.0, "off_task_sec": 2.0},
                    {"student_id": "S3", "presence_sec": 15.0, "facing_sec": 15.0, "head_down_sec": 0.0, "off_task_sec": 0.0},
                ],
            )
            db.finish_session(sess_id, max_people=3, avg_people=2.5)

            roster = {r["student_id"]: r for r in db.get_session_roster_attendance(sess_id)}
            self.assertEqual(roster["S1"]["presence_seconds"], 12.0)
            self.assertEqual(roster["S1"]["off_task_seconds"], 2.0)
            self.assertAlmostEqual(roster["S1"]["focus_ratio_percent"], 83.3, places=1)
            self.assertEqual(roster["S1"]["scenario_flag"], "")

            self.assertEqual(roster["S2"]["scenario_flag"], "CHECKIN_KHONG_HIEN_DIEN_CAM")
            self.assertEqual(roster["S3"]["scenario_flag"], "CO_TREN_CAM_CHUA_CHECKIN")
            self.assertEqual(roster["S3"]["status"], "Vang")

            csv_path = db.export_session_csv(sess_id, "XLAS_01", root / "exports")
            with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
                rows = {r["mssv"]: r for r in csv.DictReader(f)}
            self.assertEqual(rows["S1"]["thoi_gian_co_mat_giay"], "12.0")
            self.assertEqual(rows["S1"]["thoi_gian_lam_rieng_giay"], "2.0")
            self.assertEqual(rows["S1"]["ty_le_tap_trung_tham_khao"], "83.3%")
            self.assertEqual(rows["S2"]["canh_bao_kich_ban"], "CHECKIN_KHONG_HIEN_DIEN_CAM")
            self.assertEqual(rows["S3"]["canh_bao_kich_ban"], "CO_TREN_CAM_CHUA_CHECKIN")

    def test_activity_mode_discussion_suppresses_side_turn_alerts(self):
        monitor = AttentionMonitor(activity_mode="discussion")
        tracks = [{"id": 1, "box": (0, 0, 100, 100), "student_id": "S1", "identity_conflicted": False}]
        turned = [{"center": (50, 50), "yaw": 48.0, "pitch": 0.0, "ear": 0.27}]

        monitor.update(tracks, turned, now=0.0)
        per_tr, summary = monitor.update(tracks, turned, now=10.0)
        self.assertEqual(per_tr[1]["status"], "facing")
        self.assertEqual(per_tr[1]["alert_text"], "THAO LUAN")
        self.assertEqual(summary["distracted"], 0)
        self.assertEqual(monitor.pop_emitted_episodes(), [])

        # Chuyển sang chế độ nghe giảng -> quay ngang kéo dài phải tạo episode
        monitor.set_activity_mode("lecture")
        monitor.update(tracks, turned, now=11.0)
        trig, _ = monitor.update(tracks, turned, now=16.0)
        self.assertTrue(trig[1]["new_inattentive_event"])
        self.assertEqual(len(monitor.pop_emitted_episodes()), 1)

    def test_class_semester_report_aggregates_multiple_sessions_and_exports_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = AttendanceDB(root / "class_report.db")
            db.upsert_student("SV1", "An", "XLAS_2026", "active")
            db.upsert_student("SV2", "Binh", "XLAS_2026", "active")

            s1, _ = db.create_session("XLAS_2026", class_id="XLAS_2026")
            db.mark_attendance(s1, "SV1", 0.90, "Co mat", "mobile_1to1")
            # Gửi theo từng nhịp 10s (<= ngưỡng chống nhiễu 15s/lần của accumulate_session_presence)
            for _ in range(6):
                db.accumulate_session_presence(
                    s1,
                    [{"student_id": "SV1", "presence_sec": 10.0, "facing_sec": 50.0 / 6.0, "head_down_sec": 5.0 / 6.0, "off_task_sec": 5.0 / 6.0}],
                )
            db.finish_session(s1, 2, 2.0)

            s2, _ = db.create_session("XLAS_2026", class_id="XLAS_2026")
            db.mark_attendance(s2, "SV1", 0.92, "Di muon", "mobile_1to1")
            for _ in range(12):
                db.accumulate_session_presence(
                    s2,
                    [{"student_id": "SV1", "presence_sec": 10.0, "facing_sec": 90.0 / 12.0, "head_down_sec": 10.0 / 12.0, "off_task_sec": 20.0 / 12.0}],
                )
            db.set_absence_excuse(s2, "SV2", excused=True, note="Benh")
            db.finish_session(s2, 2, 1.0)

            report = db.get_class_semester_report("XLAS_2026")
            by_id = {r["student_id"]: r for r in report["students"]}
            self.assertEqual(by_id["SV1"]["total_sessions"], 2)
            self.assertEqual(by_id["SV1"]["present_sessions"], 1)
            self.assertEqual(by_id["SV1"]["late_sessions"], 1)
            self.assertEqual(by_id["SV1"]["attendance_rate_percent"], 100.0)
            self.assertEqual(by_id["SV1"]["total_presence_seconds"], 180.0)
            self.assertEqual(by_id["SV1"]["total_off_task_seconds"], 25.0)
            self.assertAlmostEqual(by_id["SV1"]["focus_rate_percent"], 86.1, places=1)

            self.assertEqual(by_id["SV2"]["absent_sessions"], 1)
            self.assertEqual(by_id["SV2"]["excused_sessions"], 1)
            self.assertEqual(by_id["SV2"]["attendance_rate_percent"], 50.0)

            out_csv = db.export_class_report_csv("XLAS_2026", root / "exports")
            self.assertIsNotNone(out_csv)
            with out_csv.open("r", encoding="utf-8-sig", newline="") as f:
                csv_rows = list(csv.DictReader(f))
            self.assertEqual(len(csv_rows), 2)
            self.assertEqual(csv_rows[0]["mssv"], "SV1")
            self.assertEqual(csv_rows[0]["tong_thoi_gian_co_mat_phut"], "3.0")
            self.assertEqual(csv_rows[0]["ty_le_tap_trung_tham_khao"], "86.1%")


if __name__ == "__main__":
    unittest.main()
