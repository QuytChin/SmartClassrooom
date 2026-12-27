"""Kiểm thử phân giải danh tính toàn cục (chống 1 tên trên 2 track), episode hành vi và công cụ đánh giá."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from config import ATTENDANCE_CONFIRM_FRAMES, INATTENTIVE_AFTER_SECONDS, TRACK_MAX_MISSING_SECONDS
from database.attendance_db import AttendanceDB
from evaluation.ablate_face_preprocessing import (
    evaluate_ablation,
    init_ablation_templates,
    validate_no_leakage,
)
from evaluation.evaluate_identity_pad import evaluate_trials, init_trial_template
from vision.head_pose import AttentionMonitor
from vision.liveness import ClassroomLivenessTracker
from vision.tracker import PersonTracker, arbitrate_track_identities, update_identity


class IdentityArbitrationAndEpisodeTests(unittest.TestCase):
    def test_global_arbitration_keeps_established_owner_over_weak_second_track(self):
        tracker = PersonTracker()
        dets = [
            {"box": (10, 10, 110, 110), "score": 0.95, "raw": object()},
            {"box": (300, 10, 400, 110), "score": 0.92, "raw": object()},
        ]
        tracker.update(dets, now=1.0)
        tracks = tracker.update(dets, now=1.2)
        t1, t2 = tracks[0], tracks[1]

        # Track 1 tích lũy 7 lần nhận diện rõ nét cho SV01
        for step in range(7):
            update_identity(t1["ref"], "SV01", "Nguyen An", 0.78, ATTENDANCE_CONFIRM_FRAMES,
                            now=1.0 + step * 0.2, sharpness=65.0)
        arbitrate_track_identities(tracks, valid_gallery_ids={"SV01"}, now=2.4)
        self.assertEqual(t1["student_id"], "SV01")

        # Track 2 mới vừa đạt ngưỡng 4 frame với similarity cao hơn chút ở 1 frame nhưng bằng chứng tích lũy kém xa
        for step in range(ATTENDANCE_CONFIRM_FRAMES):
            update_identity(t2["ref"], "SV01", "Nguyen An", 0.81, ATTENDANCE_CONFIRM_FRAMES,
                            now=0.2 + step * 0.1, sharpness=25.0)
        arbitrate_track_identities(tracks, valid_gallery_ids={"SV01"}, now=2.5)

        owners = [t["id"] for t in tracks if t["student_id"] == "SV01"]
        self.assertEqual(owners, [t1["id"]])
        self.assertIsNone(t2["student_id"])
        self.assertTrue(t2["identity_conflicted"])

    def test_ambiguous_crossing_revokes_both_tracks_and_pauses_behavior_attribution(self):
        tracker = PersonTracker()
        dets = [
            {"box": (50, 50, 150, 150), "score": 0.9, "raw": object()},
            {"box": (60, 55, 160, 155), "score": 0.9, "raw": object()},
        ]
        tracker.update(dets, now=1.0)
        tracks = tracker.update(dets, now=1.2)
        for tr in tracks:
            for _ in range(ATTENDANCE_CONFIRM_FRAMES):
                update_identity(tr["ref"], "SV_SAME", "Tran Binh", 0.75, ATTENDANCE_CONFIRM_FRAMES,
                                now=1.2, sharpness=45.0)

        # Hai track có bằng chứng ngang nhau -> không bên nào được giữ tên chính thức, cả hai vào trạng thái conflicted
        arbitrate_track_identities(tracks, valid_gallery_ids={"SV_SAME"}, now=1.2)
        self.assertIsNone(tracks[0]["student_id"])
        self.assertIsNone(tracks[1]["student_id"])
        self.assertTrue(tracks[0]["identity_conflicted"])
        self.assertTrue(tracks[1]["identity_conflicted"])

        # Trong lúc xung đột, quay ngang kéo dài cũng KHÔNG được ghi sự kiện hành vi theo tên sinh viên
        monitor = AttentionMonitor()
        poses = [
            {"center": (100, 100), "yaw": 48.0, "pitch": 0.0, "ear": 0.28},
            {"center": (110, 105), "yaw": 48.0, "pitch": 0.0, "ear": 0.28},
        ]
        monitor.update(tracks, poses, now=1.2)
        monitor.update(tracks, poses, now=1.2 + INATTENTIVE_AFTER_SECONDS + 1.0)
        self.assertEqual(monitor.pop_emitted_episodes(), [])

    def test_expired_track_and_revoked_gallery_profile_release_identity(self):
        tracker = PersonTracker()
        det = [{"box": (20, 20, 120, 120), "score": 0.95, "raw": object()}]
        tracker.update(det, now=0.0)
        tracks = tracker.update(det, now=0.2)
        for _ in range(ATTENDANCE_CONFIRM_FRAMES):
            update_identity(tracks[0]["ref"], "SV99", "Le Cuong", 0.85, ATTENDANCE_CONFIRM_FRAMES, now=0.2)
        arbitrate_track_identities(tracks, valid_gallery_ids={"SV99"}, now=0.2)
        self.assertEqual(tracks[0]["student_id"], "SV99")

        # Hồ sơ bị thu hồi/hủy duyệt trên Dashboard -> xóa tên ngay
        arbitrate_track_identities(tracks, valid_gallery_ids=set(), now=0.5)
        self.assertIsNone(tracks[0]["student_id"])

        # Track biến mất quá TRACK_MAX_MISSING_SECONDS -> track mới không kế thừa khóa cũ
        after_expiry = tracker.update(det, now=0.5 + TRACK_MAX_MISSING_SECONDS + 1.0)
        self.assertNotEqual(after_expiry[0]["id"], tracks[0]["id"])
        self.assertIsNone(after_expiry[0]["student_id"])

    def test_not_blinking_on_classroom_camera_is_not_flagged_as_spoof(self):
        liveness = ClassroomLivenessTracker()
        blank = np.full((360, 640, 3), 120, dtype=np.uint8)
        tracks = [{"id": 1, "box": (100, 100, 220, 240), "detected": True, "student_id": "SV01"}]
        for step in range(15):
            res = liveness.update(
                blank,
                tracks,
                {1: {"center": (160, 170), "yaw": 0.0, "pitch": 0.0, "ear": 0.28}},
                now=float(step) * 0.5,
            )
        self.assertFalse(res[1]["is_spoof"])

    def test_head_down_and_normal_blink_do_not_create_behavior_alerts(self):
        monitor = AttentionMonitor()
        tracks = [{"id": 1, "box": (0, 0, 100, 100), "student_id": "SV01", "identity_conflicted": False}]

        # Cúi đầu ghi bài suốt 10 giây -> status 'head_down', 0 sự kiện cảnh báo
        monitor.update(tracks, [{"center": (50, 50), "yaw": 0.0, "pitch": -30.0, "ear": 0.26}], now=0.0)
        per_tr, summary = monitor.update(
            tracks, [{"center": (50, 50), "yaw": 0.0, "pitch": -30.0, "ear": 0.26}], now=10.0
        )
        self.assertEqual(per_tr[1]["status"], "head_down")
        self.assertEqual(per_tr[1]["alert_text"], "CUI DAU")
        self.assertEqual(summary["distracted"], 0)
        self.assertEqual(monitor.pop_emitted_episodes(), [])

        # Chớp mắt bình thường 0.35s -> không cảnh báo
        monitor.update(tracks, [{"center": (50, 50), "yaw": 0.0, "pitch": 0.0, "ear": 0.14}], now=10.35)
        per_blink, _ = monitor.update(
            tracks, [{"center": (50, 50), "yaw": 0.0, "pitch": 0.0, "ear": 0.27}], now=10.6
        )
        self.assertEqual(per_blink[1]["status"], "facing")
        self.assertEqual(monitor.pop_emitted_episodes(), [])

    def test_episode_excludes_unknown_time_updates_final_duration_idempotently_and_cools_down(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = AttendanceDB(Path(tmp) / "episodes.db")
            db.upsert_student("SV01", "Pham Dung", "XLAS", "active")
            sess_id, _ = db.create_session("XLAS")

            monitor = AttentionMonitor(pose_loss_grace_sec=1.2, recovery_hysteresis_sec=0.8, cooldown_sec=12.0)
            tracks = [{"id": 3, "box": (0, 0, 100, 100), "student_id": "SV01", "identity_conflicted": False}]
            turned = [{"center": (50, 50), "yaw": 45.0, "pitch": 0.0, "ear": 0.27}]
            facing = [{"center": (50, 50), "yaw": 0.0, "pitch": 0.0, "ear": 0.27}]

            # t=0 -> t=2.0: quay ngang 2.0s
            monitor.update(tracks, turned, now=0.0)
            monitor.update(tracks, turned, now=2.0)
            # t=2.0 -> t=2.7: mất pose (unknown 0.7s <= 1.2s grace) -> KHÔNG reset timer, KHÔNG cộng 0.7s
            unk, _ = monitor.update(tracks, [], now=2.7)
            self.assertAlmostEqual(unk[3]["observed_duration_sec"], 2.0, places=2)

            # t=2.7 -> t=5.2: quay ngang thêm 2.5s -> tổng active_duration = 4.5s (>= ngưỡng 4.0s)
            trig, _ = monitor.update(tracks, turned, now=5.2)
            self.assertTrue(trig[3]["new_inattentive_event"])
            self.assertAlmostEqual(trig[3]["observed_duration_sec"], 4.5, places=2)
            first_emits = monitor.pop_emitted_episodes()
            self.assertEqual(len(first_emits), 1)
            ep_id = first_emits[0]["event_id"]
            db.log_behavior_event(sess_id, first_emits[0]["event_type"], first_emits[0]["duration_sec"],
                                  student_id="SV01", track_id=3, event_id=ep_id)

            # t=5.2 -> t=8.2: tiếp tục quay ngang thêm 3.0s -> tổng active_duration = 7.5s
            monitor.update(tracks, turned, now=8.2)
            # Quay lại bảng 0.9s (>= 0.8s hysteresis) -> chốt episode với cùng event_id và duration=7.5s
            monitor.update(tracks, facing, now=9.1)
            final_emits = monitor.pop_emitted_episodes()
            self.assertEqual(len(final_emits), 1)
            self.assertEqual(final_emits[0]["event_id"], ep_id)
            self.assertAlmostEqual(final_emits[0]["duration_sec"], 7.5, places=1)

            # Ghi bản chốt + thử retry 2 lần cùng event_id -> DB vẫn chỉ có ĐÚNG 1 đợt với tổng 7.5s!
            db.log_behavior_event(sess_id, final_emits[0]["event_type"], final_emits[0]["duration_sec"],
                                  student_id="SV01", track_id=3, event_id=ep_id)
            db.log_behavior_event(sess_id, final_emits[0]["event_type"], final_emits[0]["duration_sec"],
                                  student_id="SV01", track_id=3, event_id=ep_id)

            summary = db.get_behavior_summary_by_student(sess_id, "XLAS")
            self.assertEqual(len(summary), 1)
            self.assertEqual(summary[0]["episode_count"], 1)
            self.assertAlmostEqual(summary[0]["total_duration_sec"], 7.5, places=1)

            # Trong thời gian cooldown (t=9.5..14.5 < 9.1 + 12.0s), quay ngang lại không spam thêm episode mới
            monitor.update(tracks, turned, now=9.5)
            monitor.update(tracks, turned, now=14.5)
            self.assertEqual(monitor.pop_emitted_episodes(), [])

    def test_evaluation_tools_separate_pad_vs_biometric_and_reject_split_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trials_csv = init_trial_template(root / "trials.csv")
            empty_res = evaluate_trials(trials_csv)
            self.assertEqual(empty_res["status"], "CHƯA ĐO")

            # Ghi 4 phép thử: 2 genuine (1 pass, 1 fail ở bước PAD), 1 impostor (bị từ chối), 1 screen_attack (bị chặn)
            with trials_csv.open("a", newline="", encoding="utf-8-sig") as f:
                f.write("1,S1,U1,U1,genuine,sang_thuong,0.6,none,1,1,0.82,1,1,210,\n")
                f.write("2,S1,U1,U1,genuine,thieu_sang,0.6,thick_frame,1,1,0.79,0,0,240,miss blink\n")
                f.write("3,S1,U9,U1,impostor,sang_thuong,0.6,none,1,0,0.21,1,0,195,\n")
                f.write("4,S1,U1,U1,screen_attack,sang_thuong,0.5,none,1,1,0.80,0,0,180,bezel blocked\n")

            res = evaluate_trials(trials_csv)
            self.assertEqual(res["status"], "ĐÃ ĐO")
            self.assertEqual(res["biometric"]["bio_frr"], 0.0)
            self.assertEqual(res["pad"]["bpcer_on_matched_genuine"], 0.5)
            self.assertEqual(res["pad"]["apcer_overall"], 0.0)
            self.assertEqual(res["end_to_end"]["system_frr_genuine"], 0.5)

            # Kiểm tra chống leakage giữa gallery và probe trong ablation tool
            init_ablation_templates(root / "ablation")
            with self.assertRaises(ValueError):
                validate_no_leakage(
                    [{"image_path": "a/1.jpg", "subject_id": "U1", "session_group": "vid_morning"}],
                    [{"image_path": "b/2.jpg", "subject_id": "U1", "session_group": "vid_morning"}],
                )

            # Chạy 4 biến thể tiền xử lý trên engine giả lập không leakage
            class DummyEngine:
                cosine_threshold = 0.5

                def detect_faces(self, img):
                    return [{"raw": np.ones((1,), dtype=np.float32)}] if img.mean() > 20 else []

                def align_and_extract(self, img, _raw):
                    return img, np.array([1.0, 0.0], dtype=np.float32)

                def match_embedding(self, _emb, gallery):
                    sid = next(iter(gallery.keys()), None)
                    return (sid, sid, 0.9) if sid else (None, "Unknown", 0.0)

            ablation_res = evaluate_ablation(
                gallery_rows=[{"image_path": "g1.jpg", "subject_id": "U1", "session_group": "sess_A"}],
                probe_rows=[{
                    "image_path": "p1.jpg", "subject_id": "U1", "is_registered": "1",
                    "session_group": "sess_B", "split": "test",
                }],
                image_loader=lambda _p: np.full((64, 64, 3), 60, dtype=np.uint8),
                face_engine=DummyEngine(),
                threshold=0.5,
                split="test",
            )
            self.assertEqual(ablation_res["status"], "ĐÃ ĐO")
            self.assertEqual(
                set(ablation_res["variants"].keys()),
                {"original", "gamma_only", "clahe_only", "adaptive_pipeline"},
            )


if __name__ == "__main__":
    unittest.main()
