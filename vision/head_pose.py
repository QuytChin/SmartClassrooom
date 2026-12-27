"""Ước lượng hướng đầu & mắt (MediaPipe FaceLandmarker + solvePnP + EAR)
và gom quan sát hành vi thành từng đợt (episode) độc lập với danh tính/điểm danh.

Nguyên tắc:
- Nhãn mô tả quan sát thuần túy: HUONG CAMERA, QUAY NGANG, CUI DAU, NHAM MAT KEO DAI, KHONG DU DU LIEU.
- Cúi đầu có thể là ghi chép -> KHÔNG mặc định là hành vi lệch hướng cần cảnh báo.
- Chớp mắt bình thường (< 1.5s) không tạo cảnh báo; nhắm mắt kéo dài chỉ mô tả quan sát, không kết luận ngủ.
- Thời gian unknown (mất pose) KHÔNG được cộng vào thời lượng hành vi, nhưng mất pose ngắn (<= 1.2s)
  không làm reset toàn bộ timer vô điều kiện (hysteresis).
- Có hồi phục hysteresis (0.8s) và cooldown giữa hai đợt liên tiếp để không spam sự kiện mỗi vài giây.
- Không gắn sự kiện theo tên khi danh tính chưa xác nhận, đang xung đột hoặc đang nghi giả mạo.
"""

import math
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

from config import (
    FACE_LANDMARKER_PATH,
    HEAD_DOWN_THRESHOLD_DEGREES,
    HEAD_TURN_THRESHOLD_DEGREES,
    HEAD_UP_THRESHOLD_DEGREES,
    INATTENTIVE_AFTER_SECONDS,
    TRACK_MAX_MISSING_SECONDS,
    WARNING_AFTER_SECONDS,
)

CLOSED_EYE_EAR_THRESHOLD = 0.195
NORMAL_BLINK_IGNORE_SECONDS = 1.2
POSE_LOSS_GRACE_SECONDS = 1.2
RECOVERY_HYSTERESIS_SECONDS = 0.8
EPISODE_COOLDOWN_SECONDS = 12.0


def _wrap_angle_deg(angle: float) -> float:
    """Đưa góc Euler bị nhảy quanh ±180° về miền [-90°, +90°] quanh tư thế nhìn thẳng."""
    while angle > 90.0:
        angle -= 180.0
    while angle < -90.0:
        angle += 180.0
    return angle


class HeadPoseEstimator:
    """Ước lượng góc quay ngang (Yaw), cúi/ngẩng (Pitch) và độ mở mắt (EAR)."""

    LANDMARK_INDICES = (1, 152, 33, 263, 61, 291)
    LEFT_EYE_EAR_IDX = (33, 160, 158, 133, 153, 144)
    RIGHT_EYE_EAR_IDX = (362, 385, 387, 263, 373, 380)
    MODEL_POINTS = np.array(
        [
            (0.0, 0.0, 0.0),
            (0.0, 330.0, -65.0),
            (-225.0, -170.0, -135.0),
            (225.0, -170.0, -135.0),
            (-150.0, 150.0, -125.0),
            (150.0, 150.0, -125.0),
        ],
        dtype=np.float64,
    )

    def __init__(self, mode: str = "video", model_path: Path = FACE_LANDMARKER_PATH):
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy model FaceLandmarker: {model_path}")

        self.mode = mode
        running_mode = (
            mp.tasks.vision.RunningMode.VIDEO
            if mode == "video"
            else mp.tasks.vision.RunningMode.IMAGE
        )
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=running_mode,
            num_faces=60,
            min_face_detection_confidence=0.3,
            min_face_presence_confidence=0.3,
        )
        self.landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self._last_timestamp_ms = 0

    def close(self) -> None:
        if self.landmarker is not None:
            self.landmarker.close()
            self.landmarker = None

    @staticmethod
    def _eye_aspect_ratio(landmarks, indices, w: int, h: int) -> float:
        pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in indices]
        v1 = math.hypot(pts[1][0] - pts[5][0], pts[1][1] - pts[5][1])
        v2 = math.hypot(pts[2][0] - pts[4][0], pts[2][1] - pts[4][1])
        horiz = max(math.hypot(pts[0][0] - pts[3][0], pts[0][1] - pts[3][1]), 1e-6)
        return (v1 + v2) / (2.0 * horiz)

    def process(self, rgb_frame: np.ndarray, timestamp_ms: Optional[int] = None) -> List[dict]:
        h, w = rgb_frame.shape[:2]
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        if self.mode == "video":
            ts = int(timestamp_ms) if timestamp_ms is not None else self._last_timestamp_ms + 1
            if ts <= self._last_timestamp_ms:
                ts = self._last_timestamp_ms + 1
            self._last_timestamp_ms = ts
            result = self.landmarker.detect_for_video(mp_image, ts)
        else:
            result = self.landmarker.detect(mp_image)

        focal_length = float(max(w, h))
        camera_matrix = np.array(
            [
                [focal_length, 0.0, w / 2.0],
                [0.0, focal_length, h / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        faces = []
        for landmarks in result.face_landmarks:
            image_points = np.array(
                [
                    (landmarks[idx].x * w, landmarks[idx].y * h)
                    for idx in self.LANDMARK_INDICES
                ],
                dtype=np.float64,
            )
            ok, rvec, _ = cv2.solvePnP(
                self.MODEL_POINTS,
                image_points,
                camera_matrix,
                dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if not ok:
                continue

            rmat, _ = cv2.Rodrigues(rvec)
            angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
            pitch = _wrap_angle_deg(float(angles[0]))
            yaw = _wrap_angle_deg(float(angles[1]))

            cx = float(np.mean(image_points[:, 0]))
            cy = float(np.mean(image_points[:, 1]))
            ear_left = self._eye_aspect_ratio(landmarks, self.LEFT_EYE_EAR_IDX, w, h)
            ear_right = self._eye_aspect_ratio(landmarks, self.RIGHT_EYE_EAR_IDX, w, h)
            ear = (ear_left + ear_right) * 0.5
            faces.append({"center": (cx, cy), "yaw": yaw, "pitch": pitch, "ear": ear})
        return faces


def match_poses_one_to_one(tracks: List[dict], pose_faces: List[dict]) -> Dict[int, dict]:
    """Ghép 1-1 giữa track khuôn mặt và kết quả HeadPose."""
    candidates: List[Tuple[float, int, int]] = []
    for track in tracks:
        tid = track["id"]
        x1, y1, x2, y2 = track["box"]
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        diag = max(math.hypot(x2 - x1, y2 - y1), 1.0)
        for f_idx, face in enumerate(pose_faces):
            fx, fy = face["center"]
            if x1 <= fx <= x2 and y1 <= fy <= y2:
                dist = math.hypot(fx - cx, fy - cy) / diag
                candidates.append((dist, tid, f_idx))

    candidates.sort(key=lambda item: item[0])
    used_tracks = set()
    used_faces = set()
    matched: Dict[int, dict] = {}
    for _, tid, f_idx in candidates:
        if tid in used_tracks or f_idx in used_faces:
            continue
        used_tracks.add(tid)
        used_faces.add(f_idx)
        matched[tid] = pose_faces[f_idx]
    return matched


class AttentionMonitor:
    """Theo dõi quan sát hướng đầu & mắt theo từng đợt (episode) có hysteresis và cooldown."""

    def __init__(
        self,
        pose_loss_grace_sec: float = POSE_LOSS_GRACE_SECONDS,
        recovery_hysteresis_sec: float = RECOVERY_HYSTERESIS_SECONDS,
        cooldown_sec: float = EPISODE_COOLDOWN_SECONDS,
        activity_mode: str = "lecture",
    ):
        self.states: Dict[int, dict] = {}
        self.pose_loss_grace_sec = float(pose_loss_grace_sec)
        self.recovery_hysteresis_sec = float(recovery_hysteresis_sec)
        self.cooldown_sec = float(cooldown_sec)
        self.activity_mode = "lecture"
        self.set_activity_mode(activity_mode)
        self._pending_emits: List[dict] = []

    def set_activity_mode(self, mode: str) -> None:
        cleaned = (mode or "lecture").strip().lower()
        if cleaned not in {"lecture", "seatwork", "discussion"}:
            cleaned = "lecture"
        self.activity_mode = cleaned

    def reset(self) -> None:
        self.states.clear()
        self._pending_emits.clear()

    @staticmethod
    def classify_pose(yaw: float, pitch: float, ear: Optional[float] = None) -> Tuple[str, Optional[str]]:
        """Phân loại quan sát thuần hình học. Cúi đầu được tách riêng khỏi hành vi cảnh báo."""
        if abs(yaw) > HEAD_TURN_THRESHOLD_DEGREES:
            return "distracted", "QUAY NGANG"
        if pitch < HEAD_DOWN_THRESHOLD_DEGREES:
            return "head_down", "CUI DAU"
        if pitch > HEAD_UP_THRESHOLD_DEGREES:
            return "distracted", "NGANG CAO"
        return "facing", None

    def _finalize_episode(self, tid: int, state: dict) -> None:
        """Chốt tổng thời lượng thực của episode đã vượt ngưỡng khi kết thúc/đổi buổi/mất track."""
        if (
            state.get("event_counted")
            and state.get("episode_id")
            and state.get("episode_student_id")
            and float(state.get("active_duration", 0.0)) >= INATTENTIVE_AFTER_SECONDS
        ):
            self._pending_emits.append(
                {
                    "event_id": state["episode_id"],
                    "student_id": state["episode_student_id"],
                    "track_id": int(tid),
                    "event_type": f"QUAN SAT: {state.get('episode_reason') or 'QUAY NGANG'}",
                    "duration_sec": round(float(state["active_duration"]), 1),
                    "is_final": True,
                }
            )
        state["active_duration"] = 0.0
        state["episode_reason"] = None
        state["episode_id"] = None
        state["episode_student_id"] = None
        state["event_counted"] = False
        state["unknown_gap"] = 0.0
        state["recovery_accum"] = 0.0

    def flush_open_episodes(self) -> List[dict]:
        """Chốt tất cả các episode đang mở (gọi khi đổi buổi, đổi camera hoặc tắt ứng dụng)."""
        for tid, st in list(self.states.items()):
            self._finalize_episode(tid, st)
        flushed = list(self._pending_emits)
        self._pending_emits.clear()
        self.states.clear()
        return flushed

    def pop_emitted_episodes(self) -> List[dict]:
        emitted = list(self._pending_emits)
        self._pending_emits.clear()
        return emitted

    def update(
        self,
        tracks: List[dict],
        pose_faces: List[dict],
        now: float,
    ) -> Tuple[Dict[int, dict], dict]:
        matched = match_poses_one_to_one(tracks, pose_faces)
        per_track: Dict[int, dict] = {}
        summary = {"facing": 0, "head_down": 0, "distracted": 0, "unknown": 0, "alerts": 0}
        visible_ids = set()

        for track in tracks:
            tid = track["id"]
            visible_ids.add(tid)
            # Chỉ gắn tên sinh viên vào episode khi danh tính đã xác nhận, không xung đột, không nghi giả mạo
            confirmed_sid = (
                track.get("student_id")
                if (
                    track.get("student_id")
                    and not track.get("identity_conflicted", False)
                    and not track.get("suspected_spoof", False)
                )
                else None
            )

            state = self.states.setdefault(
                tid,
                {
                    "last_update": now,
                    "last_seen": now,
                    "bound_student_id": confirmed_sid,
                    "active_duration": 0.0,
                    "episode_reason": None,
                    "episode_id": None,
                    "episode_student_id": None,
                    "event_counted": False,
                    "unknown_gap": 0.0,
                    "recovery_accum": 0.0,
                    "eyes_closed_duration": 0.0,
                    "cooldown_until": float("-inf"),
                },
            )
            raw_dt = max(0.0, now - state["last_update"])
            # Nếu là lần chuyển tiếp đầu tiên hoặc dt bình thường giữ nguyên; giới hạn trường hợp treo máy quá lâu
            dt = min(raw_dt, 10.0)
            state["last_update"] = now
            state["last_seen"] = now

            # Nếu danh tính của track bị thay đổi hoặc rơi vào xung đột -> hủy episode cũ, không gán nhầm tên
            if state["bound_student_id"] is not None and confirmed_sid != state["bound_student_id"]:
                state["active_duration"] = 0.0
                state["episode_reason"] = None
                state["episode_id"] = None
                state["episode_student_id"] = None
                state["event_counted"] = False
                state["unknown_gap"] = 0.0
                state["recovery_accum"] = 0.0
                state["eyes_closed_duration"] = 0.0
            state["bound_student_id"] = confirmed_sid

            face = matched.get(tid)
            if face is None:
                summary["unknown"] += 1
                # KHÔNG cộng thời gian unknown vào active_duration; giữ grace ngắn để không mất timer vì hụt 1-2 frame
                if state["active_duration"] > 0.0:
                    state["unknown_gap"] += dt
                    if state["unknown_gap"] > self.pose_loss_grace_sec:
                        if state["event_counted"]:
                            state["cooldown_until"] = now + self.cooldown_sec
                        self._finalize_episode(tid, state)
                state["eyes_closed_duration"] = 0.0
                per_track[tid] = {
                    "status": "unknown",
                    "reason": None,
                    "alert_level": None,
                    "alert_text": "KHONG DU DU LIEU",
                    "yaw": None,
                    "pitch": None,
                    "new_inattentive_event": False,
                    "observed_duration_sec": round(state["active_duration"], 2),
                    "delta_inattentive_sec": 0.0,
                    "episode_id": state["episode_id"],
                }
                continue

            # Có pose mới hợp lệ -> xóa khoảng trễ unknown ngắn
            state["unknown_gap"] = 0.0
            ear = face.get("ear")
            if ear is not None and float(ear) <= CLOSED_EYE_EAR_THRESHOLD:
                state["eyes_closed_duration"] += dt
            else:
                state["eyes_closed_duration"] = 0.0

            status, reason = self.classify_pose(face["yaw"], face["pitch"], ear)
            # Nhắm mắt kéo dài (> 1.2s, vượt xa một lần chớp mắt tự nhiên ~0.2-0.4s)
            if state["eyes_closed_duration"] >= NORMAL_BLINK_IGNORE_SECONDS:
                status = "distracted"
                reason = "NHAM MAT KEO DAI"
            elif self.activity_mode == "discussion" and status == "distracted" and reason in {"QUAY NGANG", "NGANG CAO"}:
                # Trong chế độ thảo luận nhóm, quay ngang trao đổi không bị tính là làm việc riêng
                status = "facing"
                reason = "THAO LUAN"

            alert_level = None
            new_event = False
            delta_inattentive = 0.0

            if status == "distracted":
                summary["distracted"] += 1
                state["recovery_accum"] = 0.0
                # Nếu bắt đầu đợt mới thì khởi tạo active_duration (kể cả khi dt=0 ở frame đầu, chờ frame kế tiếp cộng dt)
                if state["episode_reason"] is None:
                    state["episode_reason"] = reason
                    state["active_duration"] = dt
                else:
                    state["active_duration"] += dt
                    if reason == "NHAM MAT KEO DAI":
                        state["episode_reason"] = reason

                duration = state["active_duration"]
                eff_reason = state["episode_reason"] or reason or "QUAY NGANG"

                if duration >= INATTENTIVE_AFTER_SECONDS:
                    alert_level = "prolonged_direction"
                    alert_text = f"QUAN SAT KEO DAI: {eff_reason}"
                    summary["alerts"] += 1
                    delta_inattentive = dt
                    if not state["event_counted"] and now >= state["cooldown_until"]:
                        new_event = True
                        state["event_counted"] = True
                        state["episode_id"] = uuid.uuid4().hex
                        state["episode_student_id"] = confirmed_sid
                        if confirmed_sid is not None:
                            self._pending_emits.append(
                                {
                                    "event_id": state["episode_id"],
                                    "student_id": confirmed_sid,
                                    "track_id": int(tid),
                                    "event_type": f"QUAN SAT: {eff_reason}",
                                    "duration_sec": round(duration, 1),
                                    "is_final": False,
                                }
                            )
                elif duration >= WARNING_AFTER_SECONDS:
                    alert_level = "warning"
                    alert_text = eff_reason
                    summary["alerts"] += 1
                else:
                    alert_text = eff_reason

                per_track[tid] = {
                    "status": "distracted",
                    "reason": eff_reason,
                    "alert_level": alert_level,
                    "alert_text": alert_text,
                    "yaw": face["yaw"],
                    "pitch": face["pitch"],
                    "new_inattentive_event": new_event,
                    "observed_duration_sec": duration,
                    "delta_inattentive_sec": delta_inattentive,
                    "episode_id": state["episode_id"],
                }
            else:
                # Cúi đầu ghi chép, thảo luận hoặc hướng bảng/camera -> KHÔNG phải hành vi cảnh báo
                if status == "head_down":
                    summary["head_down"] += 1
                    summary["facing"] += 1
                    alert_text = "CUI DAU"
                elif reason == "THAO LUAN":
                    summary["facing"] += 1
                    alert_text = "THAO LUAN"
                else:
                    summary["facing"] += 1
                    alert_text = "HUONG CAMERA"

                if state["active_duration"] > 0.0:
                    state["recovery_accum"] += dt
                    if state["recovery_accum"] >= self.recovery_hysteresis_sec:
                        if state["event_counted"]:
                            state["cooldown_until"] = now + self.cooldown_sec
                        self._finalize_episode(tid, state)

                per_track[tid] = {
                    "status": "facing" if status == "facing" else "head_down",
                    "reason": reason,
                    "alert_level": None,
                    "alert_text": alert_text,
                    "yaw": face["yaw"],
                    "pitch": face["pitch"],
                    "new_inattentive_event": False,
                    "observed_duration_sec": 0.0,
                    "delta_inattentive_sec": 0.0,
                    "episode_id": None,
                }

        # Track hết hạn -> chốt episode đang mở trước khi xóa state
        for tid, st in list(self.states.items()):
            if tid not in visible_ids and now - st["last_seen"] > TRACK_MAX_MISSING_SECONDS:
                self._finalize_episode(tid, st)
                del self.states[tid]

        return per_track, summary
