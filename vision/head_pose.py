"""Estimate head orientation (MediaPipe FaceLandmarker + normalized solvePnP angles)
and track orientation observations independently for each visible track.
"""

import math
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


def _wrap_angle_deg(angle: float) -> float:
    """Đưa góc Euler bị nhảy quanh ±180° về miền [-90°, +90°] quanh tư thế nhìn thẳng."""
    while angle > 90.0:
        angle -= 180.0
    while angle < -90.0:
        angle += 180.0
    return angle


class HeadPoseEstimator:
    """Ước lượng góc quay ngang (Yaw) và cúi/ngẩng (Pitch) bằng 6 điểm 3D-2D solvePnP.

    Tách riêng 2 chế độ MediaPipe:
    - mode="video": dùng cho camera realtime, tự quản lý timestamp tăng nghiêm ngặt.
    - mode="image": dùng cho ảnh chụp / nạp ảnh độc lập (khắc phục lỗi SR-21).
    """

    # 6 điểm mốc chuẩn: chóp mũi, cằm, khóe mắt trái/phải, khóe miệng trái/phải
    LANDMARK_INDICES = (1, 152, 33, 263, 61, 291)
    # 6 điểm viền mắt trái & phải để tính chỉ số EAR (Eye Aspect Ratio) chống ảnh tĩnh
    LEFT_EYE_EAR_IDX = (33, 160, 158, 133, 153, 144)
    RIGHT_EYE_EAR_IDX = (362, 385, 387, 263, 373, 380)
    MODEL_POINTS = np.array(
        [
            (0.0, 0.0, 0.0),          # Chóp mũi
            (0.0, 330.0, -65.0),      # Cằm (+Y hướng xuống theo ảnh OpenCV)
            (-225.0, -170.0, -135.0), # Khóe mắt trái
            (225.0, -170.0, -135.0),  # Khóe mắt phải
            (-150.0, 150.0, -125.0),  # Khóe miệng trái
            (150.0, 150.0, -125.0),   # Khóe miệng phải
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
        """Trả về danh sách khuôn mặt kèm tâm (x, y) và góc (yaw, pitch) đã chuẩn hóa."""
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
            # angles = (pitch_x, yaw_y, roll_z) theo độ; chuẩn hóa về [-90°, +90°]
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
    """Ghép 1-1 giữa track khuôn mặt và kết quả HeadPose (khắc phục lỗi SR-05)."""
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
    """Theo dõi hướng đầu với ba trạng thái quan sát:
    - 'facing': Đang hướng bảng / camera
    - 'distracted': Đầu quay ngang / cúi xuống / ngẩng lên
    - 'unknown': Không thấy mặt rõ (không cộng nhầm vào hướng bảng — sửa SR-04)
    """

    def __init__(self):
        self.states: Dict[int, dict] = {}

    def reset(self) -> None:
        self.states.clear()

    @staticmethod
    def classify_pose(yaw: float, pitch: float) -> Tuple[str, Optional[str]]:
        if abs(yaw) > HEAD_TURN_THRESHOLD_DEGREES:
            return "distracted", "QUAY NGANG"
        if pitch < HEAD_DOWN_THRESHOLD_DEGREES:
            return "distracted", "CUI DAU"
        if pitch > HEAD_UP_THRESHOLD_DEGREES:
            return "distracted", "NGANG CAO"
        return "facing", None

    def update(
        self,
        tracks: List[dict],
        pose_faces: List[dict],
        now: float,
    ) -> Tuple[Dict[int, dict], dict]:
        """Cập nhật trạng thái tập trung cho từng track.

        Trả về:
        - per_track: {track_id: {status, reason, alert_level, alert_text, yaw, pitch,
                                 new_inattentive_event, observed_duration_sec,
                                 delta_inattentive_sec}}
        - summary: {'facing': int, 'distracted': int, 'unknown': int, 'alerts': int}
        """
        matched = match_poses_one_to_one(tracks, pose_faces)
        per_track: Dict[int, dict] = {}
        summary = {"facing": 0, "distracted": 0, "unknown": 0, "alerts": 0}
        visible_ids = set()

        for track in tracks:
            tid = track["id"]
            visible_ids.add(tid)
            state = self.states.setdefault(
                tid,
                {
                    "bad_since": None,
                    "last_update": now,
                    "last_seen": now,
                    "event_counted": False,
                },
            )
            dt = max(0.0, min(1.0, now - state["last_update"]))
            state["last_update"] = now
            state["last_seen"] = now

            face = matched.get(tid)
            if face is None:
                state["bad_since"] = None
                state["event_counted"] = False
                summary["unknown"] += 1
                per_track[tid] = {
                    "status": "unknown",
                    "reason": None,
                    "alert_level": None,
                    "alert_text": "CHUA RO",
                    "yaw": None,
                    "pitch": None,
                    "new_inattentive_event": False,
                    "observed_duration_sec": 0.0,
                    "delta_inattentive_sec": 0.0,
                }
                continue

            status, reason = self.classify_pose(face["yaw"], face["pitch"])
            alert_level = None
            alert_text = "HUONG CAMERA"
            new_event = False
            delta_inattentive = 0.0
            observed_duration = 0.0

            if status == "distracted":
                summary["distracted"] += 1
                if state["bad_since"] is None:
                    state["bad_since"] = now
                    state["event_counted"] = False
                duration = now - state["bad_since"]
                observed_duration = duration
                if duration >= INATTENTIVE_AFTER_SECONDS:
                    alert_level = "prolonged_direction"
                    alert_text = f"HUONG DAU LECH LAU: {reason}"
                    summary["alerts"] += 1
                    delta_inattentive = dt
                    if not state["event_counted"]:
                        new_event = True
                        state["event_counted"] = True
                elif duration >= WARNING_AFTER_SECONDS:
                    alert_level = "warning"
                    alert_text = f"HUONG DAU LECH: {reason}"
                    summary["alerts"] += 1
                else:
                    alert_text = reason
            else:
                summary["facing"] += 1
                state["bad_since"] = None
                state["event_counted"] = False

            per_track[tid] = {
                "status": status,
                "reason": reason,
                "alert_level": alert_level,
                "alert_text": alert_text,
                "yaw": face["yaw"],
                "pitch": face["pitch"],
                "new_inattentive_event": new_event,
                "observed_duration_sec": observed_duration,
                "delta_inattentive_sec": delta_inattentive,
            }

        for tid, st in list(self.states.items()):
            if tid not in visible_ids and now - st["last_seen"] > TRACK_MAX_MISSING_SECONDS:
                del self.states[tid]

        return per_track, summary
