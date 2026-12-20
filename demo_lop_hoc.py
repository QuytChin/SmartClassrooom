"""Demo đếm người trong camera và quét toàn thân trong ảnh lớp học.

Cài thư viện: python -m pip install -r requirements_demo.txt
Chạy:          python demo_lop_hoc.py
Phím c:        chuyển camera (chọn camera ảo Camo)
Phím f:        bật/tắt toàn màn hình
Phím +/-:      phóng to/thu nhỏ khung camera (chế độ cửa sổ)
Phím q/esc:    kết thúc phiên và lưu thống kê vào classroom_count_stats.csv

Chương trình đếm đầu người và ước lượng hướng đầu, không nhận diện danh tính.
Video được xử lý tại máy; cảnh báo chỉ hiển thị và không lưu ảnh, video hay tư thế.
Camera dùng YOLO phát hiện đầu. Ảnh quét toàn thân và bổ sung các đầu nhỏ/xa.
"""

import csv
import math
import os
import time
import tkinter as tk
from collections import deque
from datetime import datetime
from pathlib import Path
from tkinter import filedialog

import cv2
import mediapipe as mp
import numpy as np
from ultralytics import YOLO


HEAD_SCORE_THRESHOLD = 0.45
HEAD_IMAGE_SCORE_THRESHOLD = 0.15
HEAD_CLASS_ID = 0
BODY_SCORE_THRESHOLD = 0.20
BODY_CLASS_ID = 0
HEAD_COMPONENT_MIN_RATIO = 0.02
HEAD_COMPONENT_MAX_RATIO = 0.90
TILED_DETECTION_MIN_WIDTH = 1600
DETECTION_TILE_WIDTH_RATIO = 0.65
DUPLICATE_BOX_IOU_THRESHOLD = 0.4
DUPLICATE_CENTER_DISTANCE_RATIO = 0.4
LOW_LIGHT_LUMINANCE_THRESHOLD = 95
LOW_CONTRAST_STDDEV_THRESHOLD = 45
MAX_CAMERA_INDEX = 5
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 30
TRACK_MAX_MISSING_SECONDS = 1.5
BOX_SMOOTHING_ALPHA = 0.65
ATTENTION_CHECK_INTERVAL = 3
COUNT_MEDIAN_WINDOW = 7
MIN_TRACK_HITS = 4
WINDOW_NAME = "Dem nguoi trong lop hoc"
HEAD_TURN_THRESHOLD_DEGREES = 30
HEAD_DOWN_THRESHOLD_DEGREES = -22
NO_FACE_GRACE_SECONDS = 2.0
WARNING_AFTER_SECONDS = 1.0
INATTENTIVE_AFTER_SECONDS = 5.0
MIN_PERSON_HEIGHT_FOR_NO_FACE_ALERT = 120


class PersonDetector:
    """Detect heads in overlapping crops to count students by head."""

    def __init__(self, model_name="v8s-head.pt"):
        model_path = Path(__file__).resolve().parent / "models" / model_name
        model_path.parent.mkdir(parents=True, exist_ok=True)
        if not model_path.is_file():
            if model_name != "v8s-head.pt":
                raise FileNotFoundError(f"Không tìm thấy mô hình đầu: {model_path}")
            print("Dang tai mo hinh nhan dien dau (chi can tai mot lan)...")
            from huggingface_hub import hf_hub_download

            hf_hub_download(
                "wesjos/YOLO-head-detection",
                "v8s-head.pt",
                local_dir=str(model_path.parent),
            )
        self.detector = YOLO(str(model_path))
        if len(self.detector.names) != 1:
            raise ValueError(
                f"Mô hình đầu phải có đúng một lớp, nhận được: {self.detector.names}"
            )

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    @staticmethod
    def _enhance_tile(tile):
        lab = cv2.cvtColor(tile, cv2.COLOR_RGB2LAB)
        lightness, a_channel, b_channel = cv2.split(lab)
        mean_luminance, contrast = cv2.meanStdDev(lightness)

        if mean_luminance[0, 0] < LOW_LIGHT_LUMINANCE_THRESHOLD:
            gamma = 0.85
            lookup = np.array(
                [((value / 255.0) ** gamma) * 255 for value in range(256)],
                dtype=np.uint8,
            )
            lightness = cv2.LUT(lightness, lookup)
        if contrast[0, 0] < LOW_CONTRAST_STDDEV_THRESHOLD:
            lightness = cv2.createCLAHE(
                clipLimit=1.5,
                tileGridSize=(8, 8),
            ).apply(lightness)

        enhanced_lab = cv2.merge((lightness, a_channel, b_channel))
        return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)

    @staticmethod
    def _validate_head_roi(rgb_frame, box):
        """Use HW5-style segmentation to reject flat/false-positive head boxes."""
        x1, y1, x2, y2 = box
        roi = rgb_frame[y1:y2, x1:x2]
        if roi.size == 0:
            return False

        hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
        saturation = cv2.GaussianBlur(hsv[:, :, 1], (5, 5), 0)
        _, mask = cv2.threshold(
            saturation,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        component_count, _, stats, _ = cv2.connectedComponentsWithStats(
            (mask > 0).astype(np.uint8),
            8,
        )
        if component_count <= 1:
            return False
        largest_area = max(stats[label, cv2.CC_STAT_AREA] for label in range(1, component_count))
        area_ratio = largest_area / max(roi.shape[0] * roi.shape[1], 1)
        return HEAD_COMPONENT_MIN_RATIO <= area_ratio <= HEAD_COMPONENT_MAX_RATIO

    def process(self, rgb_frame, confidence=HEAD_SCORE_THRESHOLD):
        height, width = rgb_frame.shape[:2]
        crops = [(0, 0, width, height)]
        if width >= TILED_DETECTION_MIN_WIDTH:
            tile_width = int(width * DETECTION_TILE_WIDTH_RATIO)
            tile_height = int(height * 0.75)
            crops.extend(
                [
                    (tile_start, top, tile_start + tile_width, top + tile_height)
                    for tile_start in (0, width - tile_width)
                    for top in (0, height - tile_height)
                ]
            )

        detections = []
        for tile_index, (tile_start, top, right, bottom) in enumerate(crops):
            tile = rgb_frame[top:bottom, tile_start:right].copy()
            tile = self._enhance_tile(tile)
            result = self.detector.predict(
                cv2.cvtColor(tile, cv2.COLOR_RGB2BGR),
                imgsz=640,
                classes=[HEAD_CLASS_ID],
                conf=confidence,
                iou=0.5,
                max_det=300,
                verbose=False,
            )[0]
            for box, score in zip(
                result.boxes.xyxy.cpu().numpy(),
                result.boxes.conf.cpu().numpy(),
            ):
                x1 = max(0, tile_start + int(box[0]))
                y1 = max(0, top + int(box[1]))
                x2 = min(width - 1, tile_start + int(box[2]))
                y2 = min(height - 1, top + int(box[3]))
                if (
                    x2 > x1
                    and y2 > y1
                    and self._validate_head_roi(
                        rgb_frame,
                        (x1, y1, x2, y2),
                    )
                ):
                    detections.append(
                        ((x1, y1, x2, y2), float(score), tile_index)
                    )

        return self._suppress_duplicate_boxes(detections)

    @staticmethod
    def _box_iou(first, second):
        x1 = max(first[0], second[0])
        y1 = max(first[1], second[1])
        x2 = min(first[2], second[2])
        y2 = min(first[3], second[3])
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        first_area = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
        second_area = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
        return intersection / max(first_area + second_area - intersection, 1)

    @staticmethod
    def _is_duplicate_box(first, second):
        if PersonDetector._box_iou(first, second) < DUPLICATE_BOX_IOU_THRESHOLD:
            return False

        center_distance = math.hypot(
            (first[0] + first[2] - second[0] - second[2]) / 2,
            (first[1] + first[3] - second[1] - second[3]) / 2,
        )
        reference_height = min(first[3] - first[1], second[3] - second[1])
        return center_distance <= reference_height * DUPLICATE_CENTER_DISTANCE_RATIO

    @staticmethod
    def _suppress_duplicate_boxes(detections):
        kept = []
        for detection in sorted(detections, key=lambda item: item[1], reverse=True):
            box, _, tile_index = detection
            if any(
                tile_index != kept_tile
                and PersonDetector._is_duplicate_box(box, kept_box)
                for kept_box, _, kept_tile in kept
            ):
                continue
            kept.append(detection)
        return [(box, score) for box, score, _ in kept]


class BodyDetector:
    """Detect full people in a still image using the COCO person class."""

    def __init__(self):
        print("Dang tai mo hinh nhan dien than nguoi (chi can tai mot lan)...")
        self.detector = YOLO("yolo11n.pt")
        if 0 not in self.detector.names:
            raise ValueError(
                f"Mô hình thân người không có lớp person: {self.detector.names}"
            )

    def process(self, rgb_frame):
        result = self.detector.predict(
            cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR),
            imgsz=640,
            classes=[BODY_CLASS_ID],
            conf=BODY_SCORE_THRESHOLD,
            iou=0.45,
            max_det=300,
            verbose=False,
        )[0]
        if result.boxes is None:
            return []

        height, width = rgb_frame.shape[:2]
        detections = []
        for box, score in zip(
            result.boxes.xyxy.cpu().numpy(),
            result.boxes.conf.cpu().numpy(),
        ):
            x1 = max(0, int(box[0]))
            y1 = max(0, int(box[1]))
            x2 = min(width - 1, int(box[2]))
            y2 = min(height - 1, int(box[3]))
            if x2 - x1 >= 8 and y2 - y1 >= 8:
                detections.append(((x1, y1, x2, y2), float(score)))
        return detections


class HeadPoseDetector:
    """Estimate head direction without identifying or saving faces."""

    LANDMARK_INDICES = (1, 152, 33, 263, 61, 291)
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

    def __init__(self, mediapipe):
        model_path = Path(__file__).resolve().parent / "models" / "face_landmarker.task"
        if not model_path.exists():
            raise FileNotFoundError(f"Không tìm thấy mô hình hướng đầu: {model_path}")
        options = mediapipe.tasks.vision.FaceLandmarkerOptions(
            base_options=mediapipe.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mediapipe.tasks.vision.RunningMode.VIDEO,
            num_faces=100,
        )
        self.landmarker = mediapipe.tasks.vision.FaceLandmarker.create_from_options(options)
        self.mp = mediapipe

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.landmarker.close()

    def process(self, rgb_frame, timestamp_ms):
        height, width = rgb_frame.shape[:2]
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb_frame)
        result = self.landmarker.detect_for_video(image, timestamp_ms)
        focal_length = float(max(width, height))
        camera_matrix = np.array(
            [
                [focal_length, 0.0, width / 2.0],
                [0.0, focal_length, height / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        distortion = np.zeros((4, 1), dtype=np.float64)
        faces = []
        for landmarks in result.face_landmarks:
            image_points = np.array(
                [
                    (landmarks[index].x * width, landmarks[index].y * height)
                    for index in self.LANDMARK_INDICES
                ],
                dtype=np.float64,
            )
            ok, rotation_vector, _ = cv2.solvePnP(
                self.MODEL_POINTS,
                image_points,
                camera_matrix,
                distortion,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if not ok:
                continue
            rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
            yaw = math.degrees(
                math.atan2(
                    -rotation_matrix[2, 0],
                    math.sqrt(rotation_matrix[0, 0] ** 2 + rotation_matrix[1, 0] ** 2),
                )
            )
            pitch = math.degrees(
                math.atan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
            )
            face_x = sum(point[0] for point in image_points) / len(image_points)
            face_y = sum(point[1] for point in image_points) / len(image_points)
            faces.append({"center": (face_x, face_y), "yaw": yaw, "pitch": pitch})
        return faces


class AttentionMonitor:
    """Raise temporary on-screen reminders for sustained head-turning or head-down."""

    def __init__(self):
        self.states = {}

    def reset(self):
        self.states.clear()

    @staticmethod
    def _face_for_person(person, faces):
        x1, y1, x2, y2 = person["box"]
        center_x = (x1 + x2) / 2
        expected_y = y1 + (y2 - y1) * 0.2
        candidates = [
            face
            for face in faces
            if x1 <= face["center"][0] <= x2 and y1 <= face["center"][1] <= y2
        ]
        if not candidates:
            return None
        return min(
            candidates,
            key=lambda face: (
                (face["center"][0] - center_x) ** 2
                + (face["center"][1] - expected_y) ** 2
            ),
        )

    def update(self, people, faces, now):
        alerts = {}
        visible_ids = set()
        for person in people:
            person_id = person["id"]
            visible_ids.add(person_id)
            state = self.states.setdefault(
                person_id,
                {"bad_since": None, "face_missing_since": None, "last_seen": now},
            )
            state["last_seen"] = now
            face = self._face_for_person(person, faces)
            reason = None
            bad_since = None
            if face is not None:
                state["face_missing_since"] = None
                if abs(face["yaw"]) > HEAD_TURN_THRESHOLD_DEGREES:
                    reason = "QUAY SANG BEN"
                elif face["pitch"] < HEAD_DOWN_THRESHOLD_DEGREES:
                    reason = "CUI MAT"
                if reason is not None:
                    if state["bad_since"] is None:
                        state["bad_since"] = now
                    bad_since = state["bad_since"]
                else:
                    state["bad_since"] = None
            else:
                state["bad_since"] = None
                person_height = person["box"][3] - person["box"][1]
                if person_height >= MIN_PERSON_HEIGHT_FOR_NO_FACE_ALERT:
                    if state["face_missing_since"] is None:
                        state["face_missing_since"] = now
                    if now - state["face_missing_since"] >= NO_FACE_GRACE_SECONDS:
                        reason = "QUAY LUNG / KHONG THAY MAT"
                        bad_since = state["face_missing_since"] + NO_FACE_GRACE_SECONDS
                else:
                    state["face_missing_since"] = None

            if reason is not None and bad_since is not None:
                duration = now - bad_since
                if duration >= WARNING_AFTER_SECONDS:
                    prefix = (
                        "MAT TAP TRUNG"
                        if duration >= INATTENTIVE_AFTER_SECONDS
                        else "NHAC NHO"
                    )
                    alerts[person_id] = f"{prefix}: {reason}"

        for person_id, state in list(self.states.items()):
            if person_id not in visible_ids and now - state["last_seen"] > TRACK_MAX_MISSING_SECONDS:
                del self.states[person_id]
        return alerts


class PersonTracker:
    """Keep person IDs stable across frames, including brief detection gaps."""

    def __init__(self):
        self.tracks = {}
        self.next_id = 1

    @staticmethod
    def _center(box):
        return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2

    @staticmethod
    def _predicted_box(track, now):
        x1, y1, x2, y2 = track["box"]
        width, height = x2 - x1, y2 - y1
        elapsed = max(0.0, now - track["last_seen"])
        max_shift = max(width, height) * 2
        dx = max(-max_shift, min(max_shift, track["velocity"][0] * elapsed))
        dy = max(-max_shift, min(max_shift, track["velocity"][1] * elapsed))
        return x1 + dx, y1 + dy, x2 + dx, y2 + dy

    @staticmethod
    def _match_quality(first, second):
        intersection_x1 = max(first[0], second[0])
        intersection_y1 = max(first[1], second[1])
        intersection_x2 = min(first[2], second[2])
        intersection_y2 = min(first[3], second[3])
        intersection = max(0.0, intersection_x2 - intersection_x1) * max(
            0.0, intersection_y2 - intersection_y1
        )
        first_area = max(0.0, first[2] - first[0]) * max(
            0.0, first[3] - first[1]
        )
        second_area = max(0.0, second[2] - second[0]) * max(
            0.0, second[3] - second[1]
        )
        overlap = intersection / max(first_area + second_area - intersection, 1.0)

        first_center = PersonTracker._center(first)
        second_center = PersonTracker._center(second)
        reference_size = max(
            ((first[2] - first[0]) ** 2 + (first[3] - first[1]) ** 2) ** 0.5,
            ((second[2] - second[0]) ** 2 + (second[3] - second[1]) ** 2) ** 0.5,
            1.0,
        )
        distance = (
            (first_center[0] - second_center[0]) ** 2
            + (first_center[1] - second_center[1]) ** 2
        ) ** 0.5 / reference_size
        if overlap < 0.01 and distance > 0.85:
            return None
        return overlap + max(0.0, 0.85 - distance) * 0.25

    def _update_track(self, track, box, score, now):
        elapsed = max(now - track["last_seen"], 0.001)
        old_width = track["box"][2] - track["box"][0]
        old_height = track["box"][3] - track["box"][1]
        new_width = box[2] - box[0]
        new_height = box[3] - box[1]
        size_change = max(
            new_width / max(old_width, 1.0),
            old_width / max(new_width, 1.0),
            new_height / max(old_height, 1.0),
            old_height / max(new_height, 1.0),
        )
        if size_change >= 1.4:
            track["velocity"] = (0.0, 0.0)
            track.update(box=box, score=score, last_seen=now)
            return

        old_center = self._center(track["box"])
        new_center = self._center(box)
        max_speed = max(box[2] - box[0], box[3] - box[1]) * 2.5
        measured_velocity = [
            max(-max_speed, min(max_speed, (new_center[i] - old_center[i]) / elapsed))
            for i in range(2)
        ]
        track["velocity"] = tuple(
            0.65 * track["velocity"][i] + 0.35 * measured_velocity[i]
            for i in range(2)
        )
        track["box"] = tuple(
            (1 - BOX_SMOOTHING_ALPHA) * track["box"][i]
            + BOX_SMOOTHING_ALPHA * box[i]
            for i in range(4)
        )
        track.update(score=score, last_seen=now)

    def update(self, detections, now):
        candidates = []
        for track_id, track in self.tracks.items():
            if now - track["last_seen"] > TRACK_MAX_MISSING_SECONDS:
                continue
            predicted_box = self._predicted_box(track, now)
            for detection_index, (box, _) in enumerate(detections):
                quality = self._match_quality(predicted_box, box)
                if quality is not None:
                    candidates.append((quality, track_id, detection_index))
        candidates.sort(reverse=True)

        assigned_tracks = set()
        assigned_detections = set()
        detection_track_ids = {}
        for _, track_id, detection_index in candidates:
            if track_id in assigned_tracks or detection_index in assigned_detections:
                continue
            box, score = detections[detection_index]
            self._update_track(self.tracks[track_id], box, score, now)
            self.tracks[track_id]["hits"] += 1
            assigned_tracks.add(track_id)
            assigned_detections.add(detection_index)
            detection_track_ids[detection_index] = track_id

        for detection_index, (box, score) in enumerate(detections):
            if detection_index in assigned_detections:
                continue
            self.tracks[self.next_id] = {
                "box": box,
                "score": score,
                "last_seen": now,
                "hits": 1,
                "velocity": (0.0, 0.0),
            }
            detection_track_ids[detection_index] = self.next_id
            self.next_id += 1

        for track_id in list(self.tracks):
            track = self.tracks[track_id]
            if (
                track_id not in detection_track_ids.values()
                and now - track["last_seen"] > TRACK_MAX_MISSING_SECONDS
            ):
                del self.tracks[track_id]

        detected_track_ids = set(detection_track_ids.values())
        return [
            {
                "id": track_id,
                "box": self._predicted_box(track, now),
                "score": track["score"],
                "detected": track_id in detected_track_ids,
                "hits": track["hits"],
            }
            for track_id, track in self.tracks.items()
        ]

    def reset(self):
        self.tracks.clear()
        self.next_id = 1


class TemporalCountFilter:
    """Reduce short-lived count fluctuations with a rolling median."""

    def __init__(self):
        self.counts = deque(maxlen=COUNT_MEDIAN_WINDOW)

    def update(self, count):
        self.counts.append(count)
        return int(np.median(self.counts))

    def reset(self):
        self.counts.clear()


def draw_text(image, text, xy, color=(240, 245, 255), scale=0.57, thickness=1):
    cv2.putText(image, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale,
                (15, 20, 30), thickness + 3, cv2.LINE_AA)
    cv2.putText(image, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, thickness, cv2.LINE_AA)


def open_camera(camera_index):
    camera = cv2.VideoCapture(
        camera_index,
        cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY,
    )
    if not camera.isOpened():
        camera.release()
        return None
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    camera.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    ok, _ = camera.read()
    if not ok:
        camera.release()
        return None
    return camera


def find_next_camera(current_index):
    for offset in range(1, MAX_CAMERA_INDEX + 2):
        camera_index = (current_index + offset) % (MAX_CAMERA_INDEX + 1)
        if camera_index == current_index:
            continue
        camera = open_camera(camera_index)
        if camera is not None:
            return camera, camera_index
    return None, None


def resize_camera_window(frame_width, frame_height, scale):
    base_scale = min(1.0, 1280 / frame_width, 720 / frame_height)
    window_width = max(320, int(frame_width * base_scale * scale))
    window_height = max(240, int(frame_height * base_scale * scale))
    cv2.resizeWindow(WINDOW_NAME, window_width, window_height)


def choose_image_file():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        return filedialog.askopenfilename(
            parent=root,
            title="Chon anh lop hoc",
            filetypes=[
                ("Anh", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
                ("Tat ca", "*.*"),
            ],
        )
    finally:
        root.destroy()


def _head_is_inside_person(head_box, person_box):
    x1, y1, x2, y2 = head_box
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    person_x1, person_y1, person_x2, person_y2 = person_box
    return (
        person_x1 <= center_x <= person_x2
        and person_y1 <= center_y <= person_y2
    )


def count_people_in_image(image, head_detector, head_pose_detector=None, timestamp_ms=1):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    detections = head_detector.process(
        rgb,
        confidence=HEAD_IMAGE_SCORE_THRESHOLD,
    )
    faces = (
        head_pose_detector.process(rgb, timestamp_ms)
        if head_pose_detector is not None
        else []
    )
    result = image.copy()
    board_facing = 0
    turned_away = 0
    for (x1, y1, x2, y2), score in detections:
        center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
        face = min(
            (item for item in faces if x1 <= item["center"][0] <= x2 and y1 <= item["center"][1] <= y2),
            key=lambda item: (item["center"][0] - center_x) ** 2 + (item["center"][1] - center_y) ** 2,
            default=None,
        )
        if face is None:
            direction = "HUONG: CHUA RO"
            color = (0, 190, 255)
        elif abs(face["yaw"]) > HEAD_TURN_THRESHOLD_DEGREES or face["pitch"] < HEAD_DOWN_THRESHOLD_DEGREES:
            direction = "LECH / CUI DAU"
            turned_away += 1
            color = (0, 100, 255)
        else:
            direction = "HUONG CAMERA / BANG"
            board_facing += 1
            color = (0, 210, 100)
        cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
        draw_text(
            result,
            f"{direction} {score:.0%}",
            (x1, max(24, y1 - 8)),
            color=color,
        )

    overlay = result.copy()
    panel_width = 430
    panel_height = 184
    panel_left = 12
    panel_right = panel_left + panel_width
    panel_bottom = 12 + panel_height
    cv2.rectangle(
        overlay,
        (panel_left, 12),
        (panel_right, panel_bottom),
        (18, 26, 38),
        -1,
    )
    cv2.addWeighted(overlay, 0.82, result, 0.18, 0, result)
    cv2.rectangle(
        result,
        (panel_left, 12),
        (panel_right, panel_bottom),
        (90, 220, 255),
        1,
    )
    cv2.line(
        result,
        (panel_left + 12, 62),
        (panel_right - 12, 62),
        (90, 220, 255),
        1,
    )
    draw_text(
        result,
        "QUET DAU NGUOI",
        (panel_left + 12, 42),
        (90, 220, 255),
        0.62,
        2,
    )
    draw_text(
        result,
        "SO SINH VIEN",
        (panel_left + 12, 92),
        scale=0.62,
        thickness=2,
    )
    count_text = str(len(detections))
    average_confidence = (
        sum(score for _, score in detections) / len(detections) if detections else 0.0
    )
    count_size = cv2.getTextSize(
        count_text,
        cv2.FONT_HERSHEY_SIMPLEX,
        1.35,
        3,
    )[0]
    count_x = panel_right - count_size[0] - 18
    draw_text(
        result,
        count_text,
        (count_x, 108),
        (90, 220, 255),
        1.35,
        3,
    )
    draw_text(
        result,
        f"HUONG BANG: {board_facing} | LECH/CUI: {turned_away}",
        (panel_left + 12, panel_bottom - 39),
        (120, 235, 170),
        0.48,
        1,
    )
    draw_text(result, f"TIN CAY TB: {average_confidence:.0%}",
              (panel_left + 12, panel_bottom - 15), (120, 235, 170), 0.48, 1)
    return result, len(detections)


def load_image_for_count(
    path,
    head_detector_holder,
):
    image = cv2.imread(path)
    if image is None:
        raise ValueError(f"Không đọc được ảnh: {path}")
    if head_detector_holder["value"] is None:
        head_detector_holder["value"] = PersonDetector("11s-head.pt")
    return count_people_in_image(
        image,
        head_detector_holder["value"],
    )


def show_image_at_original_size(image):
    height, width = image.shape[:2]
    cv2.setWindowProperty(
        WINDOW_NAME,
        cv2.WND_PROP_FULLSCREEN,
        cv2.WINDOW_NORMAL,
    )
    cv2.resizeWindow(WINDOW_NAME, width, height)


def draw_mode_button(frame, label, button_rects, action_name, x2_offset):
    height, width = frame.shape[:2]
    button_width = 170
    button_height = 46
    x2 = width - x2_offset
    x1 = x2 - button_width
    y1 = height - button_height - 18
    y2 = height - 18
    cv2.rectangle(frame, (x1, y1), (x2, y2), (20, 30, 44), -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (90, 220, 255), 2)
    text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)[0]
    text_x = x1 + (button_width - text_size[0]) // 2
    text_y = y1 + (button_height + text_size[1]) // 2
    cv2.putText(
        frame,
        label,
        (text_x, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (240, 245, 255),
        2,
        cv2.LINE_AA,
    )
    button_rects[action_name] = (x1, y1, x2, y2)


def save_session(stats, started_at, duration_seconds):
    path = Path(r"D:\Xulyanhso\CuoiKy") / "classroom_count_stats.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    fields = ["thoi_diem", "thoi_luong_phut", "so_nguoi_trung_binh",
              "so_nguoi_cao_nhat"]
    row = {
        "thoi_diem": started_at.strftime("%Y-%m-%d %H:%M:%S"),
        "thoi_luong_phut": round(duration_seconds / 60, 2),
        "so_nguoi_trung_binh": round(
            stats["person_total"] / max(stats["frame_count"], 1), 2
        ),
        "so_nguoi_cao_nhat": stats["person_max"],
    }
    with path.open("a", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(row)
    return path


def main():
    # Load the model before opening cameras so setup errors don't lock them.
    person_detector = PersonDetector()
    camera, camera_index = find_next_camera(-1)
    head_pose_detector = HeadPoseDetector(mp) if camera is not None else None
    mode = "camera" if camera is not None else "image"
    image_frame = None
    image_name = ""
    body_detector_holder = {"value": None}
    head_detector_holder = {"value": None}

    stats = {"person_total": 0, "person_max": 0, "frame_count": 0}
    tracker = PersonTracker()
    count_filter = TemporalCountFilter()
    attention_monitor = AttentionMonitor()
    latest_faces = []
    started_clock = time.monotonic()
    started_at = datetime.now()
    previous_timestamp_ms = 0
    fullscreen = True
    preview_scale = 1.0

    button_rects = {}
    pending_action = {"value": None}
    display_shape = {"width": 0, "height": 0}

    def mouse_callback(event, x, y, _flags, _param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        _window_x, _window_y, window_width, window_height = cv2.getWindowImageRect(WINDOW_NAME)
        if window_width <= 0 or window_height <= 0:
            return
        # OpenCV mouse callbacks report coordinates relative to the image area;
        # getWindowImageRect returns screen coordinates, so do not subtract its origin.
        frame_x = int(x * display_shape["width"] / window_width)
        frame_y = int(y * display_shape["height"] / window_height)
        for action_name, (x1, y1, x2, y2) in button_rects.items():
            if x1 <= frame_x <= x2 and y1 <= frame_y <= y2:
                pending_action["value"] = action_name
                break

    try:
        with person_detector as detector:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.setWindowProperty(
                WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
            )
            cv2.setMouseCallback(WINDOW_NAME, mouse_callback)
            while True:
                if mode == "camera":
                    ok, frame = camera.read()
                    if not ok:
                        print("Không đọc được hình từ webcam.")
                        break

                    frame = cv2.flip(frame, 1)
                    scan_frame = frame.copy()
                    height, width = frame.shape[:2]
                    now = time.monotonic()
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    timestamp_ms = max(
                        previous_timestamp_ms + 1,
                        int((now - started_clock) * 1000),
                    )
                    previous_timestamp_ms = timestamp_ms
                    person_detections = detector.process(rgb)
                    tracked_people = tracker.update(person_detections, now)
                    visible_people = [
                        person for person in tracked_people if person["detected"]
                    ]
                    confirmed_people = [
                        person
                        for person in visible_people
                        if person["hits"] >= MIN_TRACK_HITS
                        and 0 <= tracker._center(person["box"])[0] < width
                        and 0 <= tracker._center(person["box"])[1] < height
                    ]
                    if confirmed_people:
                        person_count = count_filter.update(len(confirmed_people))
                    else:
                        count_filter.reset()
                        person_count = 0
                    stats["frame_count"] += 1
                    stats["person_total"] += person_count
                    stats["person_max"] = max(stats["person_max"], person_count)
                    if (stats["frame_count"] - 1) % ATTENTION_CHECK_INTERVAL == 0:
                        latest_faces = head_pose_detector.process(rgb, timestamp_ms)
                    attention_alerts = attention_monitor.update(
                        confirmed_people, latest_faces, now
                    )
                    # Classroom rule: facing the camera means facing the board.
                    board_facing_count = max(
                        0, len(confirmed_people) - len(attention_alerts)
                    )

                    for person in confirmed_people:
                        x1, y1, x2, y2 = (int(value) for value in person["box"])
                        color = (
                            (0, 210, 100)
                            if person["detected"]
                            else (0, 180, 255)
                        )
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        draw_text(
                            frame,
                            (
                                f"ID {person['id']}: {person['score']:.0%}"
                                if person["detected"]
                                else f"ID {person['id']}: Uoc luong"
                            ),
                            (x1, max(24, y1 - 8)),
                            color=color,
                        )

                    elapsed = now - started_clock
                    average_count = stats["person_total"] / stats["frame_count"]
                    overlay = frame.copy()
                    cv2.rectangle(overlay, (12, 12), (490, 180), (20, 28, 40), -1)
                    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
                    draw_text(frame, "CLASSROOM | DEM DAU NGUOI", (24, 38), (90, 220, 255), 0.62, 2)
                    draw_text(frame, f"So dau nguoi: {person_count}", (24, 68), scale=0.7, thickness=2)
                    draw_text(frame, f"So trung binh: {average_count:.1f} | Cao nhat: {stats['person_max']}", (24, 96))
                    draw_text(
                        frame,
                        (
                            f"Phat hien: {len(visible_people)} | "
                            f"Huong ve bang: {board_facing_count} | "
                            f"Lech/cui dau: {len(attention_alerts)}"
                        ),
                        (24, 121),
                    )
                    draw_text(
                        frame,
                        f"Thoi gian: {int(elapsed // 60):02d}:{int(elapsed % 60):02d}",
                        (24, 146),
                    )
                    draw_text(frame, f"Camera dang dung: {camera_index}", (24, 171))
                    draw_text(
                        frame,
                        "F: toan man hinh | +/-: doi co | C: camera | Q/ESC: thoat",
                        (20, height - 18),
                    )
                else:
                    if image_frame is None:
                        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
                        draw_text(frame, "CHE DO: NAP ANH", (24, 38), (90, 220, 255), 0.62, 2)
                        draw_text(frame, "Nhan nut NAP ANH de chon anh lop hoc", (24, 78), scale=0.72, thickness=2)
                    else:
                        frame = image_frame.copy()
                        draw_text(
                            frame,
                            f"Anh: {image_name}",
                            (24, frame.shape[0] - 18),
                        )

                height, width = frame.shape[:2]
                display_shape["width"] = width
                display_shape["height"] = height
                button_rects.clear()
                if mode == "camera":
                    draw_mode_button(frame, "CHUP & QUET", button_rects, "capture_scan", 18)
                else:
                    draw_mode_button(frame, "CAMERA", button_rects, "camera", 206)
                cv2.imshow(WINDOW_NAME, frame)

                key = cv2.waitKey(1) & 0xFF
                action = pending_action["value"]
                pending_action["value"] = None
                if key in (ord("s"), ord("S"), ord(" ")) and mode == "camera":
                    action = "capture_scan"
                if action == "capture_scan" and mode == "camera":
                    # Use the exact frame currently shown in the camera preview.
                    captured_frame = scan_frame.copy()
                    try:
                        if head_detector_holder["value"] is None:
                            head_detector_holder["value"] = PersonDetector("11s-head.pt")
                        image_frame, captured_count = count_people_in_image(
                            captured_frame,
                            head_detector_holder["value"],
                            head_pose_detector,
                            previous_timestamp_ms + 1,
                        )
                        image_name = f"Anh chup tu camera - {datetime.now():%H%M%S} | {captured_count} sinh vien"
                        mode = "image"
                        show_image_at_original_size(image_frame)
                    except Exception as error:
                        print(f"Không thể quét ảnh vừa chụp: {error}")
                elif action == "camera":
                    if camera is None:
                        camera, camera_index = find_next_camera(-1)
                        if camera is not None:
                            head_pose_detector = HeadPoseDetector(mp)
                    if camera is not None:
                        mode = "camera"
                        cv2.setWindowProperty(
                            WINDOW_NAME,
                            cv2.WND_PROP_FULLSCREEN,
                            (
                                cv2.WINDOW_FULLSCREEN
                                if fullscreen
                                else cv2.WINDOW_NORMAL
                            ),
                        )
                        if not fullscreen:
                            resize_camera_window(
                                CAMERA_WIDTH,
                                CAMERA_HEIGHT,
                                preview_scale,
                            )
                        tracker.reset()
                        count_filter.reset()
                        attention_monitor.reset()
                        latest_faces = []
                    else:
                        print("Không tìm thấy camera trong các chỉ số 0-5.")
                if key in (ord("f"), ord("F")) and mode == "camera":
                    fullscreen = not fullscreen
                    window_mode = (
                        cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL
                    )
                    cv2.setWindowProperty(
                        WINDOW_NAME,
                        cv2.WND_PROP_FULLSCREEN,
                        window_mode,
                    )
                    if not fullscreen:
                        resize_camera_window(width, height, preview_scale)
                elif key in (ord("+"), ord("=")) and mode == "camera":
                    preview_scale = min(1.5, preview_scale * 1.1)
                    if not fullscreen:
                        resize_camera_window(width, height, preview_scale)
                elif key in (ord("-"), ord("_")) and mode == "camera":
                    preview_scale = max(0.4, preview_scale / 1.1)
                    if not fullscreen:
                        resize_camera_window(width, height, preview_scale)
                elif key in (ord("c"), ord("C")):
                    next_camera, next_index = find_next_camera(
                        camera_index if camera_index is not None else -1
                    )
                    if next_camera is None:
                        print("Không tìm thấy camera khác trong các chỉ số 0-5.")
                    else:
                        if camera is not None:
                            camera.release()
                        camera = next_camera
                        camera_index = next_index
                        if head_pose_detector is None:
                            head_pose_detector = HeadPoseDetector(mp)
                        mode = "camera"
                        cv2.setWindowProperty(
                            WINDOW_NAME,
                            cv2.WND_PROP_FULLSCREEN,
                            (
                                cv2.WINDOW_FULLSCREEN
                                if fullscreen
                                else cv2.WINDOW_NORMAL
                            ),
                        )
                        if not fullscreen:
                            resize_camera_window(
                                CAMERA_WIDTH,
                                CAMERA_HEIGHT,
                                preview_scale,
                            )
                        tracker.reset()
                        count_filter.reset()
                        attention_monitor.reset()
                        latest_faces = []
                        print(f"Đã chuyển sang camera {camera_index}.")
                elif key in (ord("q"), 27):
                    break
    finally:
        if camera is not None:
            camera.release()
        if head_pose_detector is not None:
            head_pose_detector.landmarker.close()
        cv2.destroyAllWindows()

    duration = time.monotonic() - started_clock
    path = save_session(stats, started_at, duration)
    print(f"Da luu thong ke cua phien vao: {path}")


if __name__ == "__main__":
    main()
