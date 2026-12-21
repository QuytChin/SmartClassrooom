"""Đếm vùng đầu trong webcam/video cục bộ và xuất thống kê tổng hợp.

Cài thư viện: python -m pip install -r requirements_demo.txt
Chạy:          python demo_lop_hoc.py
Phím c:        chuyển camera (chọn camera ảo Camo)
Phím f:        bật/tắt toàn màn hình
Phím +/-:      phóng to/thu nhỏ khung camera (chế độ cửa sổ)
Phím q/esc:    kết thúc phiên; CSV tổng hợp và log theo frame ở outputs/

Không nhận diện danh tính hoặc suy luận sự tập trung. Hướng đầu chưa được
hiệu chuẩn nên được trình bày là chưa xác định.
"""

import argparse
from contextlib import nullcontext
import orientation
from evaluation.region import Region, add_region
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
import numpy as np
from ultralytics import YOLO


HEAD_SCORE_THRESHOLD = 0.05
HEAD_IMAGE_SCORE_THRESHOLD = 0.05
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
COUNT_MEDIAN_WINDOW = 7
MIN_TRACK_HITS = 4
WINDOW_NAME = "Dem nguoi trong lop hoc"


class PersonDetector:
    """Detect heads or COCO people according to the loaded checkpoint."""

    def __init__(
        self,
        model_name="yolo26n-head-person.pt",
        enable_roi_filter=True,
        enable_tiling=True,
    ):
        self.enable_roi_filter = enable_roi_filter
        self.enable_tiling = enable_tiling
        model_arg = Path(model_name).expanduser()
        is_openvino_dir = model_arg.is_dir() and any(model_arg.glob("*.xml"))
        if model_arg.suffix.lower() != ".pt" and not is_openvino_dir:
            raise ValueError("--model cần trỏ tới file .pt hoặc thư mục OpenVINO có file .xml")
        default_model_dir = Path(__file__).resolve().parent / "models"
        is_basename = model_arg.name == str(model_name)
        if is_basename:
            model_path = default_model_dir / model_arg
            model_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            model_path = model_arg.resolve()
        if is_openvino_dir:
            model_path = model_arg.resolve()
        elif not model_path.is_file():
            if not is_basename:
                raise FileNotFoundError(f"Weights không tồn tại: {model_path}")
            print(f"Dang tai weights {model_name} tu Hugging Face...")
            from huggingface_hub import hf_hub_download
            if model_name == "yolo26n-head-person.pt":
                hf_hub_download(
                    "wesjos/YOLO26n-Crowdhuman-Head-FullBody-Detection",
                    "best.pt", local_dir=str(model_path.parent),
                )
                (model_path.parent / "best.pt").replace(model_path)
            else:
                hf_hub_download("wesjos/YOLO-head-detection", model_name,
                                local_dir=str(model_path.parent))
        self.detector = YOLO(str(model_path))
        names = self.detector.names
        if isinstance(names, list):
            names = dict(enumerate(names))
        normalized_names = [str(name).strip().lower() for name in names.values()]
        self.class_ids = {str(name).strip().lower(): int(class_id)
                          for class_id, name in names.items()}
        if len(names) != 2 or set(normalized_names) != {"head", "person"}:
            raise ValueError(f"YOLO26n weights cần đúng hai lớp head và person: {names}")
        self.target_kind = "head_person"
        self.last_people = []
        # Filters and tile crops can break aligned head/person detections.
        self.enable_roi_filter = False
        self.enable_tiling = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    @staticmethod
    def _enhance_tile(tile, method="adaptive"):
        if method == "original":
            return tile
        if method == "gaussian3":
            return cv2.GaussianBlur(tile, (3, 3), 0)
        if method == "gaussian5":
            return cv2.GaussianBlur(tile, (5, 5), 0)
        lab = cv2.cvtColor(tile, cv2.COLOR_RGB2LAB)
        lightness, a_channel, b_channel = cv2.split(lab)
        mean_luminance, contrast = cv2.meanStdDev(lightness)

        if method == "gamma" or (method == "adaptive" and mean_luminance[0, 0] < LOW_LIGHT_LUMINANCE_THRESHOLD):
            gamma = 0.85
            lookup = np.array(
                [((value / 255.0) ** gamma) * 255 for value in range(256)],
                dtype=np.uint8,
            )
            lightness = cv2.LUT(lightness, lookup)
        if method == "clahe" or (method == "adaptive" and contrast[0, 0] < LOW_CONTRAST_STDDEV_THRESHOLD):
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

    def process(
        self,
        rgb_frame,
        confidence=HEAD_SCORE_THRESHOLD,
        preprocess="adaptive",
        imgsz=640,
        iou=0.5,
    ):
        height, width = rgb_frame.shape[:2]
        crops = [(0, 0, width, height)]
        if self.enable_tiling and width >= TILED_DETECTION_MIN_WIDTH:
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
        people = []
        for tile_index, (tile_start, top, right, bottom) in enumerate(crops):
            tile = rgb_frame[top:bottom, tile_start:right].copy()
            tile = self._enhance_tile(tile, preprocess)
            result = self.detector.predict(
                cv2.cvtColor(tile, cv2.COLOR_RGB2BGR),
                imgsz=imgsz,
                conf=confidence,
                iou=iou,
                max_det=700,
                verbose=False,
            )[0]
            for box in result.boxes:
                class_id = int(box.cls.item())
                kind = "head" if class_id == self.class_ids["head"] else (
                    "person" if class_id == self.class_ids["person"] else None
                )
                if kind is None:
                    continue
                coords = box.xyxy[0].cpu().numpy()
                score = float(box.conf.item())
                x1 = max(0, tile_start + int(coords[0]))
                y1 = max(0, top + int(coords[1]))
                x2 = min(width - 1, tile_start + int(coords[2]))
                y2 = min(height - 1, top + int(coords[3]))
                if (
                    x2 > x1
                    and y2 > y1
                    and (
                        not self.enable_roi_filter
                        or self._validate_head_roi(rgb_frame, (x1, y1, x2, y2))
                    )
                ):
                    target = detections if kind == "head" else people
                    target.append(((x1, y1, x2, y2), float(score), tile_index))

        self.last_people = self._suppress_duplicate_boxes(people)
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

    def __init__(self, window=COUNT_MEDIAN_WINDOW):
        self.counts = deque(maxlen=window)

    def estimate(self, raw, confirmed, method):
        if method == "median":
            return self.update(raw)
        if not confirmed:
            self.reset()
            return 0
        return self.update(confirmed)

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


def count_people_in_image(image, detector):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    head_detections = detector.process(
        rgb,
        confidence=HEAD_IMAGE_SCORE_THRESHOLD,
    )
    person_detections = list(detector.last_people)
    result = image.copy()
    for (x1, y1, x2, y2), score in person_detections:
        cv2.rectangle(result, (x1, y1), (x2, y2), (30, 185, 255), 1)
        draw_text(result, f"PERSON {score:.0%}", (x1, min(result.shape[0] - 8, y2 + 18)),
                  (30, 185, 255), 0.42, 1)
    for (x1, y1, x2, y2), score in head_detections:
        cv2.rectangle(result, (x1, y1), (x2, y2), (0, 210, 100), 2)
        draw_text(
            result,
            f"HEAD {score:.0%}",
            (x1, max(24, y1 - 8)),
            color=(0, 210, 100),
        )

    overlay = result.copy()
    panel_width = 430
    panel_height = 154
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
        "YOLO26n HEAD / PERSON",
        (panel_left + 12, 42),
        (90, 220, 255),
        0.62,
        2,
    )
    draw_text(
        result,
        f"HEAD: {len(head_detections)}    PERSON: {len(person_detections)}",
        (panel_left + 12, 102),
        (90, 220, 255),
        0.68,
        2,
    )
    draw_text(
        result,
        "Hai lop hien thi rieng, khong cong chung",
        (panel_left + 12, panel_bottom - 18),
        (120, 235, 170),
        0.48,
        1,
    )
    return result, len(head_detections), len(person_detections)


def load_image_for_count(path, head_detector_holder):
    image = cv2.imread(path)
    if image is None:
        raise ValueError(f"Không đọc được ảnh: {path}")
    if head_detector_holder["value"] is None:
        head_detector_holder["value"] = PersonDetector()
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


def map_mouse_to_frame(x, y, window_width, window_height, frame_width, frame_height):
    """Map HighGUI mouse coordinates (window-relative) into source-frame space."""
    if window_width <= 0 or window_height <= 0:
        return None
    frame_x = int(x * frame_width / window_width)
    frame_y = int(y * frame_height / window_height)
    return (
        max(0, min(frame_width - 1, frame_x)),
        max(0, min(frame_height - 1, frame_y)),
    )


def save_session(stats, started_at, duration_seconds, output_path=None):
    path = Path(output_path or (Path(__file__).resolve().parent / "outputs" / "classroom_count_stats.csv"))
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    fields = ["thoi_diem", "thoi_luong_phut", "head_count_tb", "head_count_max",
              "person_count_tb", "person_count_max"]
    row = {
        "thoi_diem": started_at.strftime("%Y-%m-%d %H:%M:%S"),
        "thoi_luong_phut": round(duration_seconds / 60, 2),
        "head_count_tb": round(stats["head_total"] / max(stats["frame_count"], 1), 2),
        "head_count_max": stats["head_max"],
        "person_count_tb": round(stats["person_total"] / max(stats["frame_count"], 1), 2),
        "person_count_max": stats["person_max"],
    }
    with path.open("a", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(row)
    return path


def parse_args():
    parser = argparse.ArgumentParser(description="Đếm vùng đầu trong webcam hoặc video cục bộ.")
    parser.add_argument("--source", default="camera", help="camera, chỉ số camera, hoặc đường dẫn video")
    parser.add_argument(
        "--model", default="yolo26n-head-person.pt",
        help="Checkpoint YOLO26n hai lớp Head/Person",
    )
    parser.add_argument("--confidence", type=float, default=0.05)
    parser.add_argument(
        "--imgsz",
        type=int,
        default=960,
        help="Kích thước inference YOLO; tăng để thử đầu nhỏ, đổi lại tốc độ",
    )
    parser.add_argument("--preprocess", choices=("original", "gaussian3", "gaussian5", "gamma", "clahe", "adaptive"), default="original")
    parser.add_argument("--output", default="outputs/classroom_count_stats.csv")
    parser.add_argument("--frame-log", default="outputs/frame_counts.csv")
    parser.add_argument("--no-mirror", action="store_true", help="Không lật ảnh webcam")
    parser.add_argument("--headless", action="store_true", help="Chạy video không mở cửa sổ, phù hợp benchmark")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Tự dừng sau N frame nguồn; 0 là chạy đến khi nhấn Q",
    )
    parser.add_argument(
        "--no-roi-filter",
        action="store_true",
        help="Không dùng segmentation/morphology để lọc ROI box sau YOLO",
    )
    parser.add_argument(
        "--no-tiling",
        action="store_true",
        help="Tắt detection trên crop chồng lấp cho ảnh rộng",
    )
    parser.add_argument("--pose", action="store_true", help="Kiểm tra mặt rõ bằng MediaPipe")
    parser.add_argument("--pose-log", help="CSV tùy chọn theo từng box đầu và nhãn pose; cần --pose")
    parser.add_argument("--board-profile", help="JSON hiệu chuẩn từ orientation.py, tự bật --pose")
    parser.add_argument("--smoothing", choices=("tracked", "median"), default="tracked")
    parser.add_argument("--median-window", type=int, choices=(1, 3, 5, 7), default=COUNT_MEDIAN_WINDOW)
    add_region(parser)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.region != Region():
        args.no_mirror = True
    profile = None
    if args.board_profile:
        try:
            profile = orientation.load_profile(args.board_profile)
        except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
            raise SystemExit(f"Lỗi hiệu chuẩn: {exc}") from None
        args.pose = True
        args.no_mirror = True
    if args.pose_log and not args.pose:
        raise SystemExit("--pose-log cần --pose hoặc --board-profile.")
    if not 0.01 <= args.confidence <= 0.99:
        raise SystemExit("--confidence cần nằm trong khoảng 0.01–0.99")
    if args.max_frames < 0:
        raise SystemExit("--max-frames không được âm")
    if args.imgsz < 32:
        raise SystemExit("--imgsz cần từ 32 pixel trở lên")
    # Load the model before opening cameras so setup errors don't lock them.
    try:
        person_detector = PersonDetector(
            args.model,
            enable_roi_filter=not args.no_roi_filter,
            enable_tiling=not args.no_tiling,
        )
    except (ValueError, OSError, RuntimeError, EOFError) as error:
        raise SystemExit(f"Không tải được model {args.model}: {error}") from None
    is_camera = args.source == "camera" or args.source.isdigit()
    if args.source.isdigit():
        camera_index = int(args.source)
    elif args.source == "camera":
        camera_index = 0
    else:
        camera_index = None
    if args.headless and is_camera:
        raise SystemExit("--headless chỉ hỗ trợ video file.")
    camera = open_camera(camera_index) if is_camera else None
    if not is_camera:
        camera = cv2.VideoCapture(args.source)
        if not camera.isOpened():
            camera.release()
            raise SystemExit(f"Không mở được video: {args.source}")
    mode = "camera" if is_camera else "video"
    if is_camera and camera is None:
        if profile:
            raise SystemExit("Không mở được camera đã hiệu chuẩn.")
        camera, camera_index = find_next_camera(-1)
    if camera is None:
        raise SystemExit("Không tìm thấy camera. Thử --source 0 hoặc mở video bằng --source <đường_dẫn>.")
    image_frame = None
    image_name = ""
    head_detector_holder = {"value": None}

    stats = {"head_total": 0, "head_max": 0,
             "person_total": 0, "person_max": 0, "frame_count": 0}
    blank_dark_frames = 0
    camera_signal_warning = False
    camera_properties_reported = False
    tracker = PersonTracker()
    count_filter = TemporalCountFilter(args.median_window)
    person_class_tracker = PersonTracker()
    person_count_filter = TemporalCountFilter(args.median_window)
    started_clock = time.monotonic()
    started_at = datetime.now()
    fullscreen = True
    preview_scale = 1.0

    button_rects = {}
    pending_action = {"value": None}
    display_shape = {"width": 0, "height": 0}

    def mouse_callback(event, x, y, _flags, _param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        _window_x, _window_y, window_width, window_height = cv2.getWindowImageRect(
            WINDOW_NAME
        )
        point = map_mouse_to_frame(
            x, y, window_width, window_height,
            display_shape["width"], display_shape["height"],
        )
        if point is None:
            return
        frame_x, frame_y = point
        for action_name, (x1, y1, x2, y2) in button_rects.items():
            if x1 <= frame_x <= x2 and y1 <= frame_y <= y2:
                pending_action["value"] = action_name
                break

    frame_log_path = Path(args.frame_log)
    frame_log_path.parent.mkdir(parents=True, exist_ok=True)
    frame_log = frame_log_path.open("w", newline="", encoding="utf-8")
    pose_log = None
    pose_writer = None
    if args.pose_log:
        pose_log_path = Path(args.pose_log)
        if pose_log_path.resolve() in {frame_log_path.resolve(), Path(args.output).resolve()}:
            frame_log.close()
            raise SystemExit("--pose-log cần đường dẫn riêng với --frame-log và --output.")
        pose_log_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            pose_log = pose_log_path.open("x", newline="", encoding="utf-8")
        except OSError:
            frame_log.close()
            raise
        pose_writer = csv.DictWriter(
            pose_log,
            fieldnames=["frame", "timestamp_seconds", "x1", "y1", "x2", "y2",
                        "pose_label", "confidence", "pose_status", "region", "target"],
        )
        pose_writer.writeheader()
    frame_writer = csv.DictWriter(
        frame_log,
        fieldnames=[
            "frame", "timestamp_seconds", "detected_count", "smoothed_count",
            "detected_head_count", "detected_person_count", "head_count", "person_count",
            "confirmed_head_tracks", "confirmed_person_tracks",
            "inference_ms", "processing_fps", "width", "height", "source",
            "source_fps_reported", "model", "confidence", "imgsz", "preprocess",
            "roi_filter", "tiling", "window_fullscreen",
            "board_count", "other_count", "unknown_count", "unknown_rate",
            "pose_status", "pose_ms", "usable_faces", "matched_faces",
            "smoothing", "median_window", "confirmed_count",
            "region",
        ],
    )
    frame_writer.writeheader()
    source_frame_index = 0
    source_fps_reported = camera.get(cv2.CAP_PROP_FPS)
    source_fps = source_fps_reported if source_fps_reported > 1 else CAMERA_FPS
    source_label = f"camera:{camera_index}" if mode == "camera" else "video"
    previous_frame_started = None
    try:
        pose_context = orientation.landmarker() if args.pose else nullcontext()
        with person_detector as detector, pose_context as detect_faces:
            if not args.headless:
                cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
                cv2.setWindowProperty(
                    WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
                )
                cv2.setMouseCallback(WINDOW_NAME, mouse_callback)
            while True:
                if mode in ("camera", "video"):
                    ok, frame = camera.read()
                    if not ok:
                        print("Luồng camera/video đã kết thúc hoặc không đọc được frame.")
                        break

                    if mode == "camera" and not args.no_mirror:
                        frame = cv2.flip(frame, 1)
                    height, width = frame.shape[:2]
                    if mode == "camera":
                        if not camera_properties_reported:
                            reported_fps = camera.get(cv2.CAP_PROP_FPS)
                            fps_text = (
                                f"{reported_fps:.2f}"
                                if reported_fps > 1
                                else "không báo"
                            )
                            print(
                                f"Camera {camera_index}: {width}x{height}; "
                                f"FPS driver: {fps_text}"
                            )
                            camera_properties_reported = True
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        mean_luminance, deviation = cv2.meanStdDev(gray)
                        if mean_luminance[0, 0] < 32 and deviation[0, 0] < 0.5:
                            blank_dark_frames += 1
                        else:
                            blank_dark_frames = 0
                            camera_signal_warning = False
                        if blank_dark_frames >= 5 and not camera_signal_warning:
                            print(
                                "Cảnh báo: camera trả nhiều frame gần như "
                                "đen/đồng màu; kiểm tra nắp che hoặc tín hiệu camera."
                            )
                            camera_signal_warning = True
                    now = time.monotonic()
                    processing_fps = (
                        1 / (now - previous_frame_started)
                        if previous_frame_started is not None and now > previous_frame_started
                        else 0.0
                    )
                    previous_frame_started = now
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    inference_started = time.perf_counter()
                    head_detections = detector.process(
                        rgb,
                        confidence=args.confidence,
                        preprocess=args.preprocess,
                        imgsz=args.imgsz,
                    )
                    head_detections = args.region.select(head_detections, width, height)
                    class_person_detections = args.region.select(
                        detector.last_people, width, height
                    )
                    inference_ms = (time.perf_counter() - inference_started) * 1000
                    pose_start = time.perf_counter()
                    faces = detect_faces(rgb) if detect_faces else []
                    active_profile = profile
                    pose_status = "off" if not detect_faces else "uncalibrated"
                    if profile:
                        pose_status = "calibrated"
                        if profile["size"] != [width, height]:
                            active_profile = None
                            pose_status = "size_mismatch"
                    head_pose = orientation.classify_heads(head_detections, faces, active_profile)
                    groups = orientation.summarize_predictions(head_pose)
                    pose_ms = (time.perf_counter() - pose_start) * 1000
                    source_frame_index += 1
                    source_time = (now - started_clock if mode == "camera"
                                   else (source_frame_index - 1) / source_fps)
                    if pose_writer is not None:
                        for item in head_pose:
                            x1, y1, x2, y2 = item["box"]
                            pose_writer.writerow({
                                "frame": source_frame_index,
                                "timestamp_seconds": round(source_time, 3),
                                "x1": round(x1, 2), "y1": round(y1, 2),
                                "x2": round(x2, 2), "y2": round(y2, 2),
                                "pose_label": item["pose_label"],
                                "confidence": round(item["confidence"], 6),
                                "pose_status": pose_status,
                                "region": str(args.region), "target": "heads",
                            })
                        pose_log.flush()
                    tracked_heads = tracker.update(head_detections, source_time)
                    visible_heads = [head for head in tracked_heads if head["detected"]]
                    confirmed_heads = [
                        head for head in visible_heads
                        if head["hits"] >= MIN_TRACK_HITS
                        and 0 <= tracker._center(head["box"])[0] < width
                        and 0 <= tracker._center(head["box"])[1] < height
                    ]
                    tracked_class_people = person_class_tracker.update(
                        class_person_detections, source_time
                    )
                    visible_class_people = [
                        person for person in tracked_class_people if person["detected"]
                    ]
                    confirmed_class_people = [
                        person for person in visible_class_people
                        if person["hits"] >= MIN_TRACK_HITS
                        and 0 <= person_class_tracker._center(person["box"])[0] < width
                        and 0 <= person_class_tracker._center(person["box"])[1] < height
                    ]
                    head_count = count_filter.estimate(
                        len(head_detections), len(confirmed_heads), args.smoothing
                    )
                    person_count = person_count_filter.estimate(
                        len(class_person_detections), len(confirmed_class_people), args.smoothing
                    )
                    stats["frame_count"] += 1
                    stats["head_total"] += head_count
                    stats["head_max"] = max(stats["head_max"], head_count)
                    stats["person_total"] += person_count
                    stats["person_max"] = max(stats["person_max"], person_count)
                    frame_writer.writerow({
                        **groups,
                        "smoothing": args.smoothing,
                        "median_window": args.median_window,
                        "confirmed_count": len(confirmed_heads),
                        "region": str(args.region),
                        "pose_status": pose_status,
                        "pose_ms": round(pose_ms, 3) if detect_faces else "",
                        "usable_faces": len(faces) if detect_faces else "",
                        "frame": source_frame_index,
                        "timestamp_seconds": round(source_time, 3),
                        "detected_count": len(head_detections),
                        "smoothed_count": head_count,
                        "detected_head_count": len(head_detections),
                        "detected_person_count": len(class_person_detections),
                        "head_count": head_count,
                        "person_count": person_count,
                        "confirmed_head_tracks": len(confirmed_heads),
                        "confirmed_person_tracks": len(confirmed_class_people),
                        "inference_ms": round(inference_ms, 3),
                        "processing_fps": round(processing_fps, 3),
                        "width": width,
                        "height": height,
                        "source": source_label,
                        "source_fps_reported": (
                            round(source_fps_reported, 3)
                            if source_fps_reported > 1
                            else ""
                        ),
                        "model": args.model,
                        "confidence": args.confidence,
                        "imgsz": args.imgsz,
                        "preprocess": args.preprocess,
                        "roi_filter": person_detector.enable_roi_filter,
                        "tiling": "enabled" if person_detector.enable_tiling else "off",
                        "window_fullscreen": str(fullscreen).lower(),
                    })
                    if args.headless:
                        if args.max_frames and source_frame_index >= args.max_frames:
                            break
                        continue

                    args.region.draw(frame)
                    for person in (confirmed_class_people if args.smoothing == "tracked" else visible_class_people):
                        x1, y1, x2, y2 = (int(value) for value in person["box"])
                        color = (30, 185, 255) if person["detected"] else (20, 135, 190)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
                        draw_text(frame, f"PERSON {person['score']:.0%}",
                                  (x1, min(height - 8, y2 + 18)), color, 0.42, 1)
                    for face_box, _ in args.region.select(faces, width, height):
                        left, top, right, bottom = map(int, face_box)
                        cv2.rectangle(frame, (left, top), (right, bottom), (255, 190, 60), 1)
                    for person in (confirmed_heads if args.smoothing == "tracked" else visible_heads):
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
                                f"Phat hien {person['score']:.0%}"
                                if person["detected"]
                                else "Uoc luong tam thoi"
                            ),
                            (x1, max(24, y1 - 8)),
                            color=color,
                        )

                    elapsed = now - started_clock
                    average_head_count = stats["head_total"] / stats["frame_count"]
                    average_person_count = stats["person_total"] / stats["frame_count"]
                    overlay = frame.copy()
                    cv2.rectangle(overlay, (12, 12), (530, 255), (20, 28, 40), -1)
                    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
                    draw_text(frame, "CLASSROOM | YOLO26n HEAD + PERSON", (24, 38), (90, 220, 255), 0.56, 2)
                    draw_text(
                        frame,
                        f"Head: {head_count} | Person: {person_count}",
                        (24, 68), scale=0.65, thickness=2,
                    )
                    draw_text(frame,
                              f"Head TB/cao: {average_head_count:.1f}/{stats['head_max']} | Person TB/cao: {average_person_count:.1f}/{stats['person_max']}",
                              (24, 96), scale=0.43)
                    draw_text(
                        frame,
                        (
                            f"Track Head/Person: {len(visible_heads)}/{len(visible_class_people)} | "
                            f"Huong: {pose_status}"
                        ),
                        (24, 121),
                    )
                    fps_label = (
                        f"FPS xu ly: {processing_fps:.1f}"
                        if processing_fps
                        else "FPS xu ly: ..."
                    )
                    draw_text(frame, f"Ve bang: {groups['board_count']} | Khac: {groups['other_count']} | "
                              f"Chua ro: {groups['unknown_count']}", (24, 221))
                    draw_text(frame, fps_label, (24, 146))
                    draw_text(
                        frame,
                        f"Thoi gian: {int(elapsed // 60):02d}:{int(elapsed % 60):02d}",
                        (24, 171),
                    )
                    draw_text(
                        frame,
                        f"Nguon: {source_label} | {width}x{height}",
                        (24, 196),
                    )
                    if camera_signal_warning:
                        draw_text(
                            frame,
                            "CAMERA KHONG CO TIN HIEU HINH ANH",
                            (24, 246),
                            (60, 90, 255),
                            0.62,
                            2,
                        )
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
                if mode in ("camera", "video"):
                    draw_mode_button(frame, "NAP ANH", button_rects, "open_image", 18)
                    if mode == "video":
                        draw_mode_button(frame, "CAMERA", button_rects, "camera", 206)
                else:
                    draw_mode_button(frame, "NAP ANH", button_rects, "open_image", 18)
                    draw_mode_button(frame, "CAMERA", button_rects, "camera", 206)
                cv2.imshow(WINDOW_NAME, frame)

                key = cv2.waitKey(1) & 0xFF
                action = pending_action["value"]
                pending_action["value"] = None
                if action == "open_image":
                    path = choose_image_file()
                    if path:
                        try:
                            image_frame, _, _ = load_image_for_count(path, head_detector_holder)
                            image_name = Path(path).name
                            mode = "image"
                            show_image_at_original_size(image_frame)
                        except ValueError as error:
                            print(error)
                elif action == "camera":
                    if not is_camera or camera is None:
                        next_camera, next_index = find_next_camera(-1)
                        if next_camera is None:
                            print("Không tìm thấy camera trong các chỉ số 0-5.")
                            continue
                        if camera is not None:
                            camera.release()
                        camera, camera_index = next_camera, next_index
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
                        person_class_tracker.reset()
                        person_count_filter.reset()
                    else:
                        print("Không tìm thấy camera trong các chỉ số 0-5.")
                if key in (ord("f"), ord("F")) and mode in ("camera", "video"):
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
                elif key in (ord("+"), ord("=")) and mode in ("camera", "video"):
                    preview_scale = min(1.5, preview_scale * 1.1)
                    if not fullscreen:
                        resize_camera_window(width, height, preview_scale)
                elif key in (ord("-"), ord("_")) and mode in ("camera", "video"):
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
                        person_class_tracker.reset()
                        person_count_filter.reset()
                        print(f"Đã chuyển sang camera {camera_index}.")
                elif key in (ord("i"), ord("I")):
                    path = choose_image_file()
                    if path:
                        try:
                            image_frame, _, _ = load_image_for_count(path, head_detector_holder)
                            image_name = Path(path).name
                            mode = "image"
                            show_image_at_original_size(image_frame)
                        except ValueError as error:
                            print(error)
                elif key in (ord("q"), 27):
                    break
                if mode == "camera" and (action == "camera" or key in (ord("c"), ord("C"))):
                    if source_label != f"camera:{camera_index}":
                        profile = None
                    is_camera = True
                    source_label = f"camera:{camera_index}"
                    source_fps_reported = camera.get(cv2.CAP_PROP_FPS)
                    previous_frame_started = None
                    camera_properties_reported = False
                    camera_signal_warning = False
                    blank_dark_frames = 0
                if args.max_frames and source_frame_index >= args.max_frames:
                    break
    finally:
        frame_log.close()
        if pose_log is not None:
            pose_log.close()
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()

    duration = time.monotonic() - started_clock
    path = save_session(stats, started_at, duration, args.output)
    print(f"Da luu thong ke cua phien vao: {path}")


if __name__ == "__main__":
    main()
