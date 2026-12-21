"""SMART ROOM — Hệ thống phòng học thông minh:
- Nhận diện đa khuôn mặt thời gian thực (YuNet + Affine Alignment + SFace 128D)
- Đồng bộ điểm danh điện thoại và buổi học từ server.py
- Quan sát hướng đầu từng track (MediaPipe + solvePnP), không kết luận mức độ tập trung
- Trực quan hóa pipeline Xử lý ảnh số Chương 5 (phím D)

Chạy: .venv\\Scripts\\python.exe smart_room.py
Phím tắt:
  E       : Đăng ký khuôn mặt sinh viên mới (nhập MSSV + Họ tên, tự chụp 5 mẫu nét)
  D       : Bật/tắt cửa sổ Debug Pipeline Xử lý ảnh số (LAB/CLAHE + Sobel/Adaptive + Aligned)
  S/Space : Chụp frame camera hiện tại & quét chi tiết
  I       : Nạp ảnh lớp học từ máy (hỗ trợ đường dẫn tiếng Việt)
  R       : Xuất báo cáo điểm danh & tập trung ra file CSV ngay lập tức
  C       : Đổi camera (webcam laptop <-> camera ảo Camo)
  F       : Bật/tắt toàn màn hình
  Q / ESC : Đóng camera, xuất CSV; buổi học trên server vẫn tiếp tục
"""

import os
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont
from tkinter import filedialog, simpledialog
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import psutil
from ultralytics import YOLO

from config import (
    ATTENDANCE_CONFIRM_FRAMES,
    CAMERA_FPS,
    CAMERA_READ_FAILURE_LIMIT,
    CAMERA_RECONNECT_INTERVAL_SECONDS,
    CAMERA_RESCAN_INTERVAL_SECONDS,
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    CAMERA_PROCESS_MAX_WIDTH,
    CAMERA_POSE_MAX_WIDTH,
    CAMERA_HEAD_INTERVAL_SECONDS,
    CAMERA_UNKNOWN_REFRESH_FRAMES,
    DEFAULT_CLASS_NAME,
    ENROLL_SAMPLES_REQUIRED,
    INATTENTIVE_AFTER_SECONDS,
    MAX_CAMERA_INDEX,
    MIN_FACE_SHARPNESS_LAPLACIAN,
    OUTPUTS_DIR,
    POSE_CHECK_INTERVAL,
    RECOGNIZE_REFRESH_INTERVAL,
    WINDOW_NAME as CAMERA_TITLE,
    YOLO_HEAD_CAMERA_MODEL_PATH,
    YOLO_HEAD_CONF_THRESHOLD,
    YOLO_HEAD_COUNT_MIN_CONFIDENCE,
    YOLO_PERSON_CONF_THRESHOLD,
    YOLO_HEAD_IMAGE_SIZE,
    YOLO_HEAD_IMAGE_MODEL_PATH,
    YOLO_PERSON_MODEL_PATH,
    YOLO_PERSON_SPECIALIST_CONF_THRESHOLD,
    YOLO_PERSON_SPECIALIST_IMAGE_SIZE,
    is_yolo_model_path_available,
)
from database.attendance_db import AttendanceDB
from vision.face_recognizer import FaceRecognitionEngine
from vision.head_pose import AttentionMonitor, HeadPoseEstimator, match_poses_one_to_one
from vision.liveness import ClassroomLivenessTracker
from vision.preprocess import ImagePreprocessor
from vision.tracker import PersonTracker, TemporalCountFilter, update_identity, IdentityResolver
from vision.classroom_sync import ClassroomSync
from vision.camera_connection import CameraReadMonitor, reconnect_due
from concurrent.futures import ThreadPoolExecutor


@lru_cache(maxsize=64)
def _font(scale, thickness=1):
    size = max(10, round(30 * scale))
    for family in ("segoeuib.ttf" if thickness > 1 else "segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(family, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


@lru_cache(maxsize=256)
def _text_mask(text, scale, thickness):
    font = _font(scale, thickness)
    left, top, right, bottom = font.getbbox(text, anchor="ls")
    mask = Image.new("L", (right-left, bottom-top))
    ImageDraw.Draw(mask).text((-left, -top), text, font=font, fill=255, anchor="ls")
    return left, top, np.asarray(mask)


def draw_text(
    image: np.ndarray,
    text: str,
    xy: Tuple[int, int],
    color=(240, 245, 255),
    scale: float = 0.55,
    thickness: int = 1,
) -> None:
    if not text.strip():
        return
    left, top, mask = _text_mask(text, scale, thickness)
    h, w = mask.shape
    x = max(0, min(xy[0] + left, image.shape[1] - w))
    y = max(0, min(xy[1] + top, image.shape[0] - h))
    roi = image[y:y+h, x:x+w]
    alpha = mask[:roi.shape[0], :roi.shape[1], None].astype(np.uint16)
    roi[:] = (roi * (255 - alpha) + np.asarray(color, dtype=np.uint16) * alpha + 127) // 255


def imread_unicode(path: str) -> Optional[np.ndarray]:
    """Đọc ảnh hỗ trợ đường dẫn có dấu tiếng Việt trên Windows."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except OSError:
        return None


WINDOW_NAME = "SMART ROOM | Camera" if os.name == "nt" else CAMERA_TITLE


DEBUG_WINDOW_NAME = "SMART ROOM | Debug"


def open_camera(camera_index: int) -> Optional[cv2.VideoCapture]:
    backend_name = os.environ.get("SMART_ROOM_CAMERA_BACKEND", "MSMF").upper()
    backend = (cv2.CAP_MSMF if backend_name == "MSMF" else cv2.CAP_DSHOW) if os.name == "nt" else cv2.CAP_ANY
    if backend == cv2.CAP_MSMF:
        os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
        # Request one media format at open time to avoid three device restarts.
        cap = cv2.VideoCapture(camera_index, backend, [
            cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT,
            cv2.CAP_PROP_FPS, CAMERA_FPS,
        ])
        if not cap.isOpened():
            cap = cv2.VideoCapture(camera_index, backend)
    else:
        cap = cv2.VideoCapture(camera_index, backend)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        cap.release()
        return None
    # Virtual webcams can need a few frames before their first usable image.
    ok = False
    for _ in range(8):
        ok, first_frame = cap.read()
        if ok and first_frame is not None and first_frame.size:
            break
        ok = False
        time.sleep(0.05)
    if not ok:
        cap.release()
        return None
    print(f"[CAMERA] Mở được index={camera_index}, backend={cap.getBackendName()}")
    return cap


def find_next_camera(current_index: int) -> Tuple[Optional[cv2.VideoCapture], Optional[int]]:
    if current_index < 0 and os.environ.get("SMART_ROOM_CAMERA_INDEX") is not None:
        idx = int(os.environ["SMART_ROOM_CAMERA_INDEX"])
        cap = open_camera(idx)
        return (cap, idx) if cap is not None else (None, None)
    for offset in range(1, MAX_CAMERA_INDEX + 2):
        idx = (current_index + offset) % (MAX_CAMERA_INDEX + 1)
        if idx == current_index:
            continue
        cap = open_camera(idx)
        if cap is not None:
            return cap, idx
    return None, None


def prompt_enroll_student() -> Optional[Tuple[str, str]]:
    """Mở hộp thoại ngắn nhập MSSV và Họ tên để đăng ký khuôn mặt."""
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        sid = simpledialog.askstring("Đăng ký sinh viên", "Nhập mã số sinh viên (MSSV):", parent=root)
        if not sid or not sid.strip():
            return None
        name = simpledialog.askstring("Đăng ký sinh viên", "Nhập họ và tên sinh viên:", parent=root)
        if not name or not name.strip():
            return None
        return sid.strip(), name.strip()
    finally:
        root.destroy()


def choose_image_file() -> str:
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        return filedialog.askopenfilename(
            parent=root,
            title="Chọn ảnh lớp học",
            filetypes=[("Anh", "*.jpg *.jpeg *.png *.bmp"), ("Tat ca", "*.*")],
        )
    finally:
        root.destroy()


def draw_buttons(
    frame: np.ndarray,
    buttons: List[Tuple[str, str]],
    button_rects: Dict[str, Tuple[int, int, int, int]],
) -> None:
    """Vẽ thanh thao tác rõ ràng ở mép dưới và giữ vùng click khớp với nút."""
    h, w = frame.shape[:2]
    scale = max(0.75, min(1.15, min(w / 1280.0, h / 720.0)))
    btn_h = max(38, int(46 * scale))
    gap = max(5, int(8 * scale))
    font_scale = 0.52 * scale
    pad_x = max(12, int(20 * scale))
    widths = [max(int(105 * scale), round(_font(font_scale).getlength(label)) + pad_x * 2)
              for _, label in buttons]
    button_rects.clear()
    rows = [list(range(len(buttons)))]
    if sum(widths) + gap * max(0, len(buttons) - 1) > w - 24:
        split = (len(buttons) + 1) // 2
        rows = [list(range(split)), list(range(split, len(buttons)))]

    bottom = h - max(10, int(14 * scale))
    overlay = frame.copy()
    toolbar_top = max(0, bottom - len(rows) * (btn_h + gap) - 7)
    cv2.rectangle(overlay, (8, toolbar_top), (w - 8, h - 7), (18, 26, 38), -1)
    cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)

    for row_number, indexes in enumerate(rows):
        row_width = sum(widths[i] for i in indexes) + gap * max(0, len(indexes) - 1)
        right = min(w - 16, (w + row_width) // 2)
        y2 = bottom - (len(rows) - 1 - row_number) * (btn_h + gap)
        y1 = max(4, y2 - btn_h)
        for i in reversed(indexes):
            action_name, label = buttons[i]
            btn_w = widths[i]
            x2 = right
            x1 = max(8, x2 - btn_w)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (34, 49, 70), -1)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (105, 155, 205), 1)
            tw = round(_font(font_scale).getlength(label))
            tx = x1 + max(5, (btn_w - tw) // 2)
            ty = y1 + (btn_h + int(12 * scale)) // 2
            draw_text(frame, label, (tx, ty), (245, 249, 255), font_scale, 1)
            button_rects[action_name] = (x1, y1, x2, y2)
            right = x1 - gap


def _model_display_name(model_path: Path) -> str:
    """Prefer a run name over generic Ultralytics files such as best.pt."""
    model_path = Path(model_path)
    if model_path.stem.lower() in {"best", "last"} and model_path.parent.name.lower() == "weights":
        return model_path.parent.parent.name
    return model_path.stem


def _require_head_model(model_path: Path) -> Path:
    """Fail clearly instead of silently starting a camera with no Head detector."""
    model_path = Path(model_path)
    if not is_yolo_model_path_available(model_path):
        raise FileNotFoundError(
            f"Required Head/Person YOLO26n model not found: {model_path}. "
            "Restore the model file or set SMART_ROOM_HEAD_MODEL to a local checkpoint/export."
        )
    return model_path


def _detect_yolo_classes(
    yolo_model: Optional[YOLO],
    bgr_frame: np.ndarray,
    conf: float = YOLO_HEAD_CONF_THRESHOLD,
    person_model: Optional[YOLO] = None,
    person_conf: float = YOLO_PERSON_SPECIALIST_CONF_THRESHOLD,
) -> Tuple[List[Tuple[int, int, int, int, float]], List[Tuple[int, int, int, int, float]]]:
    """Return independent boxes, optionally using a dedicated Person YOLO26n."""
    if yolo_model is None:
        return [], []
    h, w = bgr_frame.shape[:2]
    names = yolo_model.names
    if isinstance(names, list):
        names = dict(enumerate(names))
    head_ids = {int(k) for k, v in names.items() if str(v).strip().lower() == "head"}
    person_ids = {int(k) for k, v in names.items() if str(v).strip().lower() == "person"}
    if len(names) != 2 or len(head_ids) != 1 or len(person_ids) != 1:
        raise ValueError(f"SMART ROOM cần model YOLO26n có đúng lớp head và person: {names}")
    res = yolo_model.predict(
        bgr_frame, imgsz=YOLO_HEAD_IMAGE_SIZE, conf=conf, iou=0.65, max_det=700, verbose=False
    )[0]
    if (res.boxes is None or len(res.boxes) == 0) and person_model is None:
        return [], []
    heads, persons = [], []
    for box in res.boxes or []:
        class_id = int(box.cls.item())
        if class_id not in head_ids | person_ids:
            continue
        score = float(box.conf.item())
        # The shared low inference floor protects Person recall. Weak Head
        # candidates (often raised hands) are excluded from the Head counter.
        if class_id in head_ids and score < YOLO_HEAD_COUNT_MIN_CONFIDENCE:
            continue
        if class_id in person_ids and (person_model is not None or score < YOLO_PERSON_CONF_THRESHOLD):
            continue
        box = box.xyxy[0].cpu().numpy()
        x1 = max(0, int(round(float(box[0]))))
        y1 = max(0, int(round(float(box[1]))))
        x2 = min(w - 1, int(round(float(box[2]))))
        y2 = min(h - 1, int(round(float(box[3]))))
        if x2 - x1 >= 14 and y2 - y1 >= 14:
            if class_id in head_ids:
                heads.append((x1, y1, x2, y2, float(score)))
            elif person_model is None:
                persons.append((x1, y1, x2, y2, float(score)))
    if person_model is not None:
        names = person_model.names
        if isinstance(names, list):
            names = dict(enumerate(names))
        person_only_ids = {int(k) for k, v in names.items() if str(v).strip().lower() == "person"}
        if len(names) != 1 or len(person_only_ids) != 1:
            raise ValueError(f"SMART ROOM person specialist must contain only 'person': {names}")
        result = person_model.predict(
            bgr_frame, imgsz=YOLO_PERSON_SPECIALIST_IMAGE_SIZE, conf=person_conf,
            iou=0.5, max_det=700, verbose=False,
        )[0]
        if result.boxes is not None:
            for box in result.boxes:
                if int(box.cls.item()) not in person_only_ids:
                    continue
                coords = box.xyxy[0].cpu().numpy()
                x1 = max(0, int(round(float(coords[0]))))
                y1 = max(0, int(round(float(coords[1]))))
                x2 = min(w - 1, int(round(float(coords[2]))))
                y2 = min(h - 1, int(round(float(coords[3]))))
                if x2 - x1 >= 14 and y2 - y1 >= 14:
                    persons.append((x1, y1, x2, y2, float(box.conf.item())))
    return heads, persons


def _detect_yolo_heads(
    yolo_model: Optional[YOLO],
    bgr_frame: np.ndarray,
    conf: float = YOLO_HEAD_CONF_THRESHOLD,
) -> List[Tuple[int, int, int, int, float]]:
    """Compatibility helper for static image paths that only fuse head boxes."""
    heads, _ = _detect_yolo_classes(yolo_model, bgr_frame, conf)
    return heads


def _fuse_faces_and_heads(
    face_dets: List[dict],
    yolo_heads: List[Tuple[int, int, int, int, float]],
) -> List[dict]:
    """Hợp nhất khuôn mặt YuNet (nhận diện tên) + đầu YOLO (đếm đủ tổng sĩ số toàn lớp)."""
    fused = list(face_dets)
    for hx1, hy1, hx2, hy2, hscore in yolo_heads:
        hcx, hcy = (hx1 + hx2) * 0.5, (hy1 + hy2) * 0.5
        h_area = max(1, (hx2 - hx1) * (hy2 - hy1))
        covered = False
        for f in face_dets:
            fx1, fy1, fx2, fy2 = f["box"]
            fcx, fcy = (fx1 + fx2) * 0.5, (fy1 + fy2) * 0.5
            if (hx1 <= fcx <= hx2 and hy1 <= fcy <= hy2) or (fx1 <= hcx <= fx2 and fy1 <= hcy <= fy2):
                covered = True
                break
            ix1, iy1 = max(hx1, fx1), max(hy1, fy1)
            ix2, iy2 = min(hx2, fx2), min(hy2, fy2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            f_area = max(1, (fx2 - fx1) * (fy2 - fy1))
            if inter / max(1, h_area + f_area - inter) >= 0.20:
                covered = True
                break
        if not covered:
            fused.append({"box": (hx1, hy1, hx2, hy2), "score": hscore, "raw": None})
    return fused


def scan_static_image(
    bgr_image: np.ndarray,
    preprocessor: ImagePreprocessor,
    face_engine: FaceRecognitionEngine,
    image_pose_estimator: HeadPoseEstimator,
    gallery: Dict[str, dict],
    yolo_head_model: Optional[YOLO] = None,
    yolo_person_model: Optional[YOLO] = None,
) -> Tuple[np.ndarray, int, int, int]:
    """Quét ảnh tĩnh, giữ Head count và Person count độc lập."""
    enhanced, _ = preprocessor.enhance_illumination(bgr_image)
    face_dets = face_engine.detect_faces(enhanced)
    yolo_heads, yolo_people = _detect_yolo_classes(
        yolo_head_model, bgr_image, person_model=yolo_person_model
    )
    detections = _fuse_faces_and_heads(face_dets, yolo_heads)
    rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
    pose_faces = image_pose_estimator.process(rgb)

    pseudo_tracks = [
        {"id": i + 1, "box": det["box"]}
        for i, det in enumerate(detections)
    ]
    monitor = AttentionMonitor()
    per_track, summary = monitor.update(pseudo_tracks, pose_faces, time.monotonic())

    canvas = bgr_image.copy()
    recognized_count = 0
    for idx, det in enumerate(detections):
        tid = idx + 1
        x1, y1, x2, y2 = det["box"]
        if det.get("raw") is not None:
            _, emb = face_engine.align_and_extract(enhanced, det["raw"])
            sid, full_name, sim = face_engine.match_embedding(emb, gallery)
            if sid is not None:
                recognized_count += 1
                id_label = f"{sid} - {full_name} ({sim:.2f})"
            else:
                id_label = f"Unknown ({det['score']:.0%})"
        else:
            id_label = f"SV (Đầu {det['score']:.0%})"

        att = per_track.get(tid, {})
        status = att.get("status", "unknown")
        if status == "facing":
            color = (0, 210, 100)
            pose_label = f"HƯỚNG BẢNG (Y:{att['yaw']:.0f} P:{att['pitch']:.0f})"
        elif status == "distracted":
            color = (0, 90, 255)
            pose_label = f"{att.get('reason', 'LỆCH')} (Y:{att['yaw']:.0f} P:{att['pitch']:.0f})"
        else:
            color = (0, 195, 255)
            pose_label = "HƯỚNG: CHƯA RÕ"

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        draw_text(canvas, id_label, (x1, max(22, y1 - 24)), color, 0.52, 1)
        draw_text(canvas, pose_label, (x1, max(40, y1 - 6)), color, 0.46, 1)

    # Panel tổng kết gọn, giữ toàn bộ số liệu trong vùng nền
    panel_right = min(canvas.shape[1] - 12, 600)
    overlay = canvas.copy()
    cv2.rectangle(overlay, (12, 12), (panel_right, 166), (18, 26, 38), -1)
    cv2.addWeighted(overlay, 0.80, canvas, 0.20, 0, canvas)
    cv2.rectangle(canvas, (12, 12), (panel_right, 166), (90, 190, 235), 1)
    draw_text(canvas, "SMART ROOM | PHÂN TÍCH ẢNH LỚP", (24, 39), (90, 220, 255), 0.58, 2)
    draw_text(canvas, f"Khuôn mặt: {len(detections)} | Đã nhận diện: {recognized_count}", (24, 69), scale=0.55)
    draw_text(
        canvas,
        f"Hướng bảng: {summary['facing']} | Lệch hướng: {summary['distracted']} | Chưa rõ: {summary['unknown']}",
        (24, 97),
        (140, 240, 180),
        0.49,
    )
    draw_text(canvas, f"HEAD: {len(detections)} | PERSON BOXES: {len(yolo_people)}", (24, 126), (235, 245, 255), 0.52, 1)
    draw_text(canvas, "Bấm TRỰC TIẾP để quay lại", (24, 151), (190, 210, 230), 0.43)
    for x1, y1, x2, y2, score in yolo_people:
        box_color = (35, 155, 235)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 1)
        label = f"PERSON BOX {score:.0%}"
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0]
        label_y = y1 - 4 if y1 > 30 else min(canvas.shape[0] - 8, y1 + label_size[1] + 10)
        label_top = max(0, label_y - label_size[1] - 8)
        label_right = min(canvas.shape[1] - 1, x1 + label_size[0] + 12)
        cv2.rectangle(canvas, (x1, label_top), (label_right, label_y + 3), (18, 26, 38), -1)
        draw_text(canvas, label, (x1 + 6, label_y - 3), (180, 215, 250), 0.42, 1)
    return canvas, len(detections), recognized_count, len(yolo_people)


def position_camera_window():
    width, height = CAMERA_WIDTH, CAMERA_HEIGHT
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        area = wintypes.RECT()
        if ctypes.windll.user32.SystemParametersInfoW(48, 0, ctypes.byref(area), 0):
            available_w = area.right - area.left
            available_h = area.bottom - area.top
            ratio = min(1, available_w * .9 / width, (available_h - 80) / height)
            width, height = round(width * ratio), round(height * ratio)
            cv2.moveWindow(WINDOW_NAME, area.left + (available_w-width-16)//2,
                           area.top + (available_h-height-40)//2)
    cv2.resizeWindow(WINDOW_NAME, width, height)


def main() -> None:
    import torch
    torch.set_num_threads(min(4, torch.get_num_threads()))
    cv2.setNumThreads(2)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    db = AttendanceDB()
    server_url = os.environ.get("SMART_ROOM_SERVER_URL", "http://127.0.0.1:8080").rstrip("/")
    sync = ClassroomSync(
        server_url,
        os.environ.get("SMART_ROOM_CAMERA_TOKEN", ""),
        outbox_db=db,
    )
    try:
        dashboard = sync.connect()
    except Exception as error:
        print(f"[SMART ROOM] Hãy chạy server.py trước ({server_url}): {error}")
        return
    session_id = int(dashboard["session"]["id"])
    session_class_name = dashboard["session"]["class_name"]
    gallery = db.load_gallery(only_active=True, session_id=session_id)
    gallery_sig = db.get_gallery_signature(session_id=session_id)
    checked_in_students = {
        row["student_id"]: {**row, "time": row["checked_in_at"][11:19]}
        for row in dashboard["attendance"]
    }

    try:
        _require_head_model(YOLO_HEAD_CAMERA_MODEL_PATH)
    except FileNotFoundError as error:
        print(f"[SMART ROOM] {error}")
        sync.close()
        return

    preprocessor = ImagePreprocessor()
    tracker = PersonTracker()
    count_filter = TemporalCountFilter()
    body_tracker = PersonTracker()
    body_count_filter = TemporalCountFilter()
    attention_monitor = AttentionMonitor()
    identity_resolver = IdentityResolver()
    session_is_open = bool(dashboard["session"]["is_open"])
    liveness_tracker = ClassroomLivenessTracker()

    camera: Optional[cv2.VideoCapture] = None
    camera_index: Optional[int] = None
    camera_retry_enabled = True
    camera_read_monitor = CameraReadMonitor(CAMERA_READ_FAILURE_LIMIT)
    last_camera_retry_t = float("-inf")
    last_camera_rescan_t = float("-inf")
    video_pose: Optional[HeadPoseEstimator] = None
    image_pose: Optional[HeadPoseEstimator] = None
    face_engine: Optional[FaceRecognitionEngine] = None
    yolo_cam_head: Optional[YOLO] = None
    yolo_img_head: Optional[YOLO] = None
    yolo_cam_person: Optional[YOLO] = None
    yolo_img_person: Optional[YOLO] = None
    cached_yolo_heads: List[Tuple[int, int, int, int, float]] = []
    cached_yolo_people: List[Tuple[int, int, int, int, float]] = []

    # Trạng thái UI & điều khiển
    mode = "camera"
    fullscreen = False
    auto_cam_checkin = False  # Check-in chính thức qua điện thoại; camera mặc định chỉ quan sát.
    image_frame: Optional[np.ndarray] = None
    status_banner = f"Phiên #{session_id} | Lớp {session_class_name} | Đã đăng ký: {len(gallery)} SV"
    banner_until = time.monotonic() + 6.0

    # Trạng thái đăng ký sinh viên (Enroll)
    enroll_state: Optional[dict] = None  # {student_id, full_name, collected, last_capture_t}

    button_rects: Dict[str, Tuple[int, int, int, int]] = {}
    pending_action = {"value": None}

    stats = {"frame_count": 0, "person_total": 0, "person_max": 0}
    started_clock = time.monotonic()
    latest_pose_faces: List[dict] = []
    latest_pose_time = 0.0
    sent_cam_checkins = set()
    latest_pose_time = 0.0
    scan_frame: Optional[np.ndarray] = None

    def set_banner(msg: str, seconds: float = 4.0) -> None:
        nonlocal status_banner, banner_until
        status_banner = msg
        banner_until = time.monotonic() + seconds
        print(f"[SMART ROOM] {msg}")

    def mouse_callback(event, x, y, _flags, _param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        # HighGUI passes coordinates already mapped to the displayed image.
        fx, fy = x, y
        for action_name, (x1, y1, x2, y2) in button_rects.items():
            if x1 <= fx <= x2 and y1 <= fy <= y2:
                pending_action["value"] = action_name
                break

    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="camera-analysis")
    pending = None
    marks = None
    head_count = person_count = 0
    att_summary = dict(facing=0, distracted=0, unknown=0)
    processing_fps = 0.0
    last_processed = None
    processed = 0

    debug_mode = False
    debug_sample = None

    def toggle_debug():
        nonlocal debug_mode, debug_sample
        if debug_mode:
            try:
                cv2.destroyWindow(DEBUG_WINDOW_NAME)
            except cv2.error:
                pass
        else:
            cv2.namedWindow(DEBUG_WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(DEBUG_WINDOW_NAME, 840, 500)
        debug_sample = None
        debug_mode = not debug_mode

    def flush_episodes():
        offset = time.time() - time.monotonic()
        for event in attention_monitor.drain():
            start = event.pop('started_mono') + offset
            end = event.pop('ended_mono') + offset
            se = db.get_session(session_id)
            if not se:
                continue
            if se.get('ended_at'):
                closed = datetime.strptime(se['ended_at'], '%Y-%m-%d %H:%M:%S').timestamp()
                end = min(end, closed)
            if end <= start:
                continue
            event['duration_sec'] = min(event['duration_sec'], end-start)
            sync.event({**event, 'session_id': session_id, 'started_at': start, 'ended_at': end})

    def drain_analysis():
        # Never reset trackers or share inference engines while a frame is in use.
        nonlocal pending, marks, cached_yolo_heads, cached_yolo_people, last_processed, processed
        nonlocal head_count, person_count, att_summary, last_head_detection_t
        if pending is not None:
            pending.result()
        attention_monitor.reset(time.monotonic(), 'camera_or_session_boundary')
        flush_episodes()
        identity_resolver.reset()
        tracker.reset()
        liveness_tracker.reset()
        if debug_mode:
            toggle_debug()
        pending = marks = last_processed = None
        processed = 0
        cached_yolo_heads, cached_yolo_people = [], []
        last_head_detection_t = float("-inf")
        head_count = person_count = 0
        att_summary = dict(facing=0, distracted=0, unknown=0)

    try:
        face_engine = FaceRecognitionEngine()
        video_pose = HeadPoseEstimator(mode="video")
        image_pose = HeadPoseEstimator(mode="image")
        if is_yolo_model_path_available(YOLO_HEAD_CAMERA_MODEL_PATH):
            yolo_cam_head = YOLO(str(YOLO_HEAD_CAMERA_MODEL_PATH))
        if is_yolo_model_path_available(YOLO_HEAD_IMAGE_MODEL_PATH):
            yolo_img_head = YOLO(str(YOLO_HEAD_IMAGE_MODEL_PATH))
        else:
            yolo_img_head = yolo_cam_head
        if YOLO_PERSON_MODEL_PATH is not None:
            if not is_yolo_model_path_available(YOLO_PERSON_MODEL_PATH):
                raise FileNotFoundError(f"Person specialist weights not found: {YOLO_PERSON_MODEL_PATH}")
            yolo_cam_person = YOLO(str(YOLO_PERSON_MODEL_PATH))
            names = yolo_cam_person.names
            if isinstance(names, list):
                names = dict(enumerate(names))
            if len(names) != 1 or [str(v).strip().lower() for v in names.values()] != ["person"]:
                raise ValueError(f"SMART_ROOM_PERSON_MODEL must be a one-class Person YOLO26n: {names}")
            yolo_img_person = yolo_cam_person
        camera, camera_index = find_next_camera(-1)
        if camera is None:
            mode = "image"
            set_banner("Chưa thấy camera. Đang tự động tìm lại Camo/webcam.", 8.0)
        last_camera_rescan_t = time.monotonic() - CAMERA_RESCAN_INTERVAL_SECONDS

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        position_camera_window()
        cv2.setMouseCallback(WINDOW_NAME, mouse_callback)

        fps_smooth = 0.0
        detection_fps_smooth = 0.0
        fps_start = None
        displayed = 0
        last_server_sync_t = 0.0
        last_gallery_sync_t = 0.0
        last_head_detection_t = float("-inf")
        last_yolo_detection_t = None

        def analysis_image(source):
            height, width = source.shape[:2]
            if width <= CAMERA_PROCESS_MAX_WIDTH:
                return source.copy()
            size = (CAMERA_PROCESS_MAX_WIDTH, max(1, round(height * CAMERA_PROCESS_MAX_WIDTH / width)))
            return cv2.resize(source, size, interpolation=cv2.INTER_AREA)

        def analyze(scan_frame, now, checked_in_students, preview_size):
            nonlocal last_head_detection_t, last_yolo_detection_t, detection_fps_smooth
            nonlocal cached_yolo_heads, cached_yolo_people, latest_pose_faces, latest_pose_time
            nonlocal gallery, gallery_sig, last_gallery_sync_t, last_server_sync_t, enroll_state
            nonlocal processing_fps, last_processed, processed
            if last_processed is None:
                last_processed = now
            else:
                processed += 1
                if now - last_processed >= 1:
                    processing_fps = processed / (now - last_processed)
                    last_processed, processed = now, 0
            frame = scan_frame.copy()
            h, w = frame.shape[:2]
            # 1. Tiền xử lý ảnh số (CIELAB Adaptive Gamma + CLAHE)
            enhanced_bgr, enhance_info = preprocessor.enhance_illumination(frame)
            sample = None

            # 2. Phát hiện khuôn mặt YuNet + YOLO26n Head/Person trong một lượt predict
            raw_detections = face_engine.detect_faces(enhanced_bgr)
            face_detections = [
                det for det in raw_detections
                if preprocessor.validate_roi_ch5(enhanced_bgr, det["box"])
            ]
            if yolo_cam_head is not None and now - last_head_detection_t >= CAMERA_HEAD_INTERVAL_SECONDS:
                cached_yolo_heads, cached_yolo_people = _detect_yolo_classes(
                    yolo_cam_head, scan_frame, person_model=yolo_cam_person
                )
                detection_finished_t = time.monotonic()
                if last_yolo_detection_t is not None:
                    detection_dt = max(detection_finished_t - last_yolo_detection_t, 1e-4)
                    detection_fps_smooth = (
                        0.85 * detection_fps_smooth + 0.15 * (1.0 / detection_dt)
                        if detection_fps_smooth > 0
                        else 1.0 / detection_dt
                    )
                last_yolo_detection_t = detection_finished_t
                last_head_detection_t = now
            detections = _fuse_faces_and_heads(face_detections, cached_yolo_heads)

            # 3. Tracking đa khuôn mặt (giữ grace window chống nhấp nháy)
            tracked = tracker.update(detections, now)
            active_tracks = [t for t in tracked if t["confirmed"]]
            head_count = count_filter.update(len(active_tracks))
            person_dets = [{"box": d[:4], "score": d[4]} for d in cached_yolo_people]
            body_tracks = body_tracker.update(person_dets, now)
            active_body_tracks = [t for t in body_tracks if t["confirmed"]]
            person_count = body_count_filter.update(len(active_body_tracks))

            stats["frame_count"] += 1
            stats["person_total"] += person_count
            stats["person_max"] = max(stats["person_max"], person_count)

            # 4. Ước lượng hướng đầu (MediaPipe FaceLandmarker VIDEO mode)
            pose_updated = False
            if (stats["frame_count"] - 1) % POSE_CHECK_INTERVAL == 0:
                pose_scale = min(1.0, CAMERA_POSE_MAX_WIDTH / w)
                pose_bgr = enhanced_bgr if pose_scale == 1 else cv2.resize(
                    enhanced_bgr, (round(w * pose_scale), round(h * pose_scale)), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(pose_bgr, cv2.COLOR_BGR2RGB)
                ts_ms = int((now - started_clock) * 1000)
                latest_pose_faces = video_pose.process(rgb, ts_ms)
                for pose in latest_pose_faces:
                    pose["center"] = (pose["center"][0] * w / pose_bgr.shape[1],
                                      pose["center"][1] * h / pose_bgr.shape[0])
                latest_pose_time = time.monotonic()
                pose_updated = True

            fresh_poses = latest_pose_faces if time.monotonic() - latest_pose_time <= 0.5 else []
            liveness_map = liveness_tracker.update(
                scan_frame,
                active_tracks,
                match_poses_one_to_one(active_tracks, fresh_poses) if pose_updated else {},
                now,
            )

            # 5. Chế độ đăng ký sinh viên mới (Enroll) nếu đang bật
            if enroll_state is not None:
                if len(detections) == 1:
                    det = detections[0]
                    aligned, emb = face_engine.align_and_extract(enhanced_bgr, det["raw"])
                    sharpness = preprocessor.compute_sharpness(aligned)
                    # Chỉ lấy mẫu khi ảnh đủ nét và cách mẫu trước >= 0.35s
                    if (
                        sharpness >= MIN_FACE_SHARPNESS_LAPLACIAN
                        and now - enroll_state["last_capture_t"] >= 0.35
                    ):
                        db.upsert_student(
                            enroll_state["student_id"],
                            enroll_state["full_name"],
                            session_class_name,
                        )
                        db.add_embedding(enroll_state["student_id"], emb, sharpness)
                        enroll_state["collected"] += 1
                        enroll_state["last_capture_t"] = now
                        if enroll_state["collected"] >= ENROLL_SAMPLES_REQUIRED:
                            gallery = db.load_gallery(only_active=True, session_id=session_id)
                            tracker.reset()
                            set_banner(
                                f"Đăng ký thành công {enroll_state['student_id']} - {enroll_state['full_name']}!",
                                5.0,
                            )
                            enroll_state = None
                # Vẽ thanh tiến độ đăng ký
                if enroll_state is not None:
                    cv2.rectangle(frame, (w // 2 - 260, 14), (w // 2 + 260, 82), (20, 45, 70), -1)
                    cv2.rectangle(frame, (w // 2 - 260, 14), (w // 2 + 260, 82), (0, 220, 255), 2)
                    draw_text(
                        frame,
                        f"ĐĂNG KÝ: {enroll_state['student_id']} ({enroll_state['collected']}/{ENROLL_SAMPLES_REQUIRED})",
                        (w // 2 - 240, 42),
                        (0, 235, 255),
                        0.62,
                        2,
                    )
                    draw_text(
                        frame,
                        "Giữ một khuôn mặt rõ nét trước camera (nhìn thẳng hoặc nghiêng nhẹ)",
                        (w // 2 - 240, 68),
                        (230, 240, 250),
                        0.46,
                    )

            # 6. Nhận diện khuôn mặt, check-in và ghi nhận hướng đầu quan sát được
            for tr in active_tracks:
                ref = tr["ref"]
                needs_recog = (
                    tr["detected"]
                    and tr["raw"] is not None
                    and (
                        (ref["student_id"] is None and (stats["frame_count"] - ref["last_recog_frame"]) >= CAMERA_UNKNOWN_REFRESH_FRAMES)
                        or (stats["frame_count"] - ref["last_recog_frame"]) >= RECOGNIZE_REFRESH_INTERVAL
                    )
                )
                if needs_recog and enroll_state is None:
                    aligned, emb = face_engine.align_and_extract(enhanced_bgr, tr["raw"])
                    sharpness = preprocessor.compute_sharpness(aligned)
                    sid, full_name, sim = face_engine.match_embedding(emb, gallery)
                    if debug_mode:
                        sample = (aligned, sharpness, sim, now)
                    ref["last_recog_frame"] = stats["frame_count"]

                    update_identity(ref, sid, full_name, sim, ATTENDANCE_CONFIRM_FRAMES, now, sharpness)

            # Establish initial liveness, then resolve ownership for all tracks.
            for tr in active_tracks:
                ref = tr["ref"]
                if ref.get("student_id") and liveness_map.get(tr['id'], {}).get('can_trust_identity'):
                    ref['identity_locked'] = True
            identity_resolver.resolve(tracked, now)
            per_track_att, att_summary = attention_monitor.update(active_tracks, fresh_poses, now)
            flush_episodes()
            for tr in active_tracks:
                ref = tr["ref"]

                # Kiểm tra Liveness (chống giơ điện thoại có ảnh mặt trước cam lớp)
                live_info = liveness_map.get(tr["id"], {})
                is_spoof = bool(live_info.get("is_spoof", False))
                can_trust_id = bool(ref.get("identity_confirmed", False))
                if can_trust_id:
                    is_spoof = False

                # Camera observes; only sends auto-checkin AFTER passing anti-spoof / natural blink
                att_info = per_track_att.get(tr["id"], {})
                sid_known = ref["student_id"]
                if (
                    auto_cam_checkin
                    and sid_known is not None
                    and can_trust_id
                    and sid_known not in checked_in_students
                    and (session_id, sid_known) not in sent_cam_checkins
                ):
                    sent_cam_checkins.add((session_id, sid_known))
                    sync.checkin(
                        {
                            "session_id": session_id,
                            "student_id": sid_known,
                            "similarity": float(ref["similarity"]),
                        }
                    )
                    set_banner(f"CAMERA ĐIỂM DANH: {sid_known} - {ref['full_name']}", 3.5)

                # Vẽ bounding box, danh tính, hướng đầu quan sát và trạng thái liveness
                x1, y1, x2, y2 = (int(v) for v in tr["box"])
                alert_level = att_info.get("alert_level")
                att_status_type = att_info.get("status", "unknown")

                if is_spoof:
                    box_color = (0, 0, 255)    # Đỏ đậm: Giả mạo màn hình ĐT / ảnh tĩnh
                elif not tr["detected"]:
                    box_color = (0, 195, 255)  # Vàng: ước lượng tạm khi miss ngắn
                elif alert_level == "prolonged_direction":
                    box_color = (0, 60, 255)   # Đỏ cam: hướng đầu lệch kéo dài
                elif alert_level == "warning" or att_status_type == "distracted":
                    box_color = (0, 150, 255)  # Cam: Nhắc nhở / lệch hướng
                elif sid_known is not None and can_trust_id:
                    box_color = (0, 215, 105)  # Xanh lá: Người thật đã xác minh
                elif not can_trust_id:
                    box_color = (0, 220, 220)  # Chưa có bằng chứng người thật.
                elif sid_known is not None:
                    box_color = (0, 220, 220)  # Vàng chanh: Đang chờ chớp mắt xác nhận người thật
                else:
                    box_color = (220, 180, 60) # Xanh lam nhạt: Người lạ (Unknown)

                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

                if is_spoof:
                    line1 = f"CẢNH BÁO: {live_info.get('spoof_reason', 'GIẢ MẠO')}"
                elif not can_trust_id:
                    line1 = f"{'XUNG ĐỘT DANH TÍNH' if ref.get('identity_conflict') else 'CHƯA XÁC ĐỊNH'} #{tr['id']}"
                elif sid_known is not None:
                    if sid_known in checked_in_students:
                        badge = " [OK]"
                    elif not can_trust_id:
                        badge = " [CHỚP MẮT XÁC NHẬN]"
                    else:
                        badge = " [CHƯA ĐIỂM DANH]"
                    line1 = f"{sid_known} - {ref['full_name']}{badge} ({ref['similarity']:.2f})"
                elif tr.get("raw") is None:
                    line1 = f"SV #{tr['id']} (Đầu ở xa)"
                else:
                    line1 = f"Unknown #{tr['id']}"

                pose_text = f"HƯỚNG ĐẦU: {att_info.get('alert_text', 'CHƯA RÕ')}"
                if att_info.get("yaw") is not None:
                    pose_text = f"{pose_text} (Y:{att_info['yaw']:.0f} P:{att_info['pitch']:.0f})"

                draw_text(frame, line1, (x1, max(22, y1 - 24)), box_color, 0.52, 1)
                draw_text(frame, pose_text, (x1, max(40, y1 - 6)), box_color, 0.46, 1)

            # Đồng bộ hồ sơ khuôn mặt mới duyệt từ Web/Dashboard mỗi 5 giây
            if now - last_gallery_sync_t >= 5.0:
                last_gallery_sync_t = now
                new_sig = db.get_gallery_signature(session_id=session_id)
                if new_sig != gallery_sig:
                    gallery = db.load_gallery(only_active=True, session_id=session_id)
                    gallery_sig = new_sig
                    attention_monitor.reset(now, 'profile_changed')
                    flush_episodes()
                    tracker.reset()
                    identity_resolver.reset()
                    liveness_tracker.reset()
                    latest_pose_faces = []
                    set_banner(f"Đã đồng bộ hồ sơ mới từ Dashboard ({len(gallery)} SV).", 3.0)

            # Đồng bộ trạng thái quan sát lớp lên Dashboard (server.py) mỗi 2 giây
            if now - last_server_sync_t >= 2.0:
                last_server_sync_t = now
                obs_students = [
                    {"student_id": t["ref"]["student_id"], "full_name": t["ref"]["full_name"]}
                    for t in active_tracks
                    if t["ref"]["student_id"] is not None
                    and t["ref"].get("identity_confirmed", False)
                ]
                unknown_cnt = len(active_tracks) - len(obs_students)
                ram = psutil.virtual_memory()
                sync.observe(
                    {
                        "session_id": session_id,
                        "fps": fps_smooth,
                        "processing_fps": processing_fps,
                        "detection_fps": detection_fps_smooth,
                        "observed_count": head_count,
                        "person_count": person_count,
                        "head_confidence": YOLO_HEAD_COUNT_MIN_CONFIDENCE,
                        "person_confidence": (
                            YOLO_PERSON_SPECIALIST_CONF_THRESHOLD
                            if yolo_cam_person is not None else YOLO_PERSON_CONF_THRESHOLD
                        ),
                        "cpu_usage_percent": psutil.cpu_percent(interval=None),
                        "ram_usage_percent": ram.percent,
                        "app_memory_mb": psutil.Process().memory_info().rss / (1024 * 1024),
                        "model_name": (
                            f"{YOLO_HEAD_CAMERA_MODEL_PATH.name}+{_model_display_name(YOLO_PERSON_MODEL_PATH)}"
                            if yolo_cam_person is not None else YOLO_HEAD_CAMERA_MODEL_PATH.name
                        ),
                        "input_resolution": f"{scan_frame.shape[1]}x{scan_frame.shape[0]}",
                        "camera_index": camera_index,
                        "unknown_count": unknown_cnt,
                        "facing": att_summary["facing"],
                        "distracted": att_summary["distracted"],
                        "unknown_pose": att_summary["unknown"],
                        "observed_students": obs_students,
                    },
                )

            mask = cv2.bitwise_not(cv2.inRange(cv2.absdiff(frame, scan_frame), (0,0,0), (0,0,0)))
            if preview_size != (w, h):
                mask = cv2.resize(mask, preview_size, interpolation=cv2.INTER_NEAREST)
                frame = cv2.resize(frame, preview_size, interpolation=cv2.INTER_NEAREST)
            debug_data = (scan_frame, enhanced_bgr, enhance_info, sample, bool(face_detections)) if debug_mode else None
            return (frame, mask, now), head_count, person_count, att_summary, debug_data

        while True:
            now = time.monotonic()
            if (camera is None and camera_retry_enabled
                    and reconnect_due(now, last_camera_retry_t, CAMERA_RECONNECT_INTERVAL_SECONDS)):
                last_camera_retry_t = now
                reconnected_camera = None
                reconnected_index = camera_index
                if camera_index is not None:
                    reconnected_camera = open_camera(camera_index)
                if (reconnected_camera is None
                        and reconnect_due(now, last_camera_rescan_t, CAMERA_RESCAN_INTERVAL_SECONDS)):
                    last_camera_rescan_t = now
                    reconnected_camera, reconnected_index = find_next_camera(
                        camera_index if camera_index is not None else -1
                    )
                if reconnected_camera is not None:
                    camera = reconnected_camera
                    camera_index = reconnected_index
                    mode = "camera"
                    camera_read_monitor.reset()
                    tracker.reset()
                    count_filter.reset()
                    body_tracker.reset()
                    body_count_filter.reset()
                    attention_monitor.reset()
                    liveness_tracker.reset()
                    latest_pose_faces = []
                    cached_yolo_heads = []
                    cached_yolo_people = []
                    last_yolo_detection_t = None
                    set_banner(f"Đã kết nối lại camera số {camera_index}.", 5.0)
            dashboard, sync_error = sync.snapshot()
            current_session = dashboard["session"]
            if int(current_session["id"]) != session_id or bool(current_session['is_open']) != session_is_open:
                drain_analysis()
                session_id = int(current_session["id"])
                session_is_open = bool(current_session['is_open'])
                session_class_name = current_session["class_name"]
                gallery = db.load_gallery(only_active=True, session_id=session_id)
                gallery_sig = db.get_gallery_signature(session_id=session_id)
                tracker.reset()
                count_filter.reset()
                body_tracker.reset()
                body_count_filter.reset()
                attention_monitor.reset()
                latest_pose_faces = []
                stats = {"frame_count": 0, "person_total": 0, "person_max": 0}
                set_banner(f"Đã chuyển sang buổi #{session_id} - {session_class_name}")
            checked_in_students = {
                row["student_id"]: {**row, "time": row["checked_in_at"][11:19]}
                for row in dashboard["attendance"]
            }
            if mode == "camera" and camera is not None:
                ok, frame = camera.read()
                if not ok:
                    if camera_read_monitor.observe(False):
                        time.sleep(0.03)
                    else:
                        set_banner("Mất tín hiệu camera. Đang tự động kết nối lại Camo/webcam.", 6.0)
                        drain_analysis()
                        camera.release()
                        camera = None
                        mode = "image"
                        camera_retry_enabled = True
                        camera_read_monitor.reset()
                    continue
                camera_read_monitor.observe(True)

                frame = cv2.flip(frame, 1)
                live_source = frame.copy()
                h, w = frame.shape[:2]
                # Keep full-resolution preview pixels. Only resize frames selected for analysis.
                if pending is not None and pending.done():
                    marks, head_count, person_count, att_summary, debug_data = pending.result()
                    if debug_mode and debug_data is not None:
                        raw, enhanced, info, sample, has_face = debug_data
                        if sample is not None:
                            debug_sample = sample
                        if not has_face or (debug_sample and now - debug_sample[3] > 2):
                            debug_sample = None
                        metrics = debug_sample[:3] if debug_sample else (None, 0., 0.)
                        panel = preprocessor.build_debug_panel(raw, enhanced, info, *metrics, render_text=draw_text)
                        cv2.imshow(DEBUG_WINDOW_NAME, panel)
                    pending = None
                if pending is None and session_is_open:
                    scan_frame = analysis_image(frame)
                    pending = worker.submit(analyze, scan_frame, time.monotonic(), checked_in_students, (w, h))
                if marks is not None:
                    pixels, mask, captured = marks
                    if pixels.shape == frame.shape and time.monotonic() - captured < .5:
                        cv2.copyTo(pixels, mask, frame)

                # 7. HUD lớp học: thông tin chính tách dòng, không đè lên vùng nút
                elapsed = now - started_clock
                panel_right = min(w - 12, 650)
                overlay = frame.copy()
                cv2.rectangle(overlay, (12, 12), (panel_right, 154), (18, 26, 38), -1)
                cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
                cv2.rectangle(frame, (12, 12), (panel_right, 154), (90, 190, 235), 1)
                draw_text(
                    frame,
                    f"SMART ROOM | LỚP: {session_class_name} | {fps_smooth:.1f} FPS",
                    (24, 38),
                    (90, 220, 255),
                    0.58, 2,
                )
                draw_text(
                    frame,
                    f"HEAD: {head_count} | PERSON: {person_count} | CHECK-IN: {len(checked_in_students)}/{len(gallery)}",
                    (24, 70),
                    (120, 240, 170),
                    0.55, 2,
                )
                draw_text(
                    frame,
                    f"HƯỚNG BẢNG: {att_summary['facing']} | LỆCH: {att_summary['distracted']} | CHƯA RÕ: {att_summary['unknown']}",
                    (24, 101),
                    (240, 220, 130),
                    0.47,
                )
                draw_text(
                    frame,
                    f"PHIÊN {int(elapsed // 60):02d}:{int(elapsed % 60):02d} | Q THOÁT | C ĐỔI CAM | S CHỤP | D DEBUG",
                    (24, 132),
                    (190, 210, 230), 0.42,
                )
                if sync_error:
                    draw_text(frame, "MẤT ĐỒNG BỘ VỚI MÁY CHỦ", (24, 177), (0, 100, 255), 0.48, 1)

            else:
                if image_frame is None:
                    frame = np.full((720, 1280, 3), (18, 24, 34), dtype=np.uint8)
                    draw_text(frame, "SMART ROOM | CHẾ ĐỘ ẢNH", (28, 48), (90, 220, 255), 0.72, 2)
                    draw_text(frame, "Ảnh quét từ camera. Bấm TRỰC TIẾP để quay lại.", (28, 92), (205, 215, 230), 0.62)
                else:
                    frame = image_frame.copy()

            # Thông báo trạng thái phía dưới góc trái
            if now <= banner_until and status_banner:
                draw_text(frame, status_banner, (16, frame.shape[0] - 24), (100, 240, 180), 0.54, 1)

            if mode == "camera":
                btns = [
                    ("switch_camera", "ĐỔI CAMERA"),
                    ("debug", "TẮT DEBUG" if debug_mode else "DEBUG"),
                    ("capture_scan", "CHỤP QUÉT"),
                    ("export_csv", "XUẤT CSV"),
                ]
            else:
                btns = [
                    ("switch_camera", "ĐỔI CAMERA"),
                    ("camera", "TRỰC TIẾP"),
                    ("export_csv", "XUẤT CSV"),
                ]
            draw_buttons(frame, btns, button_rects)
            preview = frame
            # imshow recreates a window closed during the previous waitKey.
            try:
                visible = cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE)
            except cv2.error:
                break  # Win32 discards the handle when X is pressed.
            if visible < 1:
                break
            cv2.imshow(WINDOW_NAME, preview)
            if mode == "camera":
                displayed_at = time.monotonic()
                if fps_start is None:
                    fps_start = displayed_at
                else:
                    displayed += 1
                    if displayed_at - fps_start >= 1:
                        fps_smooth = displayed / (displayed_at - fps_start)
                        fps_start, displayed = displayed_at, 0
            else:
                fps_start, displayed = None, 0

            key = cv2.waitKey(1 if mode == "camera" else 30) & 0xFF
            action = pending_action["value"]
            pending_action["value"] = None

            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("d"), ord("D")):
                action = "debug"
            elif key in (ord("a"), ord("A")):
                auto_cam_checkin = not auto_cam_checkin
                set_banner(
                    f"Camera tự động điểm danh: {'BẬT' if auto_cam_checkin else 'TẮT (Chỉ quan sát)'}",
                    3.5,
                )
            elif key in (ord("s"), ord("S"), ord(" ")) and mode == "camera":
                action = "capture_scan"
            elif key in (ord("r"), ord("R")):
                action = "export_csv"
            elif key in (ord("f"), ord("F")):
                fullscreen = not fullscreen
                cv2.setWindowProperty(
                    WINDOW_NAME,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL,
                )
            elif key in (ord("c"), ord("C")) or action == "switch_camera":
                camera_retry_enabled = True
                drain_analysis()
                old_index = camera_index
                if camera is not None:
                    camera.release()
                    camera = None
                print("[CAMERA] Đang đổi camera. Hãy giữ Camo Studio đang mở...")
                next_cam, next_idx = find_next_camera(old_index if old_index is not None else -1)
                if next_cam is None:
                    camera = open_camera(old_index) if old_index is not None else None
                    mode = "camera" if camera is not None else "image"
                    set_banner(f"Không thấy camera khác (0-{MAX_CAMERA_INDEX}); sẽ tự động thử lại Camo/webcam.", 8.0)
                else:
                    camera, camera_index = next_cam, next_idx
                    mode = "camera"
                    camera_read_monitor.reset()
                    tracker.reset()
                    count_filter.reset()
                    body_tracker.reset()
                    body_count_filter.reset()
                    attention_monitor.reset()
                    liveness_tracker.reset()
                    latest_pose_faces = []
                    set_banner(f"Đã chuyển sang camera {camera_index}.", 3.0)

            # Xử lý các action từ nút bấm hoặc phím tắt
            if debug_mode:
                try:
                    debug_mode = cv2.getWindowProperty(DEBUG_WINDOW_NAME, cv2.WND_PROP_VISIBLE) > 0
                except cv2.error:
                    debug_mode = False
            if action == "debug" and mode == "camera":
                toggle_debug()
            elif action == "capture_scan" and mode == "camera" and scan_frame is not None:
                drain_analysis()
                image_frame, total_f, rec_f, people_f = scan_static_image(
                    analysis_image(live_source), preprocessor, face_engine, image_pose, gallery,
                    yolo_img_head, yolo_img_person
                )
                mode = "image"
                set_banner(f"Đã chụp và quét: {total_f} đầu, {people_f} người, nhận diện {rec_f} tên.", 5.0)
            elif action == "camera":
                camera_retry_enabled = True
                if camera is None:
                    camera, camera_index = find_next_camera(-1)
                if camera is not None:
                    mode = "camera"
                    camera_read_monitor.reset()
                    tracker.reset()
                    count_filter.reset()
                    body_tracker.reset()
                    body_count_filter.reset()
                    attention_monitor.reset()
                    latest_pose_faces = []
                else:
                    set_banner("Chưa thấy camera; SMART ROOM sẽ tự động thử lại.", 6.0)
            elif action == "export_csv":
                csv_path = db.export_session_csv(session_id, session_class_name, localized=True)
                if csv_path is not None:
                    set_banner(f"Đã xuất CSV: {csv_path.name}", 5.0)
                else:
                    set_banner("Lỗi xuất CSV!", 5.0)
    finally:
        worker.shutdown(wait=True)
        attention_monitor.reset(time.monotonic(), 'camera_closed')
        flush_episodes()
        if camera is not None:
            camera.release()
        if video_pose is not None:
            video_pose.close()
        if image_pose is not None:
            image_pose.close()
        cv2.destroyAllWindows()

        sync.close()
        csv_path = db.export_session_csv(session_id, session_class_name, localized=True)
        print(f"[SMART ROOM] Đã đóng camera phiên #{session_id}. Số SV điểm danh: {len(checked_in_students)}")
        if csv_path is not None:
            print(f"[SMART ROOM] Báo cáo CSV: {csv_path}")


if __name__ == "__main__":
    main()
