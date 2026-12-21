"""SMART ROOM — Hệ thống phòng học thông minh:
- Nhận diện đa khuôn mặt thời gian thực (YuNet + Affine Alignment + SFace 128D)
- Đồng bộ điểm danh điện thoại và buổi học từ server.py
- Giám sát mức độ tập trung theo hướng đầu từng sinh viên (MediaPipe + solvePnP)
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
from tkinter import filedialog, simpledialog
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from config import (
    ATTENDANCE_CONFIRM_FRAMES,
    CAMERA_FPS,
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    CAMERA_PROCESS_MAX_WIDTH,
    CAMERA_POSE_MAX_WIDTH,
    CAMERA_HEAD_INTERVAL_SECONDS,
    CAMERA_UNKNOWN_REFRESH_FRAMES,
    DEBUG_WINDOW_NAME,
    DEFAULT_CLASS_NAME,
    ENROLL_SAMPLES_REQUIRED,
    INATTENTIVE_AFTER_SECONDS,
    MAX_CAMERA_INDEX,
    MIN_FACE_SHARPNESS_LAPLACIAN,
    OUTPUTS_DIR,
    POSE_CHECK_INTERVAL,
    RECOGNIZE_REFRESH_INTERVAL,
    WINDOW_NAME,
    YOLO_HEAD_CAMERA_MODEL_PATH,
    YOLO_HEAD_CONF_THRESHOLD,
    YOLO_HEAD_IMAGE_MODEL_PATH,
)
from database.attendance_db import AttendanceDB
from vision.face_recognizer import FaceRecognitionEngine
from vision.head_pose import AttentionMonitor, HeadPoseEstimator, match_poses_one_to_one
from vision.liveness import ClassroomLivenessTracker
from vision.preprocess import ImagePreprocessor
from vision.tracker import PersonTracker, TemporalCountFilter, update_identity
from vision.classroom_sync import ClassroomSync
from vision.preview import compose_preview


def _ascii_safe(text: str) -> str:
    """Chuyển tiếng Việt có dấu sang không dấu để cv2.putText không bị lỗi dấu ?."""
    src = (
        "àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ"
        "ÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬĐÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ"
    )
    dst = (
        "aaaaaaaaaaaaaaaaadeeeeeeeeeeeiiiiiooooooooooooooooouuuuuuuuuuuyyyyy"
        "AAAAAAAAAAAAAAAAADEEEEEEEEEEEIIIIIOOOOOOOOOOOOOOOOOUUUUUUUUUUUYYYYY"
    )
    return text.translate(str.maketrans(src, dst))


def draw_text(
    image: np.ndarray,
    text: str,
    xy: Tuple[int, int],
    color=(240, 245, 255),
    scale: float = 0.55,
    thickness: int = 1,
) -> None:
    safe = _ascii_safe(text)
    cv2.putText(
        image, safe, xy, cv2.FONT_HERSHEY_SIMPLEX, scale,
        (12, 16, 24), thickness + 2, cv2.LINE_AA,
    )
    cv2.putText(
        image, safe, xy, cv2.FONT_HERSHEY_SIMPLEX, scale,
        color, thickness, cv2.LINE_AA,
    )


def imread_unicode(path: str) -> Optional[np.ndarray]:
    """Đọc ảnh hỗ trợ đường dẫn có dấu tiếng Việt trên Windows."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except OSError:
        return None


def open_camera(camera_index: int) -> Optional[cv2.VideoCapture]:
    backend_name = os.environ.get("SMART_ROOM_CAMERA_BACKEND", "DSHOW").upper()
    backend = (cv2.CAP_MSMF if backend_name == "MSMF" else cv2.CAP_DSHOW) if os.name == "nt" else cv2.CAP_ANY
    cap = cv2.VideoCapture(camera_index, backend)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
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
    print(f"[CAMERA] Mo duoc index={camera_index}, backend={cap.getBackendName()}")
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
        sid = simpledialog.askstring("Dang ky sinh vien", "Nhap Ma so sinh vien (MSSV):", parent=root)
        if not sid or not sid.strip():
            return None
        name = simpledialog.askstring("Dang ky sinh vien", "Nhap Ho va Ten sinh vien:", parent=root)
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
            title="Chon anh lop hoc",
            filetypes=[("Anh", "*.jpg *.jpeg *.png *.bmp"), ("Tat ca", "*.*")],
        )
    finally:
        root.destroy()


def draw_buttons(
    frame: np.ndarray,
    buttons: List[Tuple[str, str]],
    button_rects: Dict[str, Tuple[int, int, int, int]],
) -> None:
    """Vẽ thanh nút bấm phía dưới góc phải, tự căn theo kích thước ảnh."""
    h, w = frame.shape[:2]
    btn_h = 38
    gap = 10
    right = w - 14
    y2 = h - 14
    y1 = max(4, y2 - btn_h)

    button_rects.clear()
    for action_name, label in reversed(buttons):
        tw = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)[0][0]
        btn_w = max(112, tw + 24)
        x2 = right
        x1 = x2 - btn_w
        if x1 < 10:
            break
        cv2.rectangle(frame, (x1, y1), (x2, y2), (22, 32, 48), -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (90, 220, 255), 1)
        tx = x1 + (btn_w - tw) // 2
        ty = y1 + (btn_h + 12) // 2
        draw_text(frame, label, (tx, ty), (240, 248, 255), 0.52, 1)
        button_rects[action_name] = (x1, y1, x2, y2)
        right = x1 - gap


def _detect_yolo_heads(
    yolo_model: Optional[YOLO],
    bgr_frame: np.ndarray,
    conf: float = YOLO_HEAD_CONF_THRESHOLD,
    imgsz: int = 640,
) -> List[Tuple[int, int, int, int, float]]:
    """Phát hiện toàn bộ đầu người bằng YOLO (đếm cả SV ngồi xa / cúi đầu / quay lưng)."""
    if yolo_model is None:
        return []
    h, w = bgr_frame.shape[:2]
    res = yolo_model.predict(
        bgr_frame, imgsz=imgsz, classes=[0], conf=conf, iou=0.45, max_det=200, verbose=False
    )[0]
    if res.boxes is None or len(res.boxes) == 0:
        return []
    heads = []
    for box, score in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
        x1 = max(0, int(round(float(box[0]))))
        y1 = max(0, int(round(float(box[1]))))
        x2 = min(w - 1, int(round(float(box[2]))))
        y2 = min(h - 1, int(round(float(box[3]))))
        if x2 - x1 >= 14 and y2 - y1 >= 14:
            heads.append((x1, y1, x2, y2, float(score)))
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
) -> Tuple[np.ndarray, int, int]:
    """Quét ảnh tĩnh toàn lớp: đếm tổng đầu (YOLO + YuNet) + nhận diện mặt + hướng đầu."""
    enhanced, _ = preprocessor.enhance_illumination(bgr_image)
    face_dets = face_engine.detect_faces(enhanced)
    yolo_heads = _detect_yolo_heads(yolo_head_model, bgr_image, conf=0.18)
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
            id_label = f"SV (Dau {det['score']:.0%})"

        att = per_track.get(tid, {})
        status = att.get("status", "unknown")
        if status == "facing":
            color = (0, 210, 100)
            pose_label = f"HUONG BANG (Y:{att['yaw']:.0f} P:{att['pitch']:.0f})"
        elif status == "distracted":
            color = (0, 90, 255)
            pose_label = f"{att.get('reason', 'LECH')} (Y:{att['yaw']:.0f} P:{att['pitch']:.0f})"
        else:
            color = (0, 195, 255)
            pose_label = "HUONG: CHUA RO"

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        draw_text(canvas, id_label, (x1, max(22, y1 - 24)), color, 0.52, 1)
        draw_text(canvas, pose_label, (x1, max(40, y1 - 6)), color, 0.46, 1)

    # Panel tổng kết góc trên trái
    overlay = canvas.copy()
    cv2.rectangle(overlay, (12, 12), (470, 148), (18, 26, 38), -1)
    cv2.addWeighted(overlay, 0.80, canvas, 0.20, 0, canvas)
    cv2.rectangle(canvas, (12, 12), (470, 148), (90, 220, 255), 1)
    draw_text(canvas, "SMART ROOM | QUET ANH LOP HOC", (24, 38), (90, 220, 255), 0.58, 2)
    draw_text(canvas, f"Tong khuon mat: {len(detections)} | Nhan dien duoc: {recognized_count}", (24, 68), scale=0.55)
    draw_text(
        canvas,
        f"Huong bang: {summary['facing']} | Lech/cui: {summary['distracted']} | Chua ro: {summary['unknown']}",
        (24, 96),
        (140, 240, 180),
        0.52,
    )
    draw_text(canvas, "Bam nut CAMERA de quay lai che do truc tiep", (24, 126), (190, 210, 230), 0.47)
    return canvas, len(detections), recognized_count


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    db = AttendanceDB()
    gallery = db.load_gallery(only_active=True)
    gallery_sig = db.get_gallery_signature()
    server_url = os.environ.get("SMART_ROOM_SERVER_URL", "http://127.0.0.1:8080").rstrip("/")
    sync = ClassroomSync(server_url)
    try:
        dashboard = sync.connect()
    except Exception as error:
        print(f"[SMART ROOM] Hay chay server.py truoc ({server_url}): {error}")
        return
    session_id = int(dashboard["session"]["id"])
    session_class_name = dashboard["session"]["class_name"]
    checked_in_students = {
        row["student_id"]: {**row, "time": row["checked_in_at"][11:19]}
        for row in dashboard["attendance"]
    }

    preprocessor = ImagePreprocessor()
    tracker = PersonTracker()
    count_filter = TemporalCountFilter()
    attention_monitor = AttentionMonitor()
    liveness_tracker = ClassroomLivenessTracker()

    camera: Optional[cv2.VideoCapture] = None
    camera_index: Optional[int] = None
    video_pose: Optional[HeadPoseEstimator] = None
    image_pose: Optional[HeadPoseEstimator] = None
    face_engine: Optional[FaceRecognitionEngine] = None
    yolo_cam_head: Optional[YOLO] = None
    yolo_img_head: Optional[YOLO] = None
    cached_yolo_heads: List[Tuple[int, int, int, int, float]] = []

    # Tham số tối ưu FPS trên laptop CPU
    AI_PROCESS_STRIDE = 3  # Chạy AI 1 lần mỗi 3 frame (tăng lên 4 nếu vẫn lag, giảm về 2 nếu muốn bám nhanh hơn)
    PREVIEW_MAX_WIDTH = 960
    CAMERA_YOLO_IMGSZ = 416
    CAMERA_YOLO_INTERVAL = max(CAMERA_HEAD_INTERVAL_SECONDS, 1.5)

    # Trạng thái UI & điều khiển
    mode = "camera"
    fullscreen = False
    debug_mode = False
    auto_cam_checkin = False  # Check-in chính thức qua điện thoại; camera mặc định chỉ quan sát.
    image_frame: Optional[np.ndarray] = None
    status_banner = f"Phien #{session_id} | Lop {session_class_name} | Da dang ky: {len(gallery)} SV"
    banner_until = time.monotonic() + 6.0

    # Trạng thái đăng ký sinh viên (Enroll)
    enroll_state: Optional[dict] = None  # {student_id, full_name, collected, last_capture_t}

    button_rects: Dict[str, Tuple[int, int, int, int]] = {}
    pending_action = {"value": None}
    display_shape = {"width": CAMERA_WIDTH, "height": CAMERA_HEIGHT}
    preview_shape = {"width": CAMERA_WIDTH, "height": CAMERA_HEIGHT}

    stats = {"frame_count": 0, "person_total": 0, "person_max": 0}
    started_clock = time.monotonic()
    latest_pose_faces: List[dict] = []
    latest_pose_time = 0.0
    sent_cam_checkins = set()
    last_debug_face: Optional[np.ndarray] = None
    last_debug_sharpness = 0.0
    last_debug_sim = 0.0
    scan_frame: Optional[np.ndarray] = None

    # Bộ đệm kết quả AI cho các khung hình xen kẽ
    loop_count = 0
    has_ai_result = False
    cached_active_tracks: List[dict] = []
    cached_per_track_att: Dict[int, dict] = {}
    cached_att_summary: Dict[str, int] = {"facing": 0, "distracted": 0, "unknown": 0}
    cached_liveness_map: Dict[int, dict] = {}
    cached_person_count = 0
    cached_enhanced_bgr: Optional[np.ndarray] = None
    cached_enhance_info: Optional[dict] = None

    def set_banner(msg: str, seconds: float = 4.0) -> None:
        nonlocal status_banner, banner_until
        status_banner = msg
        banner_until = time.monotonic() + seconds
        print(f"[SMART ROOM] {msg}")

    def mouse_callback(event, x, y, _flags, _param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        pw = preview_shape["width"]
        ph = preview_shape["height"]
        if pw <= 0 or ph <= 0:
            return
        fx = int(x * display_shape["width"] / pw)
        fy = int(y * display_shape["height"] / ph)
        for action_name, (x1, y1, x2, y2) in button_rects.items():
            if x1 <= fx <= x2 and y1 <= fy <= y2:
                pending_action["value"] = action_name
                break

    try:
        face_engine = FaceRecognitionEngine()
        video_pose = HeadPoseEstimator(mode="video")
        image_pose = HeadPoseEstimator(mode="image")
        if YOLO_HEAD_CAMERA_MODEL_PATH.is_file():
            yolo_cam_head = YOLO(str(YOLO_HEAD_CAMERA_MODEL_PATH))
        if YOLO_HEAD_IMAGE_MODEL_PATH.is_file():
            yolo_img_head = YOLO(str(YOLO_HEAD_IMAGE_MODEL_PATH))
        else:
            yolo_img_head = yolo_cam_head
        camera, camera_index = find_next_camera(-1)
        if camera is None:
            mode = "image"
            set_banner("Khong tim thay camera (0-5). Bam NAP ANH de quet anh tu may.", 8.0)

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, CAMERA_WIDTH, CAMERA_HEIGHT)
        cv2.setMouseCallback(WINDOW_NAME, mouse_callback)

        fps_smooth = 0.0
        prev_loop_t = time.monotonic()
        last_server_sync_t = 0.0
        last_gallery_sync_t = 0.0
        last_head_detection_t = float("-inf")

        while True:
            preview_source = None
            now = time.monotonic()
            dashboard, sync_error = sync.snapshot()
            current_session = dashboard["session"]
            if int(current_session["id"]) != session_id:
                session_id = int(current_session["id"])
                session_class_name = current_session["class_name"]
                tracker.reset()
                count_filter.reset()
                attention_monitor.reset()
                latest_pose_faces = []
                cached_active_tracks = []
                cached_per_track_att = {}
                cached_liveness_map = {}
                has_ai_result = False
                loop_count = 0
                stats = {"frame_count": 0, "person_total": 0, "person_max": 0}
                set_banner(f"Da chuyen sang buoi #{session_id} - {session_class_name}")
            checked_in_students = {
                row["student_id"]: {**row, "time": row["checked_in_at"][11:19]}
                for row in dashboard["attendance"]
            }
            dt_loop = max(now - prev_loop_t, 1e-4)
            prev_loop_t = now
            fps_smooth = 0.85 * fps_smooth + 0.15 * (1.0 / dt_loop)

            if mode == "camera" and camera is not None:
                ok, frame = camera.read()
                if not ok:
                    set_banner("Mat tin hieu camera! Thu bam C de doi camera hoac NAP ANH.", 6.0)
                    camera.release()
                    camera = None
                    mode = "image"
                    continue

                preview_source = cv2.flip(frame, 1)
                if preview_source.shape[1] > PREVIEW_MAX_WIDTH:
                    p_scale = PREVIEW_MAX_WIDTH / preview_source.shape[1]
                    preview_source = cv2.resize(
                        preview_source,
                        (PREVIEW_MAX_WIDTH, max(1, round(preview_source.shape[0] * p_scale))),
                        interpolation=cv2.INTER_AREA,
                    )

                if preview_source.shape[1] > CAMERA_PROCESS_MAX_WIDTH:
                    scale = CAMERA_PROCESS_MAX_WIDTH / preview_source.shape[1]
                    frame = cv2.resize(
                        preview_source,
                        (CAMERA_PROCESS_MAX_WIDTH, max(1, round(preview_source.shape[0] * scale))),
                        interpolation=cv2.INTER_AREA,
                    )
                else:
                    frame = preview_source.copy()

                scan_frame = frame.copy()
                h, w = frame.shape[:2]

                run_ai = (loop_count % AI_PROCESS_STRIDE == 0) or (not has_ai_result)
                loop_count += 1

                if run_ai:
                    # 1. Tiền xử lý ảnh số (CIELAB Adaptive Gamma + CLAHE)
                    enhanced_bgr, enhance_info = preprocessor.enhance_illumination(frame)
                    cached_enhanced_bgr = enhanced_bgr
                    cached_enhance_info = enhance_info

                    # 2. Phát hiện đa khuôn mặt (YuNet) + đầu người toàn lớp (YOLO)
                    raw_detections = face_engine.detect_faces(enhanced_bgr)
                    face_detections = [
                        det for det in raw_detections
                        if preprocessor.validate_roi_ch5(enhanced_bgr, det["box"])
                    ]
                    if yolo_cam_head is not None and now - last_head_detection_t >= CAMERA_YOLO_INTERVAL:
                        cached_yolo_heads = _detect_yolo_heads(
                            yolo_cam_head, scan_frame, imgsz=CAMERA_YOLO_IMGSZ
                        )
                        last_head_detection_t = now
                    detections = _fuse_faces_and_heads(face_detections, cached_yolo_heads)

                    # 3. Tracking đa khuôn mặt (giữ grace window chống nhấp nháy)
                    tracked = tracker.update(detections, now)
                    active_tracks = [t for t in tracked if t["confirmed"]]
                    person_count = count_filter.update(len(active_tracks))

                    stats["frame_count"] += 1
                    stats["person_total"] += person_count
                    stats["person_max"] = max(stats["person_max"], person_count)

                    # 4. Ước lượng hướng đầu (MediaPipe FaceLandmarker VIDEO mode)
                    pose_updated = False
                    if (stats["frame_count"] - 1) % POSE_CHECK_INTERVAL == 0:
                        pose_scale = min(1.0, CAMERA_POSE_MAX_WIDTH / w)
                        pose_bgr = enhanced_bgr if pose_scale == 1 else cv2.resize(
                            enhanced_bgr, (round(w * pose_scale), round(h * pose_scale)), interpolation=cv2.INTER_AREA
                        )
                        rgb = cv2.cvtColor(pose_bgr, cv2.COLOR_BGR2RGB)
                        ts_ms = int((now - started_clock) * 1000)
                        latest_pose_faces = video_pose.process(rgb, ts_ms)
                        for pose in latest_pose_faces:
                            pose["center"] = (
                                pose["center"][0] * w / pose_bgr.shape[1],
                                pose["center"][1] * h / pose_bgr.shape[0],
                            )
                        latest_pose_time = time.monotonic()
                        pose_updated = True

                    fresh_poses = latest_pose_faces if time.monotonic() - latest_pose_time <= 1.0 else []
                    per_track_att, att_summary = attention_monitor.update(
                        active_tracks,
                        fresh_poses,
                        now,
                    )
                    liveness_map = liveness_tracker.update(
                        scan_frame,
                        active_tracks,
                        match_poses_one_to_one(active_tracks, fresh_poses) if pose_updated else {},
                        now,
                    )

                    # 5. Chế độ đăng ký sinh viên mới (Enroll) nếu đang bật
                    if enroll_state is not None and len(detections) == 1 and detections[0].get("raw") is not None:
                        det = detections[0]
                        aligned, emb = face_engine.align_and_extract(enhanced_bgr, det["raw"])
                        sharpness = preprocessor.compute_sharpness(aligned)
                        last_debug_face = aligned
                        last_debug_sharpness = sharpness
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
                                gallery = db.load_gallery(only_active=True)
                                tracker.reset()
                                set_banner(
                                    f"Dang ky thanh cong {enroll_state['student_id']} - {enroll_state['full_name']}!",
                                    5.0,
                                )
                                enroll_state = None

                                # 6. Nhận diện khuôn mặt + Điểm danh tự động + Ghi nhận mất tập trung
                                for track in active_tracks:
                                    ref = track["ref"]
                                    needs_recog = (
                                            track["detected"]
                                            and track["raw"] is not None
                                            and (len(gallery) > 0 or debug_mode)
                                            and (
                                                    (ref["student_id"] is None and (stats["frame_count"] - ref[
                                                        "last_recog_frame"]) >= CAMERA_UNKNOWN_REFRESH_FRAMES)
                                                    or (stats["frame_count"] - ref[
                                                "last_recog_frame"]) >= RECOGNIZE_REFRESH_INTERVAL
                                            )
                                    )
                                    if needs_recog and enroll_state is None:
                                        aligned, emb = face_engine.align_and_extract(enhanced_bgr, track["raw"])
                                        sharpness = preprocessor.compute_sharpness(aligned)
                                        sid, full_name, sim = face_engine.match_embedding(emb, gallery)
                                        ref["last_recog_frame"] = stats["frame_count"]
                                        last_debug_face = aligned
                                        last_debug_sharpness = sharpness
                                        last_debug_sim = sim
                                        update_identity(ref, sid, full_name, sim, ATTENDANCE_CONFIRM_FRAMES)

                                    live_info = liveness_map.get(track["id"], {})
                                    is_spoof = bool(live_info.get("is_spoof", False))
                                    can_trust_id = bool(ref.get("identity_locked", False))
                                    if (
                                            not can_trust_id
                                            and ref["student_id"] is not None
                                            and track.get("student_id") == ref["student_id"]
                                            and live_info.get("can_trust_identity", False)
                                    ):
                                        ref["identity_locked"] = True
                                        can_trust_id = True
                                    if can_trust_id:
                                        is_spoof = False

                                    att_info = per_track_att.get(track["id"], {})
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
                                        set_banner(f"CAM DIEM DANH (LIVE OK): {sid_known} - {ref['full_name']}", 3.5)

                                    if att_info.get("new_inattentive_event") and not is_spoof and can_trust_id:
                                        sync.event(
                                            {
                                                "session_id": session_id,
                                                "student_id": sid_known if can_trust_id else None,
                                                "track_id": track["id"],
                                                "event_type": f"LECH HUONG KEO DAI: {att_info.get('reason') or 'CHUA RO'}",
                                                "duration_sec": INATTENTIVE_AFTER_SECONDS,
                                            }
                                        )

                    cached_active_tracks = active_tracks
                    cached_per_track_att = per_track_att
                    cached_att_summary = att_summary
                    cached_liveness_map = liveness_map
                    cached_person_count = person_count
                    has_ai_result = True

                    # Đồng bộ hồ sơ khuôn mặt mới duyệt từ Web/Dashboard mỗi 5 giây
                    if now - last_gallery_sync_t >= 5.0:
                        last_gallery_sync_t = now
                        new_sig = db.get_gallery_signature()
                        if new_sig != gallery_sig:
                            gallery = db.load_gallery(only_active=True)
                            gallery_sig = new_sig
                            tracker.reset()
                            attention_monitor.reset()
                            latest_pose_faces = []
                            set_banner(f"Da dong bo ho so moi tu Dashboard ({len(gallery)} SV).", 3.0)

                    # Đồng bộ trạng thái quan sát lớp lên Dashboard (server.py) mỗi 2 giây
                    if now - last_server_sync_t >= 2.0:
                        last_server_sync_t = now
                        obs_students = [
                            {"student_id": t["ref"]["student_id"], "full_name": t["ref"]["full_name"]}
                            for t in cached_active_tracks
                            if t["ref"]["student_id"] is not None
                            and cached_liveness_map.get(t["id"], {}).get("can_trust_identity", False)
                        ]
                        unknown_cnt = len(cached_active_tracks) - len(obs_students)
                        sync.observe(
                            {
                                "session_id": session_id,
                                "fps": fps_smooth,
                                "observed_count": cached_person_count,
                                "unknown_count": unknown_cnt,
                                "facing": cached_att_summary["facing"],
                                "distracted": cached_att_summary["distracted"],
                                "unknown_pose": cached_att_summary["unknown"],
                                "observed_students": obs_students,
                            },
                        )

                # Vẽ thanh tiến độ đăng ký (nếu đang bật)
                if enroll_state is not None:
                    cv2.rectangle(frame, (w // 2 - 260, 14), (w // 2 + 260, 82), (20, 45, 70), -1)
                    cv2.rectangle(frame, (w // 2 - 260, 14), (w // 2 + 260, 82), (0, 220, 255), 2)
                    draw_text(
                        frame,
                        f"DANG KY: {enroll_state['student_id']} ({enroll_state['collected']}/{ENROLL_SAMPLES_REQUIRED})",
                        (w // 2 - 240, 42),
                        (0, 235, 255),
                        0.62,
                        2,
                    )
                    draw_text(
                        frame,
                        "Giu 1 khuon mat ro net truoc camera (nhin thang / nghieng nhe)",
                        (w // 2 - 240, 68),
                        (230, 240, 250),
                        0.46,
                    )

                # Vẽ bounding box + Danh tính + Trạng thái tập trung (chạy trên mọi frame để không nhấp nháy)
                active_tracks = cached_active_tracks
                for tr in active_tracks:
                    ref = tr["ref"]
                    live_info = cached_liveness_map.get(tr["id"], {})
                    can_trust_id = bool(ref.get("identity_locked", False))
                    is_spoof = False if can_trust_id else bool(live_info.get("is_spoof", False))
                    att_info = cached_per_track_att.get(tr["id"], {})
                    sid_known = ref["student_id"]

                    x1, y1, x2, y2 = (int(v) for v in tr["box"])
                    alert_level = att_info.get("alert_level")
                    att_status_type = att_info.get("status", "unknown")

                    if is_spoof:
                        box_color = (0, 0, 255)
                    elif not tr["detected"]:
                        box_color = (0, 195, 255)
                    elif alert_level == "inattentive":
                        box_color = (0, 60, 255)
                    elif alert_level == "warning" or att_status_type == "distracted":
                        box_color = (0, 150, 255)
                    elif sid_known is not None and can_trust_id:
                        box_color = (0, 215, 105)
                    elif not can_trust_id:
                        box_color = (0, 220, 220)
                    elif sid_known is not None:
                        box_color = (0, 220, 220)
                    else:
                        box_color = (220, 180, 60)

                    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

                    if is_spoof:
                        line1 = f"CANH BAO: {live_info.get('spoof_reason', 'GIA MAO')}"
                    elif not can_trust_id:
                        line1 = f"CHUA XAC MINH NGUOI THAT #{tr['id']}"
                    elif sid_known is not None:
                        if sid_known in checked_in_students:
                            badge = " [OK]"
                        else:
                            badge = " [CHUA CHECK-IN]"
                        line1 = f"{sid_known} - {ref['full_name']}{badge} ({ref['similarity']:.2f})"
                    elif tr.get("raw") is None:
                        line1 = f"SV #{tr['id']} (Dau/Xa)"
                    else:
                        line1 = f"Unknown #{tr['id']}"

                    pose_text = att_info.get("alert_text", "CHUA RO")
                    if att_info.get("yaw") is not None:
                        pose_text = f"{pose_text} (Y:{att_info['yaw']:.0f} P:{att_info['pitch']:.0f})"

                    draw_text(frame, line1, (x1, max(22, y1 - 24)), box_color, 0.52, 1)
                    draw_text(frame, pose_text, (x1, max(40, y1 - 6)), box_color, 0.46, 1)

                # 7. Vẽ HUD tổng hợp góc trên trái
                elapsed = now - started_clock
                overlay = frame.copy()
                cv2.rectangle(overlay, (12, 12), (550, 158), (18, 26, 38), -1)
                cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
                cv2.rectangle(frame, (12, 12), (550, 158), (90, 220, 255), 1)
                draw_text(
                    frame,
                    f"SMART ROOM | LOP: {session_class_name} | FPS: {fps_smooth:.1f}",
                    (24, 38),
                    (90, 220, 255),
                    0.56,
                    2,
                )
                draw_text(
                    frame,
                    f"Si so: {cached_person_count} | Diem danh: {len(checked_in_students)}/{len(gallery)} SV",
                    (24, 68),
                    (120, 240, 170),
                    0.58,
                    2,
                )
                draw_text(
                    frame,
                    f"Huong camera: {cached_att_summary['facing']} | Lech/cui: {cached_att_summary['distracted']} | Chua ro: {cached_att_summary['unknown']}",
                    (24, 96),
                    (240, 220, 130),
                    0.52,
                )
                draw_text(
                    frame,
                    f"Thoi gian: {int(elapsed // 60):02d}:{int(elapsed % 60):02d}",
                    (24, 122),
                    scale=0.50,
                )
                draw_text(
                    frame,
                    "E: Dang ky | D: Debug XLAS | S: Chup | I: Nap anh | R: Xuat CSV | Q: Thoat",
                    (24, 146),
                    (180, 205, 225),
                    0.43,
                )
                if sync_error:
                    draw_text(frame, "MAT DONG BO SERVER - DU LIEU CO THE CU", (24, 177), (0, 100, 255), 0.5)

                # Bảng danh sách điểm danh nhanh ở góc trên phải
                panel_x1 = max(580, w - 330)
                if w >= 920:
                    ov2 = frame.copy()
                    row_count = min(8, max(1, len(checked_in_students)))
                    panel_y2 = 48 + row_count * 24 + 12
                    cv2.rectangle(ov2, (panel_x1, 12), (w - 12, panel_y2), (18, 26, 38), -1)
                    cv2.addWeighted(ov2, 0.78, frame, 0.22, 0, frame)
                    cv2.rectangle(frame, (panel_x1, 12), (w - 12, panel_y2), (90, 220, 255), 1)
                    draw_text(frame, "DANH SACH DIEM DANH", (panel_x1 + 10, 36), (90, 220, 255), 0.52, 1)
                    if not checked_in_students:
                        draw_text(frame, "(Chua co SV diem danh)", (panel_x1 + 10, 62), (170, 185, 200), 0.46)
                    else:
                        for i, (sid, info) in enumerate(list(checked_in_students.items())[:8]):
                            y_row = 62 + i * 24
                            warn_txt = f" [!{info['inattentive_events']}]" if info["inattentive_events"] > 0 else ""
                            draw_text(
                                frame,
                                f"{sid} {info['full_name'][:14]} {info['time']}{warn_txt}",
                                (panel_x1 + 10, y_row),
                                (120, 240, 170) if info["inattentive_events"] == 0 else (0, 165, 255),
                                0.44,
                            )

                # Cửa sổ phụ Debug Xử lý ảnh số (Chương 5)
                if debug_mode and run_ai and cached_enhanced_bgr is not None and cached_enhance_info is not None:
                    dbg = preprocessor.build_debug_panel(
                        scan_frame,
                        cached_enhanced_bgr,
                        cached_enhance_info,
                        last_debug_face,
                        last_debug_sharpness,
                        last_debug_sim,
                    )
                    cv2.imshow(DEBUG_WINDOW_NAME, dbg)
            else:
                if image_frame is None:
                    frame = np.full((720, 1280, 3), (18, 24, 34), dtype=np.uint8)
                    draw_text(frame, "SMART ROOM | CHE DO ANH", (28, 48), (90, 220, 255), 0.72, 2)
                    draw_text(frame, "Bam nut NAP ANH (hoac phim I) de chon anh lop hoc", (28, 92), scale=0.62)
                else:
                    frame = image_frame.copy()

            # Thông báo trạng thái phía dưới góc trái
            if now <= banner_until and status_banner:
                draw_text(frame, status_banner, (16, frame.shape[0] - 24), (100, 240, 180), 0.54, 1)

            display_shape["width"] = frame.shape[1]
            display_shape["height"] = frame.shape[0]
            if mode == "camera":
                btns = [
                    ("switch_camera", "DOI CAM (C)"),
                    ("enroll", "DANG KY SV"),
                    ("debug", "DEBUG XLAS"),
                    ("capture_scan", "CHUP & QUET"),
                    ("open_image", "NAP ANH"),
                    ("export_csv", "XUAT CSV"),
                ]
            else:
                btns = [
                    ("switch_camera", "DOI CAM (C)"),
                    ("camera", "CAMERA"),
                    ("open_image", "NAP ANH"),
                    ("export_csv", "XUAT CSV"),
                ]
            draw_buttons(frame, btns, button_rects)

            if preview_source is not None and preview_source.shape[:2] != frame.shape[:2]:
                preview = compose_preview(preview_source, scan_frame, frame)
            else:
                preview = frame

            preview_shape["width"] = preview.shape[1]
            preview_shape["height"] = preview.shape[0]
            cv2.imshow(WINDOW_NAME, preview)

            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break

            key = cv2.waitKey(1) & 0xFF
            action = pending_action["value"]
            pending_action["value"] = None

            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("e"), ord("E")):
                action = "enroll"
            elif key in (ord("d"), ord("D")):
                action = "debug"
            elif key in (ord("a"), ord("A")):
                auto_cam_checkin = not auto_cam_checkin
                set_banner(
                    f"Cam tu dong diem danh: {'BAT (ON)' if auto_cam_checkin else 'TAT (Chi quan sat)'}",
                    3.5,
                )
            elif key in (ord("s"), ord("S"), ord(" ")) and mode == "camera":
                action = "capture_scan"
            elif key in (ord("i"), ord("I")):
                action = "open_image"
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
                old_index = camera_index
                if camera is not None:
                    camera.release()
                    camera = None
                print("[CAMERA] Dang doi camera. Hay giu Camo Studio dang mo...")
                next_cam, next_idx = find_next_camera(old_index if old_index is not None else -1)
                if next_cam is None:
                    camera = open_camera(old_index) if old_index is not None else None
                    mode = "camera" if camera is not None else "image"
                    set_banner(f"Khong thay cam khac (0-{MAX_CAMERA_INDEX}). Kiem tra Camo/add-on; thu backend MSMF.", 8.0)
                else:
                    camera, camera_index = next_cam, next_idx
                    mode = "camera"
                    tracker.reset()
                    count_filter.reset()
                    attention_monitor.reset()
                    liveness_tracker.reset()
                    latest_pose_faces = []
                    cached_active_tracks = []
                    cached_per_track_att = {}
                    cached_liveness_map = {}
                    has_ai_result = False
                    loop_count = 0
                    set_banner(f"Da chuyen sang camera {camera_index}.", 3.0)

            # Xử lý các action từ nút bấm hoặc phím tắt
            if action == "enroll" and mode == "camera":
                res = prompt_enroll_student()
                if res is not None:
                    sid, full_name = res
                    enroll_state = {
                        "student_id": sid,
                        "full_name": full_name,
                        "collected": 0,
                        "last_capture_t": 0.0,
                    }
                    set_banner(f"Bat dau dang ky {sid} - {full_name}. Giu mat truoc cam...", 5.0)
            elif action == "debug":
                debug_mode = not debug_mode
                if not debug_mode:
                    try:
                        cv2.destroyWindow(DEBUG_WINDOW_NAME)
                    except cv2.error:
                        pass
            elif action == "capture_scan" and mode == "camera" and scan_frame is not None:
                image_frame, total_f, rec_f = scan_static_image(
                    scan_frame, preprocessor, face_engine, image_pose, gallery, yolo_img_head
                )
                mode = "image"
                set_banner(f"Da chup & quet: {total_f} sinh vien ({rec_f} nhan dien ten).", 5.0)
            elif action == "open_image":
                img_path = choose_image_file()
                if img_path:
                    loaded = imread_unicode(img_path)
                    if loaded is None:
                        set_banner(f"Khong doc duoc anh: {Path(img_path).name}", 5.0)
                    else:
                        image_frame, total_f, rec_f = scan_static_image(
                            loaded, preprocessor, face_engine, image_pose, gallery, yolo_img_head
                        )
                        mode = "image"
                        set_banner(f"Da quet {Path(img_path).name}: {total_f} SV ({rec_f} nhan dien).", 5.0)
            elif action == "camera":
                if camera is None:
                    camera, camera_index = find_next_camera(-1)
                if camera is not None:
                    mode = "camera"
                    tracker.reset()
                    count_filter.reset()
                    attention_monitor.reset()
                    latest_pose_faces = []
                    cached_active_tracks = []
                    cached_per_track_att = {}
                    cached_liveness_map = {}
                    has_ai_result = False
                    loop_count = 0
                else:
                    set_banner("Khong tim thay camera kha dung.", 4.0)
            elif action == "export_csv":
                csv_path = db.export_session_csv(session_id, session_class_name)
                if csv_path is not None:
                    set_banner(f"Da xuat CSV: {csv_path.name}", 5.0)
                else:
                    set_banner("Loi xuat CSV!", 5.0)
    finally:
        if camera is not None:
            camera.release()
        if video_pose is not None:
            video_pose.close()
        if image_pose is not None:
            image_pose.close()
        cv2.destroyAllWindows()

        sync.close()
        csv_path = db.export_session_csv(session_id, session_class_name)
        print(f"[SMART ROOM] Da dong camera phien #{session_id}. So SV diem danh: {len(checked_in_students)}")
        if csv_path is not None:
            print(f"[SMART ROOM] Bao cao CSV: {csv_path}")


if __name__ == "__main__":
    main()

if __name__ == "__main__":
    main()
