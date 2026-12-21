"""Cấu hình trung tâm cho hệ thống SMART ROOM (Nhận diện khuôn mặt, Điểm danh & Giám sát tập trung)."""

from pathlib import Path
import os

# Đường dẫn thư mục (tương đối theo project, không hardcode ổ đĩa)
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
DB_PATH = Path(os.environ.get("SMART_ROOM_DB_PATH", OUTPUTS_DIR / "smart_room.db"))

# Đường dẫn mô hình
YUNET_MODEL_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_MODEL_PATH = MODELS_DIR / "face_recognition_sface_2021dec.onnx"
FACE_LANDMARKER_PATH = MODELS_DIR / "face_landmarker.task"
YOLO_HEAD_CAMERA_MODEL_PATH = Path(os.environ.get(
    "SMART_ROOM_HEAD_MODEL", MODELS_DIR / "yolo26n-head-person.pt"
)).expanduser()
YOLO_HEAD_IMAGE_MODEL_PATH = YOLO_HEAD_CAMERA_MODEL_PATH
_person_model_env = os.environ.get("SMART_ROOM_PERSON_MODEL", "").strip()
YOLO_PERSON_MODEL_PATH = Path(_person_model_env).expanduser() if _person_model_env else None
YOLO_HEAD_CONF_THRESHOLD = 0.05
YOLO_PERSON_CONF_THRESHOLD = 0.35
YOLO_PERSON_SPECIALIST_CONF_THRESHOLD = float(os.environ.get("SMART_ROOM_PERSON_CONF", "0.23"))
YOLO_PERSON_SPECIALIST_IMAGE_SIZE = int(os.environ.get("SMART_ROOM_PERSON_IMAGE_SIZE", "640"))
YOLO_HEAD_COUNT_MIN_CONFIDENCE = 0.40
YOLO_HEAD_IMAGE_SIZE = 960


def is_yolo_model_path_available(path: Path) -> bool:
    """Accept local Ultralytics checkpoints and exported OpenVINO IR folders."""
    path = Path(path)
    return path.is_file() or (path.is_dir() and any(path.glob("*.xml")))

# Cấu hình Camera & Cửa sổ
MAX_CAMERA_INDEX = 5
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 30
CAMERA_READ_FAILURE_LIMIT = 3
CAMERA_RECONNECT_INTERVAL_SECONDS = 2.0
CAMERA_RESCAN_INTERVAL_SECONDS = 10.0
# Giới hạn độ phân giải xử lý thực, kể cả khi webcam ảo trả về 1080p.
CAMERA_PROCESS_MAX_WIDTH = 960
CAMERA_POSE_MAX_WIDTH = 640
CAMERA_HEAD_INTERVAL_SECONDS = 0.30
CAMERA_UNKNOWN_REFRESH_FRAMES = 4
WINDOW_NAME = "SMART ROOM | Phat hien - Diem danh - Quan sat huong dau"
DEBUG_WINDOW_NAME = "SMART ROOM | Pipeline Xu ly anh so (Chuong 5)"

# Tiền xử lý ảnh số (CIELAB Adaptive Gamma + CLAHE + Chương 5 Segmentation)
LOW_LIGHT_LUMINANCE_THRESHOLD = 105.0
LOW_CONTRAST_STDDEV_THRESHOLD = 45.0
ADAPTIVE_GAMMA_MIN = 0.55
ADAPTIVE_GAMMA_MAX = 1.25
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)
MIN_FACE_SHARPNESS_LAPLACIAN = 25.0  # Ngưỡng độ nét tối thiểu cho đăng ký mẫu

# Phát hiện & Nhận diện khuôn mặt (YuNet + SFace)
YUNET_SCORE_THRESHOLD = 0.65
YUNET_NMS_THRESHOLD = 0.3
YUNET_TOP_K = 100
SFACE_COSINE_THRESHOLD = 0.363       # Ngưỡng chuẩn OpenCV SFace (>= 0.363 là cùng người)
RECOGNIZE_REFRESH_INTERVAL = 12      # Số frame xác minh lại cho track đã có danh tính
ENROLL_SAMPLES_REQUIRED = 5          # Số ảnh mẫu cần chụp khi đăng ký 1 sinh viên

# Điểm danh & Chống trùng lặp
ATTENDANCE_CONFIRM_FRAMES = 4        # Cần khớp cùng MSSV liên tiếp N frame mới ghi điểm danh
LATE_AFTER_MINUTES = 15.0            # Sau 15 phút từ lúc mở buổi học tính là "Di muon"
DEFAULT_CLASS_NAME = "XLAS_2026"

# Tracking & Lọc thời gian
TRACK_MAX_MISSING_SECONDS = 1.2      # Giữ track tạm khi miss ngắn (chống nhấp nháy)
COUNT_GRACE_SECONDS = 0.7            # Giữ số đếm khi miss ngắn
BOX_SMOOTHING_ALPHA = 0.65
COUNT_MEDIAN_WINDOW = 7
MIN_TRACK_HITS = 2

# Ước lượng hướng đầu (Head Pose) & Giám sát tập trung (Attention)
POSE_CHECK_INTERVAL = 2              # Chạy MediaPipe mỗi 2 frame để giữ FPS cao
HEAD_TURN_THRESHOLD_DEGREES = 28.0   # |yaw| > 28° -> QUAY NGANG
HEAD_DOWN_THRESHOLD_DEGREES = -18.0  # pitch < -18° -> CUI DAU
HEAD_UP_THRESHOLD_DEGREES = 28.0     # pitch > 28° -> NGANG CAO
WARNING_AFTER_SECONDS = 1.5          # Lệch hướng >= 1.5s -> NHAC NHO
INATTENTIVE_AFTER_SECONDS = 4.0      # Lệch hướng >= 4.0s -> MAT TAP TRUNG
