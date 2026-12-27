"""SMART ROOM Backend Server (FastAPI + SQLite WAL Single-Writer).

Hỗ trợ:
- Quản lý nhiều lớp (classes), sinh viên học nhiều lớp (class_members) dùng chung hồ sơ khuôn mặt
- Vòng đời buổi học theo lớp/ngày/giờ/phòng, snapshot thành viên buổi (session_members),
  phân biệt Chưa điểm danh (đang mở) / Vắng (đã đóng) / Có phép (kèm lý do, không tạo check-in giả)
- Đăng ký 5 tư thế có hướng dẫn, duyệt hồ sơ, gỡ khỏi lớp riêng với xóa toàn hệ thống an toàn đường dẫn
- Check-in 1:1 (có MSSV + preflight) hoặc Kiosk 1:N trong phạm vi lớp + gửi duyệt thủ công khi lỗi
- Tổng hợp sự kiện quan sát hành vi theo episode idempotent (1 nguồn duy nhất cho Dashboard & CSV)
"""

import base64
from datetime import datetime
import hashlib
import hmac
import io
import os
import re
import secrets
import threading
import time
from pathlib import Path
from typing import List, Optional, Tuple
from urllib.parse import urlsplit

import cv2
import numpy as np
import qrcode
import qrcode.image.svg
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBasic, HTTPBasicCredentials, HTTPBearer
from pydantic import BaseModel, Field

from config import (
    BASE_DIR,
    DEFAULT_CLASS_NAME,
    LATE_AFTER_MINUTES,
    MIN_FACE_SHARPNESS_LAPLACIAN,
    OUTPUTS_DIR,
    SFACE_COSINE_THRESHOLD,
)
from database.attendance_db import AttendanceDB
from vision.face_recognizer import FaceRecognitionEngine
from vision.head_pose import HeadPoseEstimator
from vision.liveness import detect_phone_screen_bezel, verify_true_blink_sequence
from vision.enrollment import STEPS, face_position, matches_step
from vision.preprocess import ImagePreprocessor

WEB_DIR = BASE_DIR / "web"
FACES_PREVIEW_DIR = OUTPUTS_DIR / "faces"
FACES_PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
_SAFE_STUDENT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

QR_SECRET = (os.environ.get("SMART_ROOM_QR_SECRET") or secrets.token_hex(32)).encode("utf-8")
QR_ROTATE_SECONDS = 5 * 60
QR_TOKEN_HEX_LENGTH = 32  # 128-bit truncated HMAC; every phone request schema accepts this length.

COMMON_API_TOKEN = os.environ.get("SMART_ROOM_API_TOKEN", "")
ADMIN_TOKEN = os.environ.get("SMART_ROOM_ADMIN_TOKEN") or COMMON_API_TOKEN or "admin123"
CAMERA_TOKEN = os.environ.get("SMART_ROOM_CAMERA_TOKEN") or COMMON_API_TOKEN or "smartroom_cam_2026"
staff_auth = HTTPBasic(auto_error=False)
camera_auth = HTTPBearer(auto_error=False)

app = FastAPI(title="SMART ROOM API", version="1.2")


def _session_started_ts(value: str) -> float:
    """Recover the persisted local session start instead of resetting lateness on restart."""
    try:
        return datetime.strptime(value, "%Y-%m-%d %H:%M:%S").timestamp()
    except (TypeError, ValueError, OverflowError):
        return time.time()


def _build_session_state(row: dict, is_open: bool) -> dict:
    cid = (row.get("class_id") or row.get("class_name") or DEFAULT_CLASS_NAME).strip()
    cname = (row.get("class_name") or cid).strip()
    sched_start = (row.get("scheduled_start") or row.get("started_at") or "").strip()
    started_at = row.get("started_at") or sched_start
    late_min = row.get("late_after_min")
    if late_min is None:
        late_min = int(LATE_AFTER_MINUTES)
    return {
        "id": int(row["id"]),
        "class_id": cid,
        "class_name": cname,
        "room": row.get("room") or "",
        "session_date": row.get("session_date") or (started_at[:10] if started_at else ""),
        "scheduled_start": sched_start or started_at,
        "scheduled_end": row.get("scheduled_end") or "",
        "late_after_min": int(late_min),
        "activity_mode": (row.get("activity_mode") or "lecture").strip() or "lecture",
        "started_at": started_at,
        "ended_at": row.get("ended_at"),
        "started_ts": _session_started_ts(sched_start or started_at),
        "is_open": bool(is_open),
    }


@app.middleware("http")
async def limit_request_size(request: Request, call_next):
    raw_length = request.headers.get("content-length")
    if raw_length:
        try:
            content_length = int(raw_length)
        except ValueError:
            return JSONResponse({"detail": "Content-Length không hợp lệ."}, status_code=400)
        if content_length < 0 or content_length > 30_000_000:
            return JSONResponse({"detail": "Request vượt giới hạn 30 MB."}, status_code=413)
    return await call_next(request)


db = AttendanceDB()
preprocessor = ImagePreprocessor()
face_engine = FaceRecognitionEngine()
pose_estimator = HeadPoseEstimator(mode="image")
vision_lock = threading.Lock()
state_lock = threading.RLock()

public_config = {
    "public_base_url": os.environ.get("SMART_ROOM_PUBLIC_URL", "").strip().rstrip("/"),
}

open_sess = db.get_latest_open_session()
if open_sess is None:
    last_sess = db.get_latest_session()
    if last_sess is None:
        sid_init, _ = db.create_session(DEFAULT_CLASS_NAME)
        init_row = db.get_session(sid_init) or {
            "id": sid_init,
            "class_id": DEFAULT_CLASS_NAME,
            "class_name": DEFAULT_CLASS_NAME,
            "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        active_session = _build_session_state(init_row, is_open=True)
    else:
        active_session = _build_session_state(last_sess, is_open=False)
else:
    active_session = _build_session_state(open_sess, is_open=True)


def _empty_observation() -> dict:
    return {
        "updated_at": None,
        "camera_online": False,
        "fps": 0.0,
        "observed_count": 0,
        "person_count": 0,
        "head_confidence": 0.0,
        "person_confidence": 0.0,
        "detection_fps": 0.0,
        "processing_fps": 0.0,
        "cpu_usage_percent": 0.0,
        "ram_usage_percent": 0.0,
        "app_memory_mb": 0.0,
        "model_name": "",
        "input_resolution": "",
        "camera_index": None,
        "unknown_count": 0,
        "facing": 0,
        "distracted": 0,
        "unknown_pose": 0,
        "observed_students": [],
    }


classroom_observation = _empty_observation()


def _make_qr_token(session_id: int, slot: Optional[int] = None) -> str:
    if slot is None:
        slot = int(time.time() // QR_ROTATE_SECONDS)
    msg = f"{session_id}:{slot}".encode("utf-8")
    return hmac.new(QR_SECRET, msg, hashlib.sha256).hexdigest()[:QR_TOKEN_HEX_LENGTH]


def _verify_qr_token(session_id: int, token: Optional[str]) -> bool:
    if not token:
        return False
    now_slot = int(time.time() // QR_ROTATE_SECONDS)
    return any(
        hmac.compare_digest(token, expected)
        for expected in (_make_qr_token(session_id, now_slot), _make_qr_token(session_id, now_slot - 1))
    )


def require_staff(credentials: Optional[HTTPBasicCredentials] = Depends(staff_auth)) -> None:
    valid_user = credentials is not None and secrets.compare_digest(credentials.username, "teacher")
    valid_password = credentials is not None and secrets.compare_digest(credentials.password, ADMIN_TOKEN)
    if not (valid_user and valid_password):
        raise HTTPException(
            status_code=401,
            detail="Cần đăng nhập giảng viên.",
            headers={"WWW-Authenticate": "Basic realm=SmartRoom"},
        )


def require_camera(credentials: Optional[HTTPAuthorizationCredentials] = Depends(camera_auth)) -> None:
    if credentials is None or credentials.scheme.lower() != "bearer" or not secrets.compare_digest(
        credentials.credentials, CAMERA_TOKEN
    ):
        raise HTTPException(status_code=401, detail="Camera chưa được xác thực.")


def verify_mobile_request(session_id: int, token: Optional[str]) -> bool:
    with state_lock:
        current_session = int(active_session["id"])
        is_open = bool(active_session.get("is_open", True))
    return is_open and session_id == current_session and _verify_qr_token(current_session, token)


def _student_belongs_to_active_session(student: dict, session_id: int, session_class_key: str) -> bool:
    """Kiểm tra tư cách thành viên buổi học qua bảng quan hệ; tương thích mock contract test."""
    sid = str(student.get("student_id") or "").strip()
    checker = getattr(db, "is_student_in_session", None)
    if callable(checker):
        in_sess = checker(session_id, sid)
        if isinstance(in_sess, bool):
            return in_sess
    if "classes" in student and isinstance(student["classes"], (list, tuple, set)):
        return session_class_key in student["classes"]
    return str(student.get("class_name", "")).strip() == session_class_key


def _resolve_qr_origin(request: Request, override: Optional[str] = None) -> str:
    if override and override.strip():
        return override.strip().rstrip("/")
    with state_lock:
        if public_config["public_base_url"]:
            return public_config["public_base_url"]
    return str(request.base_url).rstrip("/")


def _decode_base64_image(data_url: str) -> Optional[np.ndarray]:
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    try:
        raw = base64.b64decode(data_url, validate=True)
        if not raw or len(raw) > 2_000_000:
            return None
        arr = np.frombuffer(raw, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _resolve_face_paths(student_id: str, faces_dir: Path = FACES_PREVIEW_DIR) -> Optional[Tuple[Path, Path]]:
    """Resolve and validate preview image & sample folder strictly inside faces_dir."""
    raw = (student_id or "").strip()
    if not _SAFE_STUDENT_ID_RE.fullmatch(raw):
        return None
    base_dir = Path(faces_dir).resolve()
    preview_file = (base_dir / f"{raw}.jpg").resolve()
    samples_dir = (base_dir / raw).resolve()
    try:
        preview_file.relative_to(base_dir)
        samples_dir.relative_to(base_dir)
    except ValueError:
        return None
    if preview_file.parent != base_dir or samples_dir.parent != base_dir:
        return None
    return preview_file, samples_dir


def delete_student_face_artifacts(student_id: str, faces_dir: Path = FACES_PREVIEW_DIR) -> List[str]:
    """Delete both preview JPG and 5-pose sample directory safely; return failed paths if any."""
    paths = _resolve_face_paths(student_id, faces_dir)
    if paths is None:
        return []
    preview_file, samples_dir = paths
    failed: List[str] = []
    if preview_file.exists() or preview_file.is_symlink():
        try:
            if preview_file.is_symlink() or preview_file.is_file():
                preview_file.unlink()
            else:
                failed.append(str(preview_file))
        except OSError:
            failed.append(str(preview_file))

    if samples_dir.exists() or samples_dir.is_symlink():
        if samples_dir.is_symlink():
            try:
                samples_dir.unlink()
            except OSError:
                failed.append(str(samples_dir))
        elif samples_dir.is_dir():
            base_resolved = Path(faces_dir).resolve()
            for child in list(samples_dir.iterdir()):
                try:
                    resolved_child = child.resolve()
                    resolved_child.relative_to(base_resolved)
                    if child.is_file() or child.is_symlink():
                        child.unlink()
                    else:
                        failed.append(str(child))
                except (OSError, ValueError):
                    failed.append(str(child))
            try:
                samples_dir.rmdir()
            except OSError:
                failed.append(str(samples_dir))
    return failed


def _save_face_preview(student_id: str, aligned_bgr: np.ndarray) -> None:
    paths = _resolve_face_paths(student_id)
    if paths is None:
        return
    dst, _ = paths
    ok, buf = cv2.imencode(".jpg", aligned_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if ok:
        dst.write_bytes(buf.tobytes())


def _save_face_enrollment_samples(student_id: str, samples) -> int:
    """Save only five aligned 112px face crops under ignored local outputs."""
    paths = _resolve_face_paths(student_id)
    if paths is None:
        return 0
    _, directory = paths
    directory.mkdir(parents=True, exist_ok=True)
    saved = 0
    for index, (_, aligned_bgr, _) in enumerate(samples):
        if aligned_bgr is None or aligned_bgr.shape[:2] != (112, 112):
            continue
        ok, encoded = cv2.imencode(".jpg", aligned_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if ok:
            (directory / f"pose_{index + 1}.jpg").write_bytes(encoded.tobytes())
            saved += 1
    return saved


# ----- Schemas -----
class PublicUrlPayload(BaseModel):
    public_base_url: str = Field(default="", max_length=255)


class PreflightRequest(BaseModel):
    student_id: str = Field(min_length=1, max_length=64)
    session_id: int
    token: str


class VerifyCheckinRequest(BaseModel):
    student_id: str = Field(default="", max_length=64)
    session_id: int
    token: str = Field(min_length=16, max_length=128)
    frames: List[str] = Field(min_length=3, max_length=12)


class EnrollRequest(BaseModel):
    student_id: str = Field(min_length=1, max_length=64)
    full_name: str = Field(min_length=1, max_length=120)
    session_id: int
    token: str = Field(min_length=16, max_length=128)
    attempt: str = Field(default="", max_length=64)
    step: int = Field(ge=0, le=4)
    frame: str = Field(min_length=1, max_length=800000)


class ApproveStudentPayload(BaseModel):
    approve: bool = True


class UpdateStudentPayload(BaseModel):
    student_id: str = Field(min_length=1, max_length=64)
    full_name: str = Field(min_length=1, max_length=120)


class ClassCreatePayload(BaseModel):
    class_id: str = Field(min_length=1, max_length=64)
    class_name: str = Field(default="", max_length=120)
    room: str = Field(default="", max_length=64)
    late_after_min: int = Field(default=int(LATE_AFTER_MINUTES), ge=0, le=240)


class ClassMemberPayload(BaseModel):
    student_id: str = Field(min_length=1, max_length=64)


class ImportRosterCsvPayload(BaseModel):
    csv_text: str = Field(min_length=1, max_length=1_500_000)
    class_name: str = Field(default="", max_length=120)
    room: str = Field(default="", max_length=64)


class SessionModePayload(BaseModel):
    activity_mode: str = Field(min_length=1, max_length=32)


class ManualRequestPayload(BaseModel):
    student_id: str = Field(min_length=1, max_length=64)
    session_id: int
    token: str = Field(min_length=16, max_length=128)
    reason: str = Field(default="Khong xac minh duoc khuon mat sau 3 lan thu", max_length=300)


class ResolveManualPayload(BaseModel):
    approve: bool
    note: str = "GV duyet thu cong"


class NewSessionPayload(BaseModel):
    class_name: str = Field(default=DEFAULT_CLASS_NAME, min_length=1, max_length=80)
    class_id: str = Field(default="", max_length=64)
    room: str = Field(default="", max_length=64)
    scheduled_start: str = Field(default="", max_length=32)
    scheduled_end: str = Field(default="", max_length=32)
    late_after_min: Optional[int] = Field(default=None, ge=0, le=240)


class SelectSessionPayload(BaseModel):
    session_id: int = Field(ge=1)


class ExcuseAbsencePayload(BaseModel):
    student_id: str = Field(min_length=1, max_length=64)
    excused: bool = True
    note: str = Field(default="GV xac nhan nghi co phep", max_length=300)


class CameraObservationPayload(BaseModel):
    session_id: int
    fps: float = Field(default=0.0, ge=0.0, le=120.0)
    processing_fps: float = Field(default=0.0, ge=0.0, le=120.0)
    detection_fps: float = Field(default=0.0, ge=0.0, le=120.0)
    head_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    person_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    cpu_usage_percent: float = Field(default=0.0, ge=0.0, le=100.0)
    ram_usage_percent: float = Field(default=0.0, ge=0.0, le=100.0)
    app_memory_mb: float = Field(default=0.0, ge=0.0, le=65536.0)
    model_name: str = Field(default="", max_length=120)
    input_resolution: str = Field(default="", max_length=24)
    camera_index: Optional[int] = Field(default=None, ge=0, le=100)
    observed_count: int = Field(default=0, ge=0, le=1000)
    person_count: int = Field(default=0, ge=0, le=1000)
    unknown_count: int = Field(default=0, ge=0, le=1000)
    facing: int = Field(default=0, ge=0, le=1000)
    head_down: int = Field(default=0, ge=0, le=1000)
    distracted: int = Field(default=0, ge=0, le=1000)
    unknown_pose: int = Field(default=0, ge=0, le=1000)
    observed_students: List[dict] = Field(default_factory=list, max_length=200)
    presence_deltas: List[dict] = Field(default_factory=list, max_length=200)


class CameraCheckinPayload(BaseModel):
    session_id: int
    student_id: str = Field(min_length=1, max_length=64)
    similarity: float = Field(ge=0.0, le=1.0)


class CameraEventPayload(BaseModel):
    session_id: int
    event_id: Optional[str] = Field(default=None, min_length=8, max_length=64)
    student_id: Optional[str] = Field(default=None, max_length=64)
    track_id: int = Field(default=0, ge=0)
    event_type: str = Field(min_length=1, max_length=120)
    duration_sec: float = Field(default=0.0, ge=0.0, le=3600.0)


# ----- Web Pages -----
@app.get("/", response_class=HTMLResponse, dependencies=[Depends(require_staff)])
def root_page():
    return FileResponse(WEB_DIR / "dashboard.html")


@app.get("/dashboard", response_class=HTMLResponse, dependencies=[Depends(require_staff)])
def dashboard_page():
    return FileResponse(WEB_DIR / "dashboard.html")


@app.get("/checkin", response_class=HTMLResponse)
def checkin_page():
    return FileResponse(WEB_DIR / "checkin.html")


@app.get("/api/health")
def health_check():
    with state_lock:
        sid = active_session["id"]
        cid = active_session.get("class_id") or active_session["class_name"]
        cname = active_session["class_name"]
        room = active_session.get("room", "")
        is_open = bool(active_session.get("is_open", True))
    return {
        "ok": True,
        "session_id": sid,
        "class_id": cid,
        "class_name": cname,
        "room": room,
        "session_open": is_open,
        "server_time": time.time(),
    }


@app.get("/api/faces/{student_id}.jpg", dependencies=[Depends(require_staff)])
def get_face_preview(student_id: str):
    paths = _resolve_face_paths(student_id)
    if paths is None:
        raise HTTPException(status_code=400, detail="MSSV không hợp lệ.")
    preview_path, samples_dir = paths
    path = preview_path if preview_path.is_file() else (samples_dir / "pose_1.jpg")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Chưa có ảnh đại diện mẫu")
    return FileResponse(str(path), media_type="image/jpeg")


# ----- Config Public URL & Dynamic QR -----
@app.post("/api/config/public-url", dependencies=[Depends(require_staff)])
def set_public_url(payload: PublicUrlPayload):
    url = payload.public_base_url.strip().rstrip("/")
    if url:
        parsed = urlsplit(url)
        local_http = parsed.scheme == "http" and parsed.hostname == "127.0.0.1"
        public_https = parsed.scheme == "https" and bool(parsed.hostname)
        if (not (local_http or public_https) or parsed.username or parsed.password
                or parsed.path or parsed.query or parsed.fragment):
            raise HTTPException(
                status_code=400,
                detail="Nhập origin HTTPS hợp lệ, không kèm path hoặc thông tin đăng nhập.",
            )
    with state_lock:
        public_config["public_base_url"] = url
    return {"ok": True, "public_base_url": url}


@app.get("/api/qr", dependencies=[Depends(require_staff)])
def get_qr_svg(request: Request, base_url: Optional[str] = None):
    with state_lock:
        sid = active_session["id"]
        is_open = bool(active_session.get("is_open", True))
    if not is_open:
        raise HTTPException(status_code=409, detail="Buổi học đã đóng; hãy mở buổi mới để tạo QR.")
    token = _make_qr_token(sid)
    origin = _resolve_qr_origin(request, base_url)
    url = f"{origin}/checkin?session={sid}&token={token}"
    img = qrcode.make(url, image_factory=qrcode.image.svg.SvgPathImage, box_size=8, border=2)
    buf = io.BytesIO()
    img.save(buf)
    return Response(
        content=buf.getvalue(),
        media_type="image/svg+xml",
        headers={"X-Checkin-Url": url, "X-QR-Token": token},
    )


# ----- Classes, Memberships & Sessions -----
@app.get("/api/classes", dependencies=[Depends(require_staff)])
def list_classes_api():
    return {"ok": True, "classes": db.list_classes()}


@app.post("/api/classes", dependencies=[Depends(require_staff)])
def upsert_class_api(payload: ClassCreatePayload):
    cid = payload.class_id.strip()
    if not _SAFE_STUDENT_ID_RE.fullmatch(cid):
        raise HTTPException(status_code=400, detail="Mã lớp chỉ gồm chữ, số, gạch ngang hoặc gạch dưới (1-64 ký tự).")
    cls = db.ensure_class(
        class_id=cid,
        class_name=payload.class_name.strip() or cid,
        room=payload.room.strip(),
        late_after_min=payload.late_after_min,
    )
    return {"ok": True, "class": cls}


@app.post("/api/classes/{class_id}/members", dependencies=[Depends(require_staff)])
def add_member_to_class_api(class_id: str, payload: ClassMemberPayload):
    cid = class_id.strip()
    sid = payload.student_id.strip()
    if db.get_student(sid) is None:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy hồ sơ sinh viên {sid}.")
    added = db.add_class_member(cid, sid)
    return {
        "ok": True,
        "added": added,
        "class_id": cid,
        "student_id": sid,
        "classes": db.list_student_classes(sid),
    }


@app.delete("/api/classes/{class_id}/members/{student_id}", dependencies=[Depends(require_staff)])
def remove_member_from_class_api(class_id: str, student_id: str):
    """Gỡ sinh viên khỏi 1 lớp mà KHÔNG xóa hồ sơ khuôn mặt hay ảnh hưởng lớp khác."""
    removed = db.remove_class_member(class_id.strip(), student_id.strip())
    if not removed:
        raise HTTPException(status_code=404, detail="Sinh viên không thuộc lớp này.")
    return {
        "ok": True,
        "class_id": class_id.strip(),
        "student_id": student_id.strip(),
        "remaining_classes": db.list_student_classes(student_id.strip()),
    }


@app.post("/api/classes/{class_id}/import-csv", dependencies=[Depends(require_staff)])
def import_class_roster_api(class_id: str, payload: ImportRosterCsvPayload):
    """Import danh sách sinh viên theo lớp từ nội dung CSV/TSV."""
    cid = class_id.strip()
    if not _SAFE_STUDENT_ID_RE.fullmatch(cid):
        raise HTTPException(status_code=400, detail="Mã lớp chỉ gồm chữ, số, gạch ngang hoặc gạch dưới.")
    try:
        summary = db.import_class_roster_csv(
            class_id=cid,
            csv_text=payload.csv_text,
            class_name=payload.class_name,
            room=payload.room,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, **summary}


@app.get("/api/classes/{class_id}/report", dependencies=[Depends(require_staff)])
def get_class_report_api(class_id: str):
    """Trả dữ liệu báo cáo tổng hợp cấp lớp xuyên suốt tất cả các buổi học."""
    cid = class_id.strip()
    if db.get_class(cid) is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy lớp học.")
    return {"ok": True, "report": db.get_class_semester_report(cid)}


@app.get("/api/classes/{class_id}/export", dependencies=[Depends(require_staff)])
def export_class_report_api(class_id: str):
    """Xuất file CSV báo cáo tổng hợp theo lớp xuyên suốt toàn bộ các buổi học."""
    cid = class_id.strip()
    if db.get_class(cid) is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy lớp học.")
    path = db.export_class_report_csv(cid)
    if path is None or not path.exists():
        raise HTTPException(status_code=500, detail="Không xuất được báo cáo tổng hợp lớp.")
    return FileResponse(str(path), filename=path.name, media_type="text/csv")


@app.post("/api/session/mode", dependencies=[Depends(require_staff)])
def update_session_activity_mode(payload: SessionModePayload):
    """Đổi kịch bản hoạt động của tiết học (lecture | seatwork | discussion)."""
    mode = payload.activity_mode.strip().lower()
    with state_lock:
        sid = int(active_session["id"])
        try:
            ok = db.set_session_activity_mode(sid, mode)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not ok:
            raise HTTPException(status_code=404, detail="Không tìm thấy buổi học.")
        active_session["activity_mode"] = mode
    return {"ok": True, "session_id": sid, "activity_mode": mode}


@app.get("/api/sessions", dependencies=[Depends(require_staff)])
def list_sessions_api(class_id: Optional[str] = None, limit: int = Query(default=20, ge=1, le=100)):
    return {"ok": True, "sessions": db.list_sessions(limit=limit, class_id=class_id)}


@app.post("/api/session/select", dependencies=[Depends(require_staff)])
def select_session_api(payload: SelectSessionPayload):
    """Chọn xem một buổi học đã mở hoặc đã đóng trên Dashboard mà không tự mở lại buổi cũ."""
    row = db.get_session(payload.session_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy buổi học.")
    is_open = (row.get("ended_at") is None or not str(row.get("ended_at")).strip()) and row.get("status") != "closed"
    with state_lock:
        # Không cho phép chuyển sang buổi khác nếu đang có một buổi mở khác chưa đóng?
        # Nếu buổi được chọn là buổi đã đóng để tra cứu/chấm phép/xuất CSV mà hiện đang có buổi mở,
        # chỉ cho phép chuyển active_session khi buổi hiện tại đã đóng hoặc chọn lại chính buổi đang mở.
        if active_session.get("is_open", False) and int(active_session["id"]) != int(row["id"]) and not is_open:
            raise HTTPException(
                status_code=409,
                detail=f"Buổi #{active_session['id']} đang mở. Hãy đóng buổi hiện tại trước khi xem/chỉnh sửa buổi cũ.",
            )
        active_session.clear()
        active_session.update(_build_session_state(row, is_open=is_open))
    return {"ok": True, "session": dict(active_session)}


@app.post("/api/session/open", dependencies=[Depends(require_staff)])
def open_new_session(payload: NewSessionPayload):
    with state_lock:
        if active_session.get("is_open", True):
            old_id = active_session["id"]
            db.finish_session(old_id, classroom_observation["observed_count"], 0.0)

        cid = getattr(payload, "class_id", "") or ""
        room = getattr(payload, "room", "") or ""
        sched_start = getattr(payload, "scheduled_start", "") or ""
        sched_end = getattr(payload, "scheduled_end", "") or ""
        late_min = getattr(payload, "late_after_min", None)

        if not (cid or room or sched_start or sched_end or late_min is not None):
            new_id, started = db.create_session(payload.class_name)
        else:
            new_id, started = db.create_session(
                payload.class_name,
                room=room,
                scheduled_start=sched_start or None,
                scheduled_end=sched_end,
                late_after_min=late_min,
                class_id=cid or None,
            )

        get_sess = getattr(db, "get_session", None)
        persisted = get_sess(new_id) if callable(get_sess) else None
        if isinstance(persisted, dict):
            eff_start = persisted.get("scheduled_start") or persisted.get("started_at") or started.strftime("%Y-%m-%d %H:%M:%S")
            active_session.update(
                {
                    "id": new_id,
                    "class_id": persisted.get("class_id") or (cid.strip() or payload.class_name.strip()),
                    "class_name": persisted.get("class_name") or payload.class_name,
                    "room": persisted.get("room") or room,
                    "session_date": persisted.get("session_date") or eff_start[:10],
                    "scheduled_start": eff_start,
                    "scheduled_end": persisted.get("scheduled_end") or sched_end,
                    "late_after_min": int(persisted.get("late_after_min") if persisted.get("late_after_min") is not None else LATE_AFTER_MINUTES),
                    "started_at": persisted.get("started_at") or started.strftime("%Y-%m-%d %H:%M:%S"),
                    "ended_at": None,
                    "started_ts": _session_started_ts(eff_start) if sched_start else time.time(),
                    "is_open": True,
                }
            )
        else:
            active_session.update(
                {
                    "id": new_id,
                    "class_id": cid.strip() or payload.class_name,
                    "class_name": payload.class_name,
                    "started_at": started.strftime("%Y-%m-%d %H:%M:%S"),
                    "started_ts": time.time(),
                    "is_open": True,
                }
            )

        # Do not present the previous session's camera telemetry as if it
        # belonged to the new session while the camera is still syncing.
        classroom_observation.update(
            {
                "updated_at": None,
                "camera_online": False,
                "fps": 0.0,
                "observed_count": 0,
                "person_count": 0,
                "head_confidence": 0.0,
                "person_confidence": 0.0,
                "detection_fps": 0.0,
                "processing_fps": 0.0,
                "cpu_usage_percent": 0.0,
                "ram_usage_percent": 0.0,
                "app_memory_mb": 0.0,
                "model_name": "",
                "input_resolution": "",
                "camera_index": None,
                "unknown_count": 0,
                "facing": 0,
                "distracted": 0,
                "unknown_pose": 0,
                "observed_students": [],
            }
        )
    return {"ok": True, "session": dict(active_session)}


@app.post("/api/session/close", dependencies=[Depends(require_staff)])
def close_active_session():
    with state_lock:
        if not active_session.get("is_open", True):
            return {"ok": True, "already_closed": True, "session": dict(active_session)}
        db.finish_session(active_session["id"], classroom_observation["observed_count"], 0.0)
        active_session["is_open"] = False
        classroom_observation.update({
            "updated_at": None,
            "camera_online": False,
            "fps": 0.0,
            "observed_count": 0,
            "person_count": 0,
            "model_name": "",
            "observed_students": [],
        })
        return {"ok": True, "already_closed": False, "session": dict(active_session)}


@app.post("/api/session/{session_id}/excuse", dependencies=[Depends(require_staff)])
def excuse_student_absence(session_id: int, payload: ExcuseAbsencePayload):
    """Đánh dấu 'Có phép' kèm lý do cho sinh viên vắng/chưa điểm danh (không tạo check-in giả)."""
    try:
        updated = db.set_absence_excuse(
            session_id=session_id,
            student_id=payload.student_id.strip(),
            excused=payload.excused,
            note=payload.note,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not updated:
        raise HTTPException(status_code=404, detail="Không tìm thấy sinh viên trong danh sách thành viên của buổi học này.")
    return {"ok": True, "session_id": session_id, "student_id": payload.student_id.strip(), "excused": payload.excused}


@app.get("/api/dashboard", dependencies=[Depends(require_staff)])
def get_dashboard_data(request: Request):
    with state_lock:
        sess = dict(active_session)
        obs = dict(classroom_observation)
        pub_url = public_config["public_base_url"]
        if obs["updated_at"] is not None:
            obs["camera_online"] = (time.time() - obs["updated_at"]) <= 6.0

    is_open = bool(sess.get("is_open", True))
    class_key = sess.get("class_id") or sess["class_name"]
    token = _make_qr_token(sess["id"]) if is_open else ""
    origin = _resolve_qr_origin(request)
    checkin_url = f"{origin}/checkin?session={sess['id']}&token={token}" if is_open else ""
    qr_is_localhost = ("localhost" in origin.lower()) or ("127.0.0.1" in origin)

    attendance = db.get_session_attendance(sess["id"], class_key)
    roster_attendance = db.get_session_roster_attendance(sess["id"])
    students = db.list_students(class_key)
    all_students = db.list_students(None)
    for collection in (students, all_students):
        for st in collection:
            paths = _resolve_face_paths(st["student_id"])
            st["has_preview"] = bool(
                paths is not None and (paths[0].is_file() or (paths[1] / "pose_1.jpg").is_file())
            )

    manual_reqs = db.list_manual_requests(sess["id"], class_key)
    behavior_summary = db.get_behavior_summary_by_student(sess["id"], class_name=class_key)
    events = db.get_behavior_events(sess["id"], limit=30, class_name=class_key, include_unknown=False)

    # Sĩ số buổi học dựa trên snapshot thành viên buổi (tránh đổi lớp hôm nay làm sai sĩ số buổi cũ)
    total_session_members = len(roster_attendance) if roster_attendance else len(
        [s for s in students if s.get("profile_status") == "active"]
    )
    absent_count = sum(1 for r in roster_attendance if r["status"] == "Vang")
    excused_count = sum(1 for r in roster_attendance if r["status"] == "Co phep")
    pending_checkin_count = sum(1 for r in roster_attendance if r["status"] == "Chua diem danh")
    scenario_alerts = [
        {
            "student_id": r["student_id"],
            "full_name": r["full_name"],
            "flag": r["scenario_flag"],
            "checked_in_at": r["checked_in_at"],
            "presence_seconds": r["presence_seconds"],
        }
        for r in roster_attendance
        if r.get("scenario_flag")
    ]

    # Cảnh báo nếu buổi đang mở từ ngày trước (quên đóng buổi hôm trước)
    today_str = datetime.now().strftime("%Y-%m-%d")
    sess_date = (sess.get("session_date") or (sess.get("started_at") or "")[:10]).strip()
    stale_open_session = bool(is_open and sess_date and sess_date != today_str)

    return {
        "session": sess,
        "stale_open_session": stale_open_session,
        "scenario_alerts": scenario_alerts,
        "classes": db.list_classes(),
        "recent_sessions": db.list_sessions(limit=15),
        "class_report": db.get_class_semester_report(class_key),
        "public_base_url": pub_url,
        "checkin_url": checkin_url,
        "qr_is_localhost": qr_is_localhost,
        "qr_token": token,
        "total_registered": total_session_members,
        "checked_in_count": len(attendance),
        "absent_count": absent_count,
        "excused_count": excused_count,
        "pending_checkin_count": pending_checkin_count,
        "students": students,
        "all_students": all_students,
        "attendance": attendance,
        "roster_attendance": roster_attendance,
        "manual_requests": manual_reqs,
        "behavior_summary": behavior_summary,
        "behavior_events": events,
        "classroom": obs,
    }


@app.post("/api/students/{student_id}/approve", dependencies=[Depends(require_staff)])
def approve_student(student_id: str, payload: ApproveStudentPayload):
    new_status = "active" if payload.approve else "pending"
    if not db.set_profile_status(student_id, new_status):
        raise HTTPException(status_code=404, detail="Không tìm thấy sinh viên.")
    return {"ok": True, "student_id": student_id, "profile_status": new_status}


@app.put("/api/students/{student_id}", dependencies=[Depends(require_staff)])
def update_student(student_id: str, payload: UpdateStudentPayload):
    old_sid = student_id.strip()
    new_sid = payload.student_id.strip()
    name = payload.full_name.strip()
    if not name or not new_sid:
        raise HTTPException(status_code=400, detail="MSSV và họ tên không được để trống.")
    if not _SAFE_STUDENT_ID_RE.fullmatch(new_sid):
        raise HTTPException(status_code=400, detail="MSSV mới chỉ gồm chữ, số, gạch ngang hoặc gạch dưới.")
    try:
        updated = db.update_student_profile(old_sid, new_sid, name)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not updated:
        raise HTTPException(status_code=404, detail="Không tìm thấy sinh viên.")
    if new_sid != old_sid:
        old_paths = _resolve_face_paths(old_sid)
        new_paths = _resolve_face_paths(new_sid)
        if old_paths is not None and new_paths is not None:
            if old_paths[0].is_file():
                old_paths[0].replace(new_paths[0])
            if old_paths[1].is_dir():
                old_paths[1].replace(new_paths[1])
    return {"ok": True, "student_id": new_sid, "full_name": name}


@app.delete("/api/students/{student_id}", dependencies=[Depends(require_staff)])
def delete_student(student_id: str, force: bool = Query(default=False)):
    """Xóa sinh viên toàn hệ thống kèm cả ảnh đại diện & thư mục 5 ảnh tư thế.

    Chính sách lịch sử: nếu sinh viên đang thuộc >1 lớp hoặc đã có lịch sử điểm danh mà chưa đặt
    force=true, từ chối với HTTP 409 để giảng viên chọn 'Gỡ khỏi lớp' hoặc xác nhận xóa vĩnh viễn.
    Nếu xóa DB xong nhưng xóa file ảnh thất bại, trả HTTP 500 kèm retryable=true để gọi lại dọn nốt file.
    """
    sid = student_id.strip()
    paths = _resolve_face_paths(sid)
    if paths is None:
        raise HTTPException(status_code=400, detail="MSSV không hợp lệ.")

    student = db.get_student(sid)
    files_exist = paths[0].exists() or paths[1].exists()
    if student is None and not files_exist:
        raise HTTPException(status_code=404, detail="Không tìm thấy sinh viên.")

    if student is not None and not force:
        history = db.get_student_history_summary(sid)
        if history["attendance_count"] > 0 or len(history["classes"]) > 1:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Hồ sơ {sid} đang thuộc {len(history['classes'])} lớp ({', '.join(history['classes'])}) "
                    f"và có {history['attendance_count']} bản ghi điểm danh. "
                    "Hãy dùng 'Gỡ khỏi lớp' để giữ hồ sơ cho lớp khác/lịch sử, hoặc xác nhận xóa toàn hệ thống."
                ),
            )

    if student is not None:
        db.delete_student(sid)

    failed_files = delete_student_face_artifacts(sid)
    if failed_files:
        return JSONResponse(
            status_code=500,
            content={
                "ok": False,
                "code": "FILE_CLEANUP_FAILED",
                "retryable": True,
                "failed_count": len(failed_files),
                "detail": "Đã xóa hồ sơ trong DB nhưng chưa xóa hết file ảnh khuôn mặt. Hãy bấm xóa lại để dọn sạch.",
            },
        )
    return {"ok": True, "deleted_student_id": sid}


@app.get("/api/export", dependencies=[Depends(require_staff)])
def export_csv(session_id: Optional[int] = None):
    with state_lock:
        sid = int(session_id) if session_id is not None else int(active_session["id"])
        cname = active_session.get("class_id") or active_session["class_name"]
    if session_id is not None:
        row = db.get_session(sid)
        if row is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy buổi học để xuất CSV.")
        cname = row.get("class_id") or row["class_name"]
    path = db.export_session_csv(sid, cname)
    if path is None or not path.exists():
        raise HTTPException(status_code=500, detail="Không xuất được file CSV")
    return FileResponse(str(path), filename=path.name, media_type="text/csv")


@app.get("/api/export/summary.json", dependencies=[Depends(require_staff)])
def export_session_summary_json():
    with state_lock:
        session_id = int(active_session["id"])
        observation = dict(classroom_observation)
    summary = db.get_session_summary(session_id)
    if summary is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy buổi học.")
    camera_online = (
        observation["updated_at"] is not None
        and time.time() - observation["updated_at"] <= 6.0
    )
    payload = {
        "schema_version": 1,
        "exported_at_unix": time.time(),
        "session": summary,
        "camera_snapshot": (
            {
                "online": True,
                "observed_heads": observation["observed_count"],
                "detected_people": observation["person_count"],
                "observed_at_unix": observation["updated_at"],
            }
            if camera_online else None
        ),
    }
    return JSONResponse(
        content=payload,
        headers={"Content-Disposition": f'attachment; filename="smart_room_session_{session_id}_summary.json"'},
    )


# ----- Preflight, Controlled Enroll & Per-Frame Consistent Check-in -----
@app.post("/api/checkin/preflight")
def checkin_preflight(payload: PreflightRequest):
    sid = payload.student_id.strip()
    if not sid:
        return {"ok": False, "code": "EMPTY_ID", "message": "Vui lòng nhập MSSV."}

    if not verify_mobile_request(payload.session_id, payload.token):
        return {"ok": False, "code": "QR_EXPIRED", "message": "Mã QR đã hết hạn (5 phút). Vui lòng quét lại mã trên bảng."}

    session_id = payload.session_id
    student = db.get_student(sid)
    if student is None:
        return {
            "ok": False,
            "code": "NOT_REGISTERED",
            "message": f"MSSV {sid} chưa đăng ký khuôn mặt. Hãy chuyển sang tab Đăng ký.",
        }

    if student.get("profile_status") == "unregistered" or (
        isinstance(student.get("sample_count"), int) and student["sample_count"] == 0
    ):
        return {
            "ok": False,
            "code": "FACE_NOT_ENROLLED",
            "message": f"MSSV {sid} đã có trong danh sách lớp nhưng chưa đăng ký khuôn mặt. Hãy chuyển sang tab Đăng ký.",
        }

    if student.get("profile_status") != "active":
        return {
            "ok": False,
            "code": "PROFILE_PENDING",
            "message": f"Hồ sơ {sid} đang chờ giảng viên duyệt trên Dashboard.",
        }

    with state_lock:
        if payload.session_id != active_session["id"]:
            return {"ok": False, "code": "QR_EXPIRED", "message": "Buổi học đã thay đổi. Vui lòng quét QR mới."}
        session_class = active_session.get("class_id") or active_session["class_name"]
    in_sess = db.is_student_in_session(session_id, sid) if hasattr(db, "is_student_in_session") else None
    belongs = (
        in_sess if isinstance(in_sess, bool)
        else (session_class in student["classes"] if isinstance(student.get("classes"), list)
              else student.get("class_name", "").strip() == session_class)
    )
    if not belongs:
        return {"ok": False, "code": "WRONG_CLASS", "message": "MSSV không thuộc lớp của buổi học đang mở."}

    if db.has_checked_in(session_id, sid):
        return {
            "ok": True,
            "already_checked_in": True,
            "student": student,
            "message": f"{student['full_name']} ({sid}) đã điểm danh buổi này rồi.",
        }

    return {
        "ok": True,
        "already_checked_in": False,
        "student": student,
        "message": "Sẵn sàng xác minh khuôn mặt.",
    }


enrollments = {}


def expire_enrollment(key):
    with vision_lock:
        enrollments.pop(key, None)


def _find_registered_face(embedding):
    """Return the best existing identity when an enrollment face is recognized."""
    gallery = db.load_gallery(only_active=False)
    sid, full_name, similarity = face_engine.match_embedding(embedding, gallery)
    if sid is None:
        return None
    return {"student_id": sid, "full_name": full_name, "similarity": similarity}


@app.post("/api/enroll")
def enroll_student(payload: EnrollRequest):
    t0 = time.monotonic()
    sid = payload.student_id.strip()
    name = payload.full_name.strip()
    if not sid or not name:
        raise HTTPException(status_code=400, detail="Thiếu MSSV hoặc Họ tên.")
    if not _SAFE_STUDENT_ID_RE.fullmatch(sid):
        raise HTTPException(status_code=400, detail="MSSV chỉ gồm chữ, số, gạch ngang hoặc gạch dưới (1-64 ký tự).")
    if not verify_mobile_request(payload.session_id, payload.token):
        raise HTTPException(status_code=403, detail="QR đã hết hạn hoặc thuộc buổi học khác.")
    with state_lock:
        enroll_class_key = active_session.get("class_id") or active_session["class_name"]
    existing_stu = db.get_student(sid)
    if existing_stu is not None:
        if int(existing_stu.get("sample_count") or 0) > 0 or existing_stu.get("profile_status") in {"active", "pending"}:
            raise HTTPException(
                status_code=409,
                detail="MSSV đã có hồ sơ khuôn mặt; giảng viên có thể thêm bạn vào lớp mới trên Dashboard.",
            )
        if enroll_class_key not in (existing_stu.get("classes") or []):
            raise HTTPException(
                status_code=403,
                detail="MSSV này thuộc danh sách lớp khác, không thuộc lớp đang mở.",
            )
    by_name = db.find_student_by_name(name)
    if by_name is not None and by_name["student_id"] != sid:
        raise HTTPException(status_code=409, detail="Họ tên này đã thuộc về một MSSV khác.")
    owner = (payload.session_id, sid, name, payload.token)
    with vision_lock:
        now = time.monotonic()
        key = payload.attempt
        if not key and payload.step == 0:
            if len(enrollments) >= 100:
                raise HTTPException(429, "Đang có nhiều lượt đăng ký. Hãy thử lại sau.")
            key = secrets.token_urlsafe(24)
            enrollments[key] = {"owner": owner, "samples": [], "deadline": now + 15, "front": None}
            cleanup = threading.Timer(50, expire_enrollment, args=(key,))
            cleanup.daemon = True
            cleanup.start()
        flow = enrollments.get(key)
        if not flow or flow["owner"] != owner or len(flow["samples"]) != payload.step:
            raise HTTPException(409, "Sai thứ tự hoặc lượt đăng ký đã hết hạn. Hãy bắt đầu lại.")

        def progress(message):
            left = flow["deadline"] - time.monotonic()
            if left <= 0:
                enrollments.pop(key, None)
                raise HTTPException(408, "Hết thời gian thực hiện. Hãy bắt đầu lại.")
            return {"ok": False, "attempt": key, "step": len(flow["samples"]),
                    "remaining": left, "message": message}

        progress("")
        img = _decode_base64_image(payload.frame)
        if img is None or img.shape[:2] != (480, 480):
            raise HTTPException(400, "Khung hình không hợp lệ.")
        enh, _ = preprocessor.enhance_illumination(img)
        faces = face_engine.detect_faces(enh)
        if len(faces) != 1:
            return progress("Chỉ để một người trong khung" if faces else "Đưa mặt vào vòng tròn")
        face = faces[0]
        position, hint = face_position(face, 480, 480)
        if position is None:
            return progress(hint)
        if not matches_step(payload.step, position, flow["front"]):
            return progress(STEPS[payload.step] + " nhẹ, giữ yên khi đúng hướng")
        aligned, emb = face_engine.align_and_extract(enh, face["raw"])
        sharp = preprocessor.compute_sharpness(aligned)
        if sharp < MIN_FACE_SHARPNESS_LAPLACIAN * .45:
            return progress("Giữ yên và tăng ánh sáng")
        chosen = flow["samples"]
        if payload.step == 0:
            duplicate = _find_registered_face(emb)
            if duplicate is not None:
                enrollments.pop(key, None)
                raise HTTPException(
                    status_code=409,
                    detail=f"Khuôn mặt đã có hồ sơ đăng ký ({duplicate['student_id']}).",
                )
        if chosen:
            gallery = {sid: {"embeddings": [chosen[0][2]]}}
            if not face_engine.verify_1to1(emb, sid, gallery, SFACE_COSINE_THRESHOLD)[0]:
                return progress("Quay nhẹ hơn để camera nhận ra cùng khuôn mặt")
        else:
            flow["front"] = position
        progress("")
        chosen.append((sharp, aligned, emb))
        if len(chosen) < len(STEPS):
            flow["deadline"] = time.monotonic() + 8
            return progress("Đã nhận mẫu. Chuyển sang bước tiếp theo.")
        del enrollments[key]
    elapsed_ms = round((time.monotonic() - t0) * 1000, 1)
    status = "pending"
    with state_lock:
        if not verify_mobile_request(payload.session_id, payload.token):
            raise HTTPException(status_code=403, detail="QR đã hết hạn trong lúc đăng ký.")
        latest_stu = db.get_student(sid)
        if latest_stu is not None and (
            int(latest_stu.get("sample_count") or 0) > 0 or latest_stu.get("profile_status") in {"active", "pending"}
        ):
            raise HTTPException(status_code=409, detail="MSSV vừa được đăng ký; hồ sơ không bị ghi đè.")
        by_name_now = db.find_student_by_name(name)
        if by_name_now is not None and by_name_now["student_id"] != sid:
            raise HTTPException(status_code=409, detail="Họ tên này vừa được đăng ký; hồ sơ không bị ghi đè.")
        duplicate = _find_registered_face(chosen[0][2])
        if duplicate is not None:
            raise HTTPException(
                status_code=409,
                detail=f"Khuôn mặt này vừa được đăng ký ({duplicate['student_id']}); hồ sơ không bị ghi đè.",
            )
        class_key = active_session.get("class_id") or active_session["class_name"]
        final_name = latest_stu["full_name"] if latest_stu is not None else name
        m_source = "import" if latest_stu is not None else "self_enroll"
        db.upsert_student(sid, final_name, class_key, profile_status=status, member_source=m_source)
        for sharp, _, emb in chosen:
            db.add_embedding(sid, emb, sharp)
        _save_face_enrollment_samples(sid, chosen)
        _save_face_preview(sid, chosen[0][1])

    msg = (
        f"Đăng ký thành công {name} ({sid}) với {len(chosen)} mẫu nét!"
        if status == "active"
        else f"Đã lưu {len(chosen)} mẫu cho {name} ({sid}). Vui lòng chờ giảng viên bấm Duyệt trên Dashboard."
    )
    return {
        "ok": True,
        "samples_saved": len(chosen),
        "profile_status": status,
        "best_sharpness": round(max(item[0] for item in chosen), 1),
        "elapsed_ms": elapsed_ms,
        "message": msg,
    }


@app.post("/api/checkin/verify")
def verify_checkin(payload: VerifyCheckinRequest):
    t0 = time.monotonic()
    sid = payload.student_id.strip()
    is_1to1_mode = bool(sid)
    with state_lock:
        current_session_id = int(active_session["id"])
        current_class_key = active_session.get("class_id") or active_session["class_name"]

    if not verify_mobile_request(payload.session_id, payload.token):
        return {"ok": False, "code": "QR_EXPIRED", "message": "Mã QR đã hết hạn. Vui lòng quét lại."}
    session_id = payload.session_id
    if session_id != current_session_id:
        return {"ok": False, "code": "QR_EXPIRED", "message": "Buổi học đã thay đổi. Vui lòng quét lại QR."}

    student = db.get_student(sid) if sid else None
    if sid and student is None:
        return {"ok": False, "code": "NOT_REGISTERED", "message": "MSSV chưa đăng ký khuôn mặt."}
    if student is not None and student.get("profile_status") != "active":
        return {"ok": False, "code": "PROFILE_PENDING", "message": "Hồ sơ đang chờ giảng viên duyệt."}
    if student is not None:
        in_sess = db.is_student_in_session(session_id, sid) if hasattr(db, "is_student_in_session") else None
        belongs = (
            in_sess if isinstance(in_sess, bool)
            else (current_class_key in student["classes"] if isinstance(student.get("classes"), list)
                  else student.get("class_name", "").strip() == current_class_key)
        )
        if not belongs:
            return {"ok": False, "code": "WRONG_CLASS", "message": "MSSV không thuộc lớp của buổi đang mở."}
    if sid and db.has_checked_in(session_id, sid):
        return {
            "ok": True,
            "already_checked_in": True,
            "message": f"{student['full_name']} đã điểm danh buổi này rồi.",
        }
    if len(payload.frames) < 3:
        return {"ok": False, "code": "TOO_FEW_FRAMES", "message": "Cần tối thiểu 3 khung hình liên tiếp."}

    gallery = db.load_gallery(only_active=True, class_name=current_class_key)

    frame_records = []
    rejected_multi = 0
    rejected_no_face = 0
    rejected_blur = 0
    screen_spoof_hits = 0

    with vision_lock:
        for b64 in payload.frames[:12]:
            img = _decode_base64_image(b64)
            if img is None:
                continue
            enh, _ = preprocessor.enhance_illumination(img)
            dets = face_engine.detect_faces(enh)
            if len(dets) > 1:
                rejected_multi += 1
                continue
            if len(dets) != 1:
                rejected_no_face += 1
                continue

            has_bezel, _ = detect_phone_screen_bezel(img, dets[0]["box"])
            if has_bezel:
                screen_spoof_hits += 1

            aligned, emb = face_engine.align_and_extract(enh, dets[0]["raw"])
            sharp = preprocessor.compute_sharpness(aligned)
            if sharp < MIN_FACE_SHARPNESS_LAPLACIAN * 0.4:
                rejected_blur += 1
                continue

            if sid:
                matched, sim = face_engine.verify_1to1(emb, sid, gallery, SFACE_COSINE_THRESHOLD)
                candidate_sid, candidate_name = (sid, student["full_name"]) if matched else (None, "Unknown")
            else:
                candidate_sid, candidate_name, sim = face_engine.match_embedding(emb, gallery)
                matched = candidate_sid is not None
            rgb = cv2.cvtColor(enh, cv2.COLOR_BGR2RGB)
            poses = pose_estimator.process(rgb)
            ear = float(poses[0].get("ear", 0.3)) if poses else None
            yaw = float(poses[0].get("yaw", 0.0)) if poses else None
            frame_records.append({"sharp": sharp, "matched": matched, "sid": candidate_sid,
                                  "name": candidate_name, "sim": sim, "ear": ear, "yaw": yaw})

    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
    if screen_spoof_hits >= 2:
        return {
            "ok": False,
            "code": "SPOOF_SCREEN_DETECTED",
            "elapsed_ms": elapsed_ms,
            "message": "Cảnh báo giả mạo: Phát hiện khung viền màn hình điện thoại / ảnh chụp trước camera!",
        }

    if not frame_records:
        if rejected_multi > 0:
            code, msg = "MULTI_FACE", "Phát hiện nhiều khuôn mặt trong khung. Chỉ để 1 người check-in."
        elif rejected_blur > 0:
            code, msg = "BLURRY", "Các khung hình đều bị mờ. Vui lòng giữ chắc tay và đủ sáng."
        else:
            code, msg = "NO_FACE", "Không phát hiện khuôn mặt rõ trong khung tròn."
        return {"ok": False, "code": code, "elapsed_ms": elapsed_ms, "message": msg}

    if not sid:
        votes = {}
        for record in frame_records:
            if record["matched"]:
                votes.setdefault(record["sid"], []).append(record)
        sid, matched_frames = max(votes.items(), key=lambda item: len(item[1]), default=(None, []))
        if not sid or len(matched_frames) / len(frame_records) < 0.6:
            return {"ok": False, "code": "MISMATCH", "matched_frames": f"{len(matched_frames)}/{len(frame_records)}",
                    "message": "Chưa nhận diện ổn định. Hãy nhập MSSV để xác minh 1:1 rồi thử lại."}
        second = sorted((len(rows) for key, rows in votes.items() if key != sid), reverse=True)
        if second and len(matched_frames) - second[0] < 2:
            return {"ok": False, "code": "AMBIGUOUS_FACE", "message": "Khuôn mặt chưa phân biệt rõ với hồ sơ khác. Hãy nhập MSSV để xác minh 1:1."}
        student = db.get_student(sid)
        in_sess = db.is_student_in_session(session_id, sid) if (student and hasattr(db, "is_student_in_session")) else None
        belongs = bool(
            student and (
                in_sess if isinstance(in_sess, bool)
                else (current_class_key in student["classes"] if isinstance(student.get("classes"), list)
                      else student.get("class_name", "").strip() == current_class_key)
            )
        )
        if not student or student.get("profile_status") != "active" or not belongs:
            return {"ok": False, "code": "PROFILE_PENDING", "message": "Không tìm thấy hồ sơ đã duyệt trong lớp này."}
        if db.has_checked_in(session_id, sid):
            return {"ok": True, "already_checked_in": True, "message": f"{student['full_name']} đã điểm danh buổi này rồi."}
    else:
        matched_frames = [r for r in frame_records if r["matched"]]

    consistency = len(matched_frames) / len(frame_records)
    mean_sim = sum(r["sim"] for r in frame_records) / len(frame_records)
    best_sim = max(r["sim"] for r in frame_records)

    if consistency < 0.6:
        return {
            "ok": False,
            "code": "MISMATCH",
            "similarity": round(mean_sim, 3),
            "matched_frames": f"{len(matched_frames)}/{len(frame_records)}",
            "elapsed_ms": elapsed_ms,
            "message": f"Khuôn mặt không khớp ổn định với {sid} ({len(matched_frames)}/{len(frame_records)} frame).",
        }

    ears = [r["ear"] for r in matched_frames if r["ear"] is not None]
    yaws = [r["yaw"] for r in matched_frames if r["yaw"] is not None]
    yaw_delta = (max(yaws) - min(yaws)) if len(yaws) >= 2 else 0.0
    blink_ok, blink_diag = verify_true_blink_sequence(ears)
    ear_delta = blink_diag["ear_delta"]

    if not blink_ok:
        return {
            "ok": False,
            "code": "LIVENESS_FAILED",
            "similarity": round(mean_sim, 3),
            "ear_delta": ear_delta,
            "yaw_delta": round(yaw_delta, 1),
            "elapsed_ms": elapsed_ms,
            "message": (
                f"Chưa phát hiện chớp mắt thật (EAR {blink_diag['ear_min']}->{blink_diag['ear_max']}, "
                f"cần nhắm rồi mở mắt rõ 1 lần; ảnh tĩnh sẽ bị từ chối)."
            ),
        }

    checkin_source = "mobile_1to1" if is_1to1_mode else "mobile_1toN"
    with state_lock:
        if not verify_mobile_request(session_id, payload.token):
            return {"ok": False, "code": "QR_EXPIRED", "message": "Buổi học đã thay đổi trong lúc xác minh."}
        late_limit = float(active_session.get("late_after_min", LATE_AFTER_MINUTES))
        elapsed_min = (time.time() - active_session["started_ts"]) / 60.0
        att_status = "Di muon" if elapsed_min > late_limit else "Co mat"
        db.mark_attendance(session_id, sid, best_sim, att_status, source=checkin_source)
    return {
        "ok": True,
        "already_checked_in": False,
        "student_id": sid,
        "status": att_status,
        "source": checkin_source,
        "similarity": round(mean_sim, 3),
        "matched_frames": f"{len(matched_frames)}/{len(frame_records)}",
        "ear_delta": round(ear_delta, 3),
        "yaw_delta": round(yaw_delta, 1),
        "elapsed_ms": elapsed_ms,
        "message": f"Điểm danh thành công: {student['full_name']} ({sid}) — {att_status}!",
    }


@app.post("/api/manual-request")
def create_manual_request(payload: ManualRequestPayload):
    if not verify_mobile_request(payload.session_id, payload.token):
        raise HTTPException(status_code=403, detail="QR đã hết hạn hoặc thuộc buổi học khác.")
    sid = payload.student_id.strip()
    student = db.get_student(sid)
    if student is None:
        return {"ok": False, "message": "MSSV chưa tồn tại trong danh sách đăng ký."}
    with state_lock:
        if not verify_mobile_request(payload.session_id, payload.token):
            raise HTTPException(status_code=403, detail="Buổi học đã thay đổi trong lúc gửi yêu cầu.")
        class_key = active_session.get("class_id") or active_session["class_name"]
        in_sess = db.is_student_in_session(payload.session_id, sid) if hasattr(db, "is_student_in_session") else None
        belongs = (
            in_sess if isinstance(in_sess, bool)
            else (class_key in student["classes"] if isinstance(student.get("classes"), list)
                  else student.get("class_name", "").strip() == class_key)
        )
        if not belongs:
            raise HTTPException(status_code=403, detail="MSSV không thuộc lớp đang mở.")
        session_id = payload.session_id
        if db.has_checked_in(session_id, sid):
            return {"ok": True, "message": "Bạn đã được điểm danh trước đó rồi."}
        req_id = db.create_manual_request(session_id, sid, payload.reason)
    return {"ok": True, "request_id": req_id, "message": "Đã gửi yêu cầu lên màn hình giảng viên chờ duyệt."}


@app.post("/api/manual-request/{request_id}/resolve", dependencies=[Depends(require_staff)])
def resolve_manual_request(request_id: int, payload: ResolveManualPayload):
    ok = db.resolve_manual_request(request_id, payload.approve, payload.note)
    if not ok:
        raise HTTPException(status_code=404, detail="Không tìm thấy yêu cầu đang chờ duyệt.")
    return {"ok": True}


# ----- Classroom Camera Sync -----
@app.get("/api/camera/state", dependencies=[Depends(require_camera)])
def get_camera_state():
    """Return only the session and attendance data needed by the local camera."""
    with state_lock:
        sess = dict(active_session)
    if not sess.get("is_open", True):
        raise HTTPException(status_code=409, detail="Buổi học đã đóng.")
    class_key = sess.get("class_id") or sess["class_name"]
    return {
        "session": sess,
        "attendance": db.get_session_attendance(sess["id"], class_key),
    }


@app.post("/api/camera/observation", dependencies=[Depends(require_camera)])
def push_camera_observation(payload: CameraObservationPayload):
    with state_lock:
        if not active_session.get("is_open", True):
            raise HTTPException(status_code=409, detail="Buổi học đã đóng.")
        if payload.session_id != active_session["id"]:
            raise HTTPException(status_code=409, detail="Buoi hoc da thay doi. Hay dong bo lai camera.")
        classroom_observation.update(
            {
                "updated_at": time.time(),
                "camera_online": True,
                "fps": round(payload.fps, 1),
                "processing_fps": round(payload.processing_fps or payload.fps, 1),
                "detection_fps": round(payload.detection_fps, 1),
                "head_confidence": round(payload.head_confidence, 3),
                "person_confidence": round(payload.person_confidence, 3),
                "cpu_usage_percent": round(payload.cpu_usage_percent, 1),
                "ram_usage_percent": round(payload.ram_usage_percent, 1),
                "app_memory_mb": round(payload.app_memory_mb, 1),
                "model_name": payload.model_name,
                "input_resolution": payload.input_resolution,
                "camera_index": payload.camera_index,
                "observed_count": payload.observed_count,
                "person_count": payload.person_count,
                "unknown_count": payload.unknown_count,
                "facing": payload.facing,
                "head_down": payload.head_down,
                "distracted": payload.distracted,
                "unknown_pose": payload.unknown_pose,
                "observed_students": payload.observed_students,
            }
        )
        if payload.presence_deltas and hasattr(db, "accumulate_session_presence"):
            db.accumulate_session_presence(int(active_session["id"]), payload.presence_deltas)
    return {"ok": True}


@app.post("/api/camera/event", dependencies=[Depends(require_camera)])
def push_camera_event(payload: CameraEventPayload):
    with state_lock:
        if not active_session.get("is_open", True):
            raise HTTPException(status_code=409, detail="Buổi học đã đóng.")
        session_id = active_session["id"]
        if payload.session_id != session_id:
            raise HTTPException(status_code=409, detail="Su kien thuoc buoi hoc cu.")
        class_key = active_session.get("class_id") or active_session["class_name"]
        clean_sid = payload.student_id.strip() if payload.student_id and payload.student_id.strip() else None
        if clean_sid is None:
            # Không đưa Unknown thành danh sách vi phạm của sinh viên
            return {"ok": True, "ignored_unknown": True}
        student = db.get_student(clean_sid)
        in_sess = db.is_student_in_session(session_id, clean_sid) if (student and hasattr(db, "is_student_in_session")) else None
        belongs = bool(
            student and (
                in_sess if isinstance(in_sess, bool)
                else (class_key in student["classes"] if isinstance(student.get("classes"), list)
                      else student.get("class_name", "").strip() == class_key)
            )
        )
        if student is None or not belongs:
            raise HTTPException(status_code=409, detail="Sinh vien khong thuoc lop dang mo.")
        db.log_behavior_event(
            session_id=session_id,
            event_type=payload.event_type,
            duration_sec=payload.duration_sec,
            student_id=clean_sid,
            track_id=payload.track_id,
            event_id=payload.event_id,
        )
    return {"ok": True}


@app.post("/api/camera/checkin", dependencies=[Depends(require_camera)])
def push_camera_checkin(payload: CameraCheckinPayload):
    """Điểm danh từ camera toàn lớp (Backend vẫn là nơi ghi duy nhất vào SQLite WAL)."""
    sid = payload.student_id.strip()
    student = db.get_student(sid)
    if student is None or student.get("profile_status") != "active":
        return {"ok": False, "code": "INVALID_STUDENT"}
    with state_lock:
        session_id = active_session["id"]
        if not active_session.get("is_open", True):
            raise HTTPException(status_code=409, detail="Buổi học đã đóng.")
        if payload.session_id != session_id:
            raise HTTPException(status_code=409, detail="Buoi hoc da thay doi.")
        class_key = active_session.get("class_id") or active_session["class_name"]
        in_sess = db.is_student_in_session(session_id, sid) if hasattr(db, "is_student_in_session") else None
        belongs = (
            in_sess if isinstance(in_sess, bool)
            else (class_key in student["classes"] if isinstance(student.get("classes"), list)
                  else student.get("class_name", "").strip() == class_key)
        )
        if not belongs:
            return {"ok": False, "code": "WRONG_CLASS"}
        late_limit = float(active_session.get("late_after_min", LATE_AFTER_MINUTES))
        elapsed_min = (time.time() - active_session["started_ts"]) / 60.0
        if db.has_checked_in(session_id, sid):
            return {"ok": True, "already_checked_in": True}
        att_status = "Di muon" if elapsed_min > late_limit else "Co mat"
        is_new = db.mark_attendance(session_id, sid, payload.similarity, att_status, source="classroom_cam")
    return {"ok": True, "is_new": is_new, "status": att_status}


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("SMART_ROOM_PORT", "8080"))
    print(f"[SMART ROOM SERVER] Dashboard: http://localhost:{port}/dashboard")
    print(f"[SMART ROOM SERVER] Check-in:  http://localhost:{port}/checkin")
    print(f"[SMART ROOM SERVER] Dashboard login: teacher / {ADMIN_TOKEN}")
    uvicorn.run(app, host="127.0.0.1", port=port)
