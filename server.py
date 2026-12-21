"""SMART ROOM Backend Server (FastAPI + SQLite WAL Single-Writer).

Các nâng cấp theo góp ý kỹ thuật:
- Địa chỉ HTTPS chính thức (PUBLIC_BASE_URL) cấu hình cố định cho QR (không dùng nhầm localhost)
- Endpoint chẩn đoán (/api/health) cho điện thoại kiểm tra kết nối trước khi bật camera
- Đăng ký khuôn mặt yêu cầu đủ >= 3 mẫu đạt chuẩn (đúng 1 mặt, đủ nét), lưu ảnh preview 112x112
  và hỗ trợ giảng viên duyệt hồ sơ (pending -> active) hoặc xóa ngay trên Dashboard
- Xác minh chuỗi ảnh 1:1 kiểm tra nhất quán TỪNG FRAME (valid_frames -> matched_ratio >= 60%
  -> diễn biến EAR/Yaw trên chính các frame hợp lệ) và trả về mã chẩn đoán + thời gian xử lý
"""

import base64
from datetime import datetime
import hashlib
import hmac
import io
import os
import secrets
import threading
import time
from pathlib import Path
from typing import List, Literal, Optional
from urllib.parse import urlsplit

import cv2
import numpy as np
import qrcode
import qrcode.image.svg
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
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
from vision.liveness import detect_phone_screen_bezel, verify_checkin_liveness
from vision.enrollment import STEPS, face_position, matches_step
from vision.preprocess import ImagePreprocessor
from vision.profile_files import delete_profile_files, profile_paths, rename_profile_files

WEB_DIR = BASE_DIR / "web"
FACES_PREVIEW_DIR = Path(os.environ.get('SMART_ROOM_FACES_DIR', OUTPUTS_DIR / 'faces'))
FACES_PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

QR_SECRET = (os.environ.get("SMART_ROOM_QR_SECRET") or secrets.token_hex(32)).encode("utf-8")
QR_ROTATE_SECONDS = 5 * 60
QR_TOKEN_HEX_LENGTH = 32  # 128-bit truncated HMAC; every phone request schema accepts this length.

COMMON_API_TOKEN = os.environ.get("SMART_ROOM_API_TOKEN", "")
ADMIN_TOKEN = os.environ.get("SMART_ROOM_ADMIN_TOKEN") or COMMON_API_TOKEN or secrets.token_urlsafe(32)
CAMERA_TOKEN = os.environ.get("SMART_ROOM_CAMERA_TOKEN") or COMMON_API_TOKEN or secrets.token_urlsafe(32)
TEACHER_PASSWORD = os.environ.get("SMART_ROOM_TEACHER_PASSWORD") or ADMIN_TOKEN
SESSION_SIGNING_SECRET = (os.environ.get("SMART_ROOM_SESSION_SECRET") or ADMIN_TOKEN).encode("utf-8")
STAFF_COOKIE_NAME = "smart_room_staff"
STAFF_SESSION_SECONDS = 8 * 60 * 60
staff_auth = HTTPBasic(auto_error=False)
camera_auth = HTTPBearer(auto_error=False)

app = FastAPI(title="SMART ROOM API", version="1.1")
app.mount("/web/icons", StaticFiles(directory=WEB_DIR / "icons"), name="dashboard-icons")


def _session_started_ts(value: str) -> float:
    """Recover the persisted local session start instead of resetting lateness on restart."""
    try:
        return datetime.strptime(value, "%Y-%m-%d %H:%M:%S").timestamp()
    except (TypeError, ValueError, OverflowError):
        return time.time()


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

# Địa chỉ HTTPS công khai dùng để sinh QR (tránh QR bị trỏ vào localhost)
public_config = {
    "public_base_url": os.environ.get("SMART_ROOM_PUBLIC_URL", "").strip().rstrip("/"),
}

open_sess = db.get_latest_open_session()
if open_sess is None:
    last_sess = db.get_latest_session()
    if last_sess is None:
        sid_init, started_init = db.create_session(DEFAULT_CLASS_NAME)
        active_session = {
            "id": sid_init,
            "class_name": DEFAULT_CLASS_NAME,
            "started_at": started_init.strftime("%Y-%m-%d %H:%M:%S"),
            "started_ts": _session_started_ts(started_init.strftime('%Y-%m-%d %H:%M:%S')),
            "is_open": True,
        }
    else:
        active_session = {
            "id": int(last_sess["id"]),
            "class_name": last_sess["class_name"],
            "started_at": last_sess["started_at"],
            "started_ts": _session_started_ts(last_sess["started_at"]),
            "is_open": False,
        }
else:
    active_session = {
        "id": int(open_sess["id"]),
        "class_name": open_sess["class_name"],
        "started_at": open_sess["started_at"],
        "started_ts": _session_started_ts(open_sess["started_at"]),
        "is_open": True,
    }

active_session.update({k: db.get_session(active_session['id'])[k] for k in ('class_id', 'room', 'roster_origin')})

classroom_observation = {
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


def _authenticate_staff(username: str, password: str) -> Optional[dict]:
    if username == "teacher" and secrets.compare_digest(password.encode("utf-8"), TEACHER_PASSWORD.encode("utf-8")):
        return {"username": username, "role": "teacher"}
    return None


def _encode_staff_session(identity: dict) -> str:
    expires = int(time.time()) + STAFF_SESSION_SECONDS
    payload = base64.urlsafe_b64encode(f"{identity['username']}|{expires}".encode()).rstrip(b"=").decode()
    signature = hmac.new(SESSION_SIGNING_SECRET, payload.encode(), hashlib.sha256).hexdigest()
    return f"{payload}.{signature}"


def _decode_staff_session(value: Optional[str]) -> Optional[dict]:
    if not value or "." not in value:
        return None
    payload, signature = value.rsplit(".", 1)
    expected = hmac.new(SESSION_SIGNING_SECRET, payload.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(signature, expected):
        return None
    try:
        padded = payload + "=" * (-len(payload) % 4)
        username, expires_text = base64.urlsafe_b64decode(padded).decode().split("|", 1)
        if int(expires_text) < int(time.time()):
            return None
    except (ValueError, UnicodeDecodeError):
        return None
    # Passwords are intentionally not available from the signed cookie. Resolve
    # the current role from the configured account names instead.
    if username == "teacher":
        return {"username": username, "role": "teacher"}
    return None


def require_staff(
    request: Request,
    credentials: Optional[HTTPBasicCredentials] = Depends(staff_auth),
) -> dict:
    identity = _decode_staff_session(request.cookies.get(STAFF_COOKIE_NAME))
    if identity:
        return identity
    if credentials is not None:
        identity = _authenticate_staff(credentials.username, credentials.password)
        if identity:
            return identity
        raise HTTPException(
            status_code=401,
            detail="Tên đăng nhập hoặc mật khẩu không đúng.",
            headers={"WWW-Authenticate": "Basic realm=SmartRoom"},
        )
    raise HTTPException(status_code=401, detail="Cần đăng nhập SMART ROOM.")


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


def _save_face_preview(student_id: str, aligned_bgr: np.ndarray) -> None:
    safe_id = "".join(c for c in student_id if c.isalnum() or c in "-_")
    if not safe_id:
        return
    dst = FACES_PREVIEW_DIR / f"{safe_id}.jpg"
    ok, buf = cv2.imencode(".jpg", aligned_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if ok:
        dst.write_bytes(buf.tobytes())


def _save_face_enrollment_samples(student_id: str, samples) -> int:
    """Save only five aligned 112px face crops under ignored local outputs."""
    safe_id = "".join(c for c in student_id if c.isalnum() or c in "-_")
    if not safe_id:
        return 0
    directory = FACES_PREVIEW_DIR / safe_id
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


class LoginPayload(BaseModel):
    username: str = Field(min_length=1, max_length=32)
    password: str = Field(min_length=1, max_length=256)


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


class CreateStudentPayload(BaseModel):
    student_id: str = Field(min_length=1, max_length=64)
    full_name: str = Field(min_length=1, max_length=120)


class UpdateStudentPayload(BaseModel):
    student_id: str = Field(min_length=1, max_length=64)
    full_name: str = Field(min_length=1, max_length=120)
    profile_status: Optional[Literal["active", "pending"]] = None


class ManualRequestPayload(BaseModel):
    student_id: str = Field(min_length=1, max_length=64)
    session_id: int
    token: str = Field(min_length=16, max_length=128)
    reason: str = Field(default="Không xác minh được khuôn mặt sau 3 lần thử", max_length=300)


class ResolveManualPayload(BaseModel):
    approve: bool
    note: str = "Giảng viên duyệt thủ công"


class NewSessionPayload(BaseModel):
    class_name: str = Field(default=DEFAULT_CLASS_NAME, min_length=1, max_length=80)
    room: str = Field(default='', max_length=80)


class ClassPayload(BaseModel):
    name: str = Field(min_length=1, max_length=80)


class MemberPayload(BaseModel):
    student_id: str = Field(min_length=1, max_length=64)
    session_id: Optional[int] = None


class AbsencePayload(BaseModel):
    excused: bool
    reason: str = Field(default='', max_length=500)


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
    distracted: int = Field(default=0, ge=0, le=1000)
    unknown_pose: int = Field(default=0, ge=0, le=1000)
    observed_students: List[dict] = Field(default_factory=list, max_length=200)


class CameraCheckinPayload(BaseModel):
    session_id: int
    student_id: str = Field(min_length=1, max_length=64)
    similarity: float = Field(ge=0.0, le=1.0)


class CameraEventPayload(BaseModel):
    session_id: int
    event_id: str = Field(min_length=8, max_length=64)
    student_id: str = Field(min_length=1, max_length=64)
    track_id: int = Field(default=0, ge=0)
    event_type: str = Field(min_length=1, max_length=120)
    duration_sec: float = Field(ge=0.0, le=86400.0, allow_inf_nan=False)
    started_at: float = Field(gt=0, allow_inf_nan=False)
    ended_at: float = Field(gt=0, allow_inf_nan=False)
    end_reason: str = Field(default='returned', max_length=80)


# ----- Web Pages -----
@app.get("/", response_class=HTMLResponse)
def root_page():
    return RedirectResponse("/dashboard", status_code=303)


@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    if _decode_staff_session(request.cookies.get(STAFF_COOKIE_NAME)):
        return RedirectResponse("/dashboard", status_code=303)
    return FileResponse(WEB_DIR / "login.html")


@app.post("/api/login")
def login_staff(payload: LoginPayload, request: Request, response: Response):
    identity = _authenticate_staff(payload.username.strip(), payload.password)
    if identity is None:
        raise HTTPException(status_code=401, detail="Tên đăng nhập hoặc mật khẩu không đúng.")
    forwarded_proto = request.headers.get("x-forwarded-proto", "").split(",", 1)[0].strip().lower()
    cf_visitor = request.headers.get("cf-visitor", "").lower()
    secure_cookie = request.url.scheme == "https" or forwarded_proto == "https" or '"scheme":"https"' in cf_visitor
    response.set_cookie(
        STAFF_COOKIE_NAME,
        _encode_staff_session(identity),
        max_age=STAFF_SESSION_SECONDS,
        httponly=True,
        secure=secure_cookie,
        samesite="lax",
        path="/",
    )
    return {"ok": True, "username": identity["username"], "role": identity["role"]}


@app.post("/api/logout")
def logout_staff(response: Response):
    response.delete_cookie(STAFF_COOKIE_NAME, path="/", httponly=True, samesite="lax")
    return {"ok": True}


@app.get("/api/auth/me")
def current_staff(identity: dict = Depends(require_staff)):
    return identity


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard_page(request: Request):
    try:
        require_staff(request, None)
    except HTTPException:
        return RedirectResponse("/login", status_code=303)
    return FileResponse(WEB_DIR / "dashboard.html")


@app.get("/checkin", response_class=HTMLResponse)
def checkin_page():
    return FileResponse(WEB_DIR / "checkin.html")


@app.get("/api/health")
def health_check():
    with state_lock:
        sid = active_session["id"]
        cname = active_session["class_name"]
        is_open = bool(active_session.get("is_open", True))
    return {"ok": True, "session_id": sid, "class_name": cname, "session_open": is_open,
            "server_time": time.time()}


@app.get("/api/faces/{student_id}.jpg", dependencies=[Depends(require_staff)])
def get_face_preview(student_id: str):
    safe_id = "".join(c for c in student_id if c.isalnum() or c in "-_")
    path = FACES_PREVIEW_DIR / f"{safe_id}.jpg"
    if not path.is_file():
        path = FACES_PREVIEW_DIR / safe_id / "pose_1.jpg"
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


@app.post("/api/session/open", dependencies=[Depends(require_staff)])
def open_new_session(payload: NewSessionPayload):
    if not payload.class_name.strip():
        raise HTTPException(400, 'Tên lớp không được trống.')
    with state_lock:
        if active_session.get("is_open", True):
            old_id = active_session["id"]
            db.finish_session(old_id, classroom_observation["observed_count"], 0.0)
        new_id, started = db.create_session(payload.class_name, payload.room)
        active_session.update(
            {
                "id": new_id,
                "class_name": payload.class_name.strip(),
                "class_id": db.get_session(new_id)['class_id'],
                "room": payload.room.strip(),
                "roster_origin": "snapshot",
                "started_at": started.strftime("%Y-%m-%d %H:%M:%S"),
                "started_ts": _session_started_ts(started.strftime('%Y-%m-%d %H:%M:%S')),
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
    return {"ok": True, "session": active_session}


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


@app.get("/api/dashboard", dependencies=[Depends(require_staff)])
def get_dashboard_data(request: Request):
    with state_lock:
        sess = dict(active_session)
        obs = dict(classroom_observation)
        pub_url = public_config["public_base_url"]
        if obs["updated_at"] is not None:
            obs["camera_online"] = (time.time() - obs["updated_at"]) <= 6.0

    is_open = bool(sess.get("is_open", True))
    token = _make_qr_token(sess["id"]) if is_open else ""
    origin = _resolve_qr_origin(request)
    checkin_url = f"{origin}/checkin?session={sess['id']}&token={token}" if is_open else ""
    qr_is_localhost = ("localhost" in origin.lower()) or ("127.0.0.1" in origin)

    attendance = db.get_session_attendance(sess["id"], sess["class_name"])
    students = db.list_students(sess["class_name"])
    for st in students:
        safe_id = "".join(c for c in st["student_id"] if c.isalnum() or c in "-_")
        st["has_preview"] = ((FACES_PREVIEW_DIR / f"{safe_id}.jpg").is_file()
                             or (FACES_PREVIEW_DIR / safe_id / "pose_1.jpg").is_file())

    manual_reqs = db.list_manual_requests(sess["id"], sess["class_name"])
    events = db.get_behavior_events(sess["id"], limit=25, class_name=sess["class_name"])
    active_students = [s for s in students if s.get("profile_status") == "active"]

    return {
        "session": sess,
        "public_base_url": pub_url,
        "checkin_url": checkin_url,
        "qr_is_localhost": qr_is_localhost,
        "qr_token": token,
        "total_registered": len(db.get_session_roster(sess['id'])),
        "students": students,
        "checked_in_count": len(attendance),
        "attendance": db.get_session_roster(sess['id']),
        "classes": db.list_classes(),
        "sessions": db.list_sessions(),
        "manual_requests": manual_reqs,
        "behavior_events": events,
        "classroom": obs,
        "deletion_jobs": db.list_deletion_jobs(),
    }


@app.post("/api/students/{student_id}/approve", dependencies=[Depends(require_staff)])
def approve_student(student_id: str, payload: ApproveStudentPayload):
    new_status = "active" if payload.approve else "pending"
    if payload.approve and db.get_student_embedding_count(student_id) == 0:
        raise HTTPException(status_code=400, detail="Chưa có mẫu khuôn mặt để duyệt hồ sơ.")
    if not db.set_profile_status(student_id, new_status):
        raise HTTPException(status_code=404, detail="Không tìm thấy sinh viên.")
    return {"ok": True, "student_id": student_id, "profile_status": new_status}


@app.post("/api/students", dependencies=[Depends(require_staff)])
def create_student(payload: CreateStudentPayload):
    sid, name = payload.student_id.strip(), " ".join(payload.full_name.split())
    if not sid or not name:
        raise HTTPException(status_code=400, detail="MSSV và họ tên không được để trống.")
    try:
        profile_paths(FACES_PREVIEW_DIR, sid)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    with state_lock:
        if db.get_student(sid) is not None:
            raise HTTPException(status_code=409, detail="MSSV đã có hồ sơ.")
        db.upsert_student(sid, name, active_session["class_name"], profile_status="pending")
        if active_session['is_open']:
            db.add_class_member(active_session['class_id'], sid, active_session['id'])
    return {"ok": True, "student_id": sid, "full_name": name, "profile_status": "pending",
            "message": "Đã tạo hồ sơ chờ duyệt. Sinh viên cần đăng ký khuôn mặt bằng QR."}


@app.put("/api/students/{student_id}", dependencies=[Depends(require_staff)])
def update_student(student_id: str, payload: UpdateStudentPayload):
    new_sid = payload.student_id.strip()
    name = payload.full_name.strip()
    if not name or not new_sid:
        raise HTTPException(status_code=400, detail="MSSV và họ tên không được để trống.")
    try:
        profile_paths(FACES_PREVIEW_DIR, student_id)
        profile_paths(FACES_PREVIEW_DIR, new_sid)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if payload.profile_status == "active" and db.get_student_embedding_count(student_id) == 0:
        raise HTTPException(status_code=400, detail="Chưa có mẫu khuôn mặt để duyệt hồ sơ.")
    with state_lock:
        if db.get_student(student_id) is None:
            raise HTTPException(404, 'Không tìm thấy sinh viên.')
        if new_sid != student_id and db.get_student(new_sid) is not None:
            raise HTTPException(409, 'MSSV mới đã thuộc về một hồ sơ khác.')
        moved = False
        try:
            if new_sid != student_id:
                rename_profile_files(FACES_PREVIEW_DIR, student_id, new_sid)
                moved = True
            updated = db.update_student_profile(student_id, new_sid, name, payload.profile_status)
        except (ValueError, OSError) as exc:
            if moved:
                rename_profile_files(FACES_PREVIEW_DIR, new_sid, student_id)
            raise HTTPException(409, str(exc)) from exc
        except Exception:
            if moved:
                rename_profile_files(FACES_PREVIEW_DIR, new_sid, student_id)
            raise
        if not updated:
            if moved:
                rename_profile_files(FACES_PREVIEW_DIR, new_sid, student_id)
            raise HTTPException(404, 'Không tìm thấy sinh viên.')
    final_profile = db.get_student(new_sid)
    return {"ok": True, "student_id": new_sid, "full_name": name,
            "profile_status": final_profile["profile_status"] if final_profile else "pending"}


@app.delete("/api/students/{student_id}", dependencies=[Depends(require_staff)])
def delete_student(student_id: str):
    if db.get_student(student_id) is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy sinh viên.")
    # Persist a job before touching files. It stays visible and retryable on error.
    with state_lock:
        with db._connect() as conn:
            conn.execute('INSERT OR IGNORE INTO deletion_jobs VALUES(?,datetime(\'now\'))', (student_id,))
        try:
            delete_profile_files(FACES_PREVIEW_DIR, student_id)
        except (OSError, ValueError) as exc:
            raise HTTPException(409, f'Chưa xóa hết ảnh; hồ sơ chưa bị xóa. Có thể thử DELETE lại: {exc}') from exc
        db.delete_student(student_id)
        with db._connect() as conn:
            conn.execute('DELETE FROM deletion_jobs WHERE student_id=?', (student_id,))
    return {"ok": True, "history_retained": True}


@app.get("/api/export", dependencies=[Depends(require_staff)])
def export_csv():
    with state_lock:
        sid = active_session["id"]
        cname = active_session["class_name"]
    path = db.export_session_csv(sid, cname, localized=True)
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


# ----- Preflight, Controlled Enroll & Per-Frame Consistent 1:1 Check-in -----
@app.get('/api/classes', dependencies=[Depends(require_staff)])
def list_classes():
    return db.list_classes()


@app.post('/api/classes', dependencies=[Depends(require_staff)])
def create_class(payload: ClassPayload):
    try:
        return {'ok': True, 'class_id': db.ensure_class(payload.name)}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get('/api/classes/{class_id}/members', dependencies=[Depends(require_staff)])
def class_members(class_id: int):
    classes = {c['id']:c['name'] for c in db.list_classes()}
    if class_id not in classes:
        raise HTTPException(404, 'Không tìm thấy lớp.')
    return db.list_students(classes[class_id])


@app.post('/api/classes/{class_id}/members', dependencies=[Depends(require_staff)])
def add_member(class_id: int, payload: MemberPayload):
    try:
        with state_lock:
            db.add_class_member(class_id, payload.student_id.strip(), payload.session_id)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {'ok': True}


@app.delete('/api/classes/{class_id}/members/{student_id}', dependencies=[Depends(require_staff)])
def remove_member(class_id: int, student_id: str):
    db.remove_class_member(class_id, student_id)
    return {'ok': True, 'session_rosters_unchanged': True}


@app.get('/api/sessions', dependencies=[Depends(require_staff)])
def list_sessions():
    return db.list_sessions()


@app.get('/api/sessions/{session_id}/roster', dependencies=[Depends(require_staff)])
def session_roster(session_id: int):
    if not db.get_session(session_id):
        raise HTTPException(404, 'Không tìm thấy buổi học.')
    return db.get_session_roster(session_id)


@app.put('/api/sessions/{session_id}/absence/{student_id}', dependencies=[Depends(require_staff)])
def set_absence(session_id: int, student_id: str, payload: AbsencePayload):
    try:
        with state_lock:
            db.excuse_absence(session_id, student_id, payload.excused, payload.reason)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {'ok': True}


@app.get('/api/sessions/{session_id}/export', dependencies=[Depends(require_staff)])
def export_historical_session(session_id: int):
    se = db.get_session(session_id)
    if not se:
        raise HTTPException(404, 'Không tìm thấy buổi học.')
    path = db.export_session_csv(session_id, se['class_name'], localized=True)
    if path is None:
        raise HTTPException(500, 'Không xuất được CSV.')
    return FileResponse(str(path), filename=path.name, media_type='text/csv')


@app.post("/api/checkin/preflight")
def checkin_preflight(payload: PreflightRequest):
    sid = payload.student_id.strip()
    if not sid:
        return {"ok": False, "code": "EMPTY_ID", "message": "Vui lòng nhập MSSV."}

    if not verify_mobile_request(payload.session_id, payload.token):
        return {"ok": False, "code": "QR_EXPIRED", "message": "Mã QR đã hết hạn (5 phút). Vui lòng quét lại mã trên bảng."}

    session_id = payload.session_id

    student = db.get_student(sid) if sid else None
    if sid and student is None:
        return {
            "ok": False,
            "code": "NOT_REGISTERED",
            "message": f"MSSV {sid} chưa đăng ký khuôn mặt. Hãy chuyển sang tab Đăng ký.",
        }

    if student is not None and student.get("profile_status") != "active":
        return {
            "ok": False,
            "code": "PROFILE_PENDING",
            "message": f"Hồ sơ {sid} đang chờ giảng viên duyệt trên Dashboard.",
        }

    with state_lock:
        if payload.session_id != active_session["id"]:
            return {"ok": False, "code": "QR_EXPIRED", "message": "Buổi học đã thay đổi. Vui lòng quét QR mới."}
        session_class = active_session["class_name"]
    if not db.is_session_member(session_id, sid):
        return {"ok": False, "code": "WRONG_CLASS", "message": "MSSV không thuộc lớp đang mở."}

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


def _is_enrollment_placeholder(student_id: str, full_name: str) -> bool:
    student = db.get_student(student_id)
    if not student or student.get("profile_status") != "pending":
        return False
    if db.get_student_embedding_count(student_id) != 0:
        return False
    return " ".join(student.get("full_name", "").split()).casefold() == " ".join(full_name.split()).casefold()


@app.post("/api/enroll")
def enroll_student(payload: EnrollRequest):
    t0 = time.monotonic()
    sid = payload.student_id.strip()
    name = payload.full_name.strip()
    if not sid or not name:
        raise HTTPException(status_code=400, detail="Thiếu MSSV hoặc Họ tên.")
    try:
        profile_paths(FACES_PREVIEW_DIR, sid)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if not verify_mobile_request(payload.session_id, payload.token):
        raise HTTPException(status_code=403, detail="QR đã hết hạn hoặc thuộc buổi học khác.")
    existing_student = db.get_student(sid)
    can_complete_placeholder = existing_student is not None and _is_enrollment_placeholder(sid, name)
    if existing_student is not None and not can_complete_placeholder:
        raise HTTPException(status_code=409, detail="MSSV đã có hồ sơ; liên hệ giảng viên để cập nhật.")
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
        existing_student = db.get_student(sid)
        if existing_student is not None and not _is_enrollment_placeholder(sid, name):
            raise HTTPException(status_code=409, detail="MSSV vừa được đăng ký; hồ sơ không bị ghi đè.")
        duplicate = _find_registered_face(chosen[0][2])
        if duplicate is not None:
            raise HTTPException(
                status_code=409,
                detail=f"Khuôn mặt này vừa được đăng ký ({duplicate['student_id']}); hồ sơ không bị ghi đè.",
            )
        class_name = active_session["class_name"]
        db.upsert_student(sid, name, class_name, profile_status=status)
        db.add_class_member(active_session['class_id'], sid, active_session['id'])
        for sharp, _, emb in chosen:
            db.add_embedding(sid, emb, sharp)
        _save_face_enrollment_samples(sid, chosen)
        # Step zero is the explicitly validated frontal sample used by the dashboard.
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
    with state_lock:
        current_session_id = int(active_session["id"])
        current_class_name = active_session["class_name"]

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
    if student is not None and not db.is_session_member(session_id, sid):
        return {"ok": False, "code": "WRONG_CLASS", "message": "MSSV không thuộc lớp đang mở."}
    if sid and db.has_checked_in(session_id, sid):
        return {
            "ok": True,
            "already_checked_in": True,
            "message": f"{student['full_name']} đã điểm danh buổi này rồi.",
        }
    if len(payload.frames) < 3:
        return {"ok": False, "code": "TOO_FEW_FRAMES", "message": "Cần tối thiểu 3 khung hình liên tiếp."}

    gallery = db.load_gallery(only_active=True, session_id=session_id)

    # Kiểm tra từng frame độc lập rồi xét tính nhất quán trên chính tập frame hợp lệ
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
                candidate_sid, candidate_name, sim = face_engine.match_embedding(
                    emb, gallery
                )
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

    # 1. Tính nhất quán danh tính trên chính các frame hợp lệ (yêu cầu >= 60% frame khớp)
    if not sid:
        votes = {}
        for record in frame_records:
            if record["matched"]:
                votes.setdefault(record["sid"], []).append(record)
        sid, matched_frames = max(votes.items(), key=lambda item: len(item[1]), default=(None, []))
        if not sid or len(matched_frames) / len(frame_records) < 0.6:
            return {"ok": False, "code": "MISMATCH", "matched_frames": f"{len(matched_frames)}/{len(frame_records)}",
                    "message": "Chưa nhận diện ổn định. Đưa một khuôn mặt vào khung hình rồi thử lại."}
        second = sorted((len(rows) for key, rows in votes.items() if key != sid), reverse=True)
        if second and len(matched_frames) - second[0] < 2:
            return {"ok": False, "code": "AMBIGUOUS_FACE", "message": "Khuôn mặt chưa phân biệt rõ với hồ sơ khác. Hãy thử riêng từng người."}
        student = db.get_student(sid)
        if not student or student.get("profile_status") != "active" or not db.is_session_member(session_id, sid):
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
            "message": f"Khuôn mặt không khớp ổn định với {sid} ({len(matched_frames)}/{len(frame_records)} frame, sim={mean_sim:.2f}).",
        }

    # 2. Kiểm tra đường cong CHỚP MẮT THẬT (bỏ hoàn toàn nhánh nghiêng đầu 2D dễ bị lừa bằng ảnh ĐT)
    ears = [r["ear"] for r in matched_frames if r["ear"] is not None]
    yaws = [r["yaw"] for r in matched_frames if r["yaw"] is not None]
    yaw_delta = (max(yaws) - min(yaws)) if len(yaws) >= 2 else 0.0
    live_ok, blink_diag = verify_checkin_liveness(ears, yaws)
    ear_delta = blink_diag["ear_delta"]

    if not live_ok:
        if not blink_diag.get("head_turn_ok"):
            liveness_message = "Hãy chớp mắt tự nhiên, quay đầu nhẹ sang một bên rồi nhìn lại giữa khung."
        else:
            liveness_message = (
                f"Chưa phát hiện chớp mắt thật (EAR {blink_diag['ear_min']}->{blink_diag['ear_max']}, "
                "cần nhắm rồi mở mắt rõ 1 lần)."
            )
        return {
            "ok": False,
            "code": "LIVENESS_FAILED",
            "similarity": round(mean_sim, 3),
            "ear_delta": ear_delta,
            "yaw_delta": round(yaw_delta, 1),
            "elapsed_ms": elapsed_ms,
            "message": (
                liveness_message
            ),
        }

    with state_lock:
        if not verify_mobile_request(session_id, payload.token):
            return {"ok": False, "code": "QR_EXPIRED", "message": "Buổi học đã thay đổi trong lúc xác minh."}
        elapsed_min = (time.time() - active_session["started_ts"]) / 60.0
        att_status = "Di muon" if elapsed_min > LATE_AFTER_MINUTES else "Co mat"
        try:
            is_new = db.mark_attendance(session_id, sid, best_sim, att_status, source="mobile_1to1")
        except ValueError:
            return {'ok':False,'code':'PROFILE_CHANGED','message':'Hồ sơ hoặc quyền điểm danh đã thay đổi. Hãy liên hệ giảng viên.'}
    return {
        "ok": True,
        "already_checked_in": not is_new,
        "status": att_status,
        "similarity": round(mean_sim, 3),
        "matched_frames": f"{len(matched_frames)}/{len(frame_records)}",
        "ear_delta": round(ear_delta, 3),
        "yaw_delta": round(yaw_delta, 1),
        "elapsed_ms": elapsed_ms,
        "message": f"Điểm danh thành công: {student['full_name']} ({sid}) — {'Đi muộn' if att_status == 'Di muon' else 'Có mặt'}!",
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
        if not db.is_session_member(payload.session_id, sid):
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
    return {
        "session": sess,
        "attendance": db.get_session_attendance(sess["id"], sess["class_name"]),
    }


@app.post("/api/camera/observation", dependencies=[Depends(require_camera)])
def push_camera_observation(payload: CameraObservationPayload):
    with state_lock:
        if not active_session.get("is_open", True):
            raise HTTPException(status_code=409, detail="Buổi học đã đóng.")
        if payload.session_id != active_session["id"]:
            raise HTTPException(status_code=409, detail="Buổi học đã thay đổi. Hãy đồng bộ lại camera.")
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
                "distracted": payload.distracted,
                "unknown_pose": payload.unknown_pose,
                "observed_students": payload.observed_students,
            }
        )
    return {"ok": True}


@app.post("/api/camera/event", dependencies=[Depends(require_camera)])
def push_camera_event(payload: CameraEventPayload):
    with state_lock:
        session_id = payload.session_id
        se = db.get_session(session_id)
        if not se:
            raise HTTPException(409, 'Không tìm thấy buổi học của sự kiện.')
        start = _session_started_ts(se['started_at'])
        end = _session_started_ts(se['ended_at']) if se['ended_at'] else time.time()
        if not (start <= payload.started_at <= payload.ended_at <= end + (0 if se['ended_at'] else 1)):
            raise HTTPException(409, 'Khoảng thời gian sự kiện nằm ngoài buổi học.')
        if payload.duration_sec > payload.ended_at-payload.started_at+.01:
            raise HTTPException(409, 'Thời lượng quan sát vượt khoảng thời gian sự kiện.')
        student = db.get_student(payload.student_id)
        if not student or student['profile_status'] != 'active' or not db.is_session_member(session_id,payload.student_id):
            raise HTTPException(409, 'Danh tính chưa được duyệt hoặc không thuộc buổi học.')
        db.log_behavior_event(
            session_id=session_id,
            event_type=payload.event_type,
            duration_sec=payload.duration_sec,
            student_id=payload.student_id,
            track_id=payload.track_id,
            event_id=payload.event_id,
            started_at=payload.started_at,
            ended_at=payload.ended_at,
            end_reason=payload.end_reason,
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
            raise HTTPException(status_code=409, detail="Buổi học đã thay đổi.")
        if not db.is_session_member(payload.session_id, sid):
            return {"ok": False, "code": "WRONG_CLASS"}
        elapsed_min = (time.time() - active_session["started_ts"]) / 60.0
        if db.has_checked_in(session_id, sid):
            return {"ok": True, "already_checked_in": True}
        att_status = "Di muon" if elapsed_min > LATE_AFTER_MINUTES else "Co mat"
        try:
            is_new = db.mark_attendance(session_id, sid, payload.similarity, att_status, source="classroom_cam")
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
    return {"ok": True, "is_new": is_new, "status": att_status}


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("SMART_ROOM_PORT", "8080"))
    print(f"[SMART ROOM SERVER] Dashboard: http://localhost:{port}/dashboard")
    print(f"[SMART ROOM SERVER] Check-in:  http://localhost:{port}/checkin")
    if not os.environ.get("SMART_ROOM_ADMIN_TOKEN") and not COMMON_API_TOKEN:
        if os.environ.get("SMART_ROOM_TEACHER_PASSWORD"):
            print("[SMART ROOM SERVER] Teacher login password is configured by SMART_ROOM_TEACHER_PASSWORD.")
        else:
            print(f"[SMART ROOM SERVER] Temporary teacher login password: {ADMIN_TOKEN}")
    if not os.environ.get("SMART_ROOM_CAMERA_TOKEN") and not COMMON_API_TOKEN:
        print(f"[SMART ROOM SERVER] Camera token for SMART_ROOM_CAMERA_TOKEN: {CAMERA_TOKEN}")
    uvicorn.run(app, host="127.0.0.1", port=port)
