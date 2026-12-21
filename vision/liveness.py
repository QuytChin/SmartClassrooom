"""Module chống giả mạo khuôn mặt (PAD / Anti-Spoofing) kết hợp Xử lý ảnh số Chương 5:

1. Phân tích đường cong chớp mắt thật theo thứ tự thời gian (True Blink EAR Trajectory):
   - Tỷ số EAR bất biến với khoảng cách xa/gần của điện thoại.
   - Bắt buộc có pha MỞ MẮT (>= 0.225) và pha NHẮM MẮT (<= 0.205) với biên độ >= 0.060
     theo đúng diễn biến Mở -> Nhắm (-> Mở), loại bỏ hoàn toàn lỗ hổng nghiêng ảnh 2D trên ĐT.

2. Phát hiện khung viền màn hình điện thoại bằng thuật toán Chương 5 (C5_Segmentation):
   - Khi giơ điện thoại trước camera, mặt trên màn hình chỉ cao ~5-8cm nên toàn bộ viền chữ nhật
     của thân/màn hình điện thoại nằm gọn trong vùng mở rộng ~2x quanh khung mặt.
   - Áp dụng Gaussian Blur -> Canny Edge -> HoughLinesP (tr. 34-37) & Contour tứ giác lồi.

3. Theo dõi Liveness theo thời gian cho Camera toàn lớp (smart_room.py).
"""

import math
from collections import deque
from statistics import median
from typing import Dict, List, Tuple

import cv2
import numpy as np

BLINK_MIN_OPEN_EAR = 0.225
BLINK_MAX_CLOSED_EAR = 0.205
BLINK_MIN_DELTA_EAR = 0.060
CHECKIN_MIN_TURN_DEGREES = 8.0
CHECKIN_RETURN_TOLERANCE_DEGREES = 9.0


def check_eye_sequence(records):
    """Require open -> sustained closed -> reopened on consecutive matched frames."""
    def valid(record):
        ear, yaw = record.get("ear"), record.get("yaw")
        return (
            record.get("matched", False)
            and ear is not None
            and yaw is not None
            and math.isfinite(ear)
            and math.isfinite(yaw)
            and 0 < ear < 1
            and abs(yaw) <= 20
        )

    if len(records) < 12 or not all(valid(r) for r in records[:4]):
        return False
    baseline = median(r["ear"] for r in records[:4])
    if baseline < 0.23:
        return False
    closed_threshold = min(0.18, baseline * 0.65)
    open_threshold = max(0.23, baseline * 0.85)
    closed = reopened = 0
    saw_closed = False
    for record in records[4:]:
        if not valid(record):
            closed = reopened = 0
            saw_closed = False
            continue
        ear = record["ear"]
        if not saw_closed:
            closed = closed + 1 if ear <= closed_threshold else 0
            if closed >= 2:
                saw_closed = True
        else:
            reopened = reopened + 1 if ear >= open_threshold else 0
            if reopened >= 2:
                return True
    return False


def verify_true_blink_sequence(ears: List[float]) -> Tuple[bool, dict]:
    """Kiểm tra chuỗi EAR có chứa động tác chớp mắt thật theo trình tự Mở -> Nhắm -> Mở."""
    valid = [float(e) for e in ears if e is not None and 0.02 < float(e) < 0.60]
    if len(valid) < 4:
        return False, {"ear_min": 0.0, "ear_max": 0.0, "ear_delta": 0.0, "reason": "TOO_FEW_EAR_SAMPLES"}

    ear_min = min(valid)
    ear_max = max(valid)
    ear_delta = ear_max - ear_min

    has_open = ear_max >= BLINK_MIN_OPEN_EAR
    has_closed = ear_min <= BLINK_MAX_CLOSED_EAR
    has_amplitude = ear_delta >= BLINK_MIN_DELTA_EAR

    # A partial blink at either edge must not mask a complete blink inside.
    temporal_valley = any(
        eye <= BLINK_MAX_CLOSED_EAR
        and max(valid[:i]) >= BLINK_MIN_OPEN_EAR
        and max(valid[i + 1:]) >= BLINK_MIN_OPEN_EAR
        and ear_max - eye >= BLINK_MIN_DELTA_EAR
        for i, eye in enumerate(valid[1:-1], start=1)
    )

    ok = has_open and has_closed and has_amplitude and temporal_valley
    reason = "OK"
    if not has_open:
        reason = "EYES_NOT_OPEN"
    elif not (has_closed and has_amplitude):
        reason = "NO_BLINK_DETECTED"
    elif not temporal_valley:
        reason = "INCOMPLETE_BLINK_CYCLE"

    return ok, {
        "ear_min": round(ear_min, 3),
        "ear_max": round(ear_max, 3),
        "ear_delta": round(ear_delta, 3),
        "reason": reason,
    }


def verify_checkin_liveness(ears: List[float], yaws: List[float]) -> Tuple[bool, dict]:
    """Require a real blink plus a brief turn away and return to center.

    The extra head movement makes a blink-only replay insufficient. This is a
    lightweight active liveness check; screen-edge detection remains a separate
    signal in the request handler.
    """
    blink_ok, blink_diag = verify_true_blink_sequence(ears)
    valid_yaws = [float(y) for y in yaws if y is not None and math.isfinite(float(y))]
    yaw_delta = max(valid_yaws) - min(valid_yaws) if len(valid_yaws) >= 4 else 0.0
    turned_and_returned = False
    if len(valid_yaws) >= 6:
        baseline = median(valid_yaws[:3])
        peak = max(abs(y - baseline) for y in valid_yaws[3:-2])
        ending = median(valid_yaws[-2:])
        turned_and_returned = peak >= CHECKIN_MIN_TURN_DEGREES and abs(ending - baseline) <= CHECKIN_RETURN_TOLERANCE_DEGREES
    diag = {**blink_diag, "yaw_delta": round(yaw_delta, 1), "head_turn_ok": turned_and_returned}
    return blink_ok and turned_and_returned, diag


def detect_phone_screen_bezel(
    bgr_frame: np.ndarray,
    face_box: Tuple[int, int, int, int],
) -> Tuple[bool, str]:
    """Phát hiện khung viền chữ nhật của điện thoại/ảnh in bao quanh khuôn mặt (Chương 5: Canny + Hough/Contour)."""
    h, w = bgr_frame.shape[:2]
    fx1, fy1, fx2, fy2 = face_box
    fw, fh = fx2 - fx1, fy2 - fy1
    if fw < 36 or fh < 36:
        return False, ""

    pad_x = int(fw * 0.85)
    pad_y_top = int(fh * 0.75)
    pad_y_bot = int(fh * 1.15)
    rx1 = max(0, fx1 - pad_x)
    ry1 = max(0, fy1 - pad_y_top)
    rx2 = min(w, fx2 + pad_x)
    ry2 = min(h, fy2 + pad_y_bot)

    roi = bgr_frame[ry1:ry2, rx1:rx2]
    rh, rw = roi.shape[:2]
    if rh < 60 or rw < 60:
        return False, ""

    l_face = fx1 - rx1
    r_face = fx2 - rx1
    t_face = fy1 - ry1
    b_face = fy2 - ry1
    face_area = float(fw * fh)

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 55, 145)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    roi_area = float(rw * rh)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < face_area * 1.5 or area > min(roi_area * 0.94, face_area * 7.0):
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        if 4 <= len(approx) <= 6 and cv2.isContourConvex(approx):
            bx, by, bw, bh = cv2.boundingRect(approx)
            fcx, fcy = (l_face + r_face) * 0.5, (t_face + b_face) * 0.5
            if bx < l_face and (bx + bw) > r_face and by < fcy < (by + bh):
                rect_extent = area / max(float(bw * bh), 1.0)
                aspect = max(bw, bh) / max(min(bw, bh), 1)
                if rect_extent >= 0.78 and 1.15 <= aspect <= 2.6:
                    return True, "KHUNG MÀN HÌNH / ẢNH"

    min_v_len = int(fh * 0.85)
    min_h_len = int(fw * 0.75)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180.0, threshold=48, minLineLength=min(min_v_len, min_h_len), maxLineGap=12
    )
    if lines is not None:
        left_lines = 0
        right_lines = 0
        horiz_lines = 0
        for line in np.asarray(lines).reshape(-1, 4):
            x1, y1, x2, y2 = int(line[0]), int(line[1]), int(line[2]), int(line[3])
            length = math.hypot(x2 - x1, y2 - y1)
            angle = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
            if 83.0 <= angle <= 97.0 and length >= min_v_len:
                xm = (x1 + x2) * 0.5
                if 4 < (l_face - xm) < fw * 0.75:
                    left_lines += 1
                elif 4 < (xm - r_face) < fw * 0.75:
                    right_lines += 1
            elif (angle <= 7.0 or angle >= 173.0) and length >= min_h_len:
                ym = (y1 + y2) * 0.5
                if (4 < (t_face - ym) < fh * 0.70) or (4 < (ym - b_face) < fh * 1.05):
                    horiz_lines += 1

        if left_lines >= 1 and right_lines >= 1 and horiz_lines >= 1:
            return True, "VIỀN ĐIỆN THOẠI (HOUGH)"

    return False, ""


class ClassroomLivenessTracker:
    """Theo dõi Liveness cho từng track trên Camera toàn lớp (smart_room.py)."""

    def __init__(self):
        self.states: Dict[int, dict] = {}

    def reset(self) -> None:
        self.states.clear()

    def update(
        self,
        bgr_frame: np.ndarray,
        tracks: List[dict],
        matched_poses: Dict[int, dict],
        now: float,
    ) -> Dict[int, dict]:
        results: Dict[int, dict] = {}
        active_ids = set()

        for tr in tracks:
            tid = tr["id"]
            active_ids.add(tid)
            st = self.states.setdefault(
                tid,
                {
                    "student_id": tr.get("student_id"),
                    "first_pose_t": None,
                    "ears": deque(maxlen=45),
                    "bezel_hits": 0,
                    "live_confirmed": False,
                    "last_seen": now,
                },
            )
            # Nếu danh tính gắn vào track bị đổi (giao cắt / tráo ảnh ĐT) -> thu hồi bằng chứng Liveness cũ ngay
            cur_sid = tr.get("student_id")
            if cur_sid != st.get("student_id"):
                st["student_id"] = cur_sid
                st["live_confirmed"] = False
                st["ears"].clear()
                st["first_pose_t"] = None
            st["last_seen"] = now
            x1, y1, x2, y2 = (int(v) for v in tr["box"])
            fh = y2 - y1

            if tr.get("detected"):
                has_bezel, _ = detect_phone_screen_bezel(bgr_frame, (x1, y1, x2, y2))
                if has_bezel:
                    st["bezel_hits"] = min(6, st["bezel_hits"] + 2)
                else:
                    st["bezel_hits"] = max(0, st["bezel_hits"] - 1)

            pose = matched_poses.get(tid)
            if pose is not None and pose.get("ear") is not None:
                if st["first_pose_t"] is None:
                    st["first_pose_t"] = now
                st["ears"].append(float(pose["ear"]))
                if len(st["ears"]) >= 4:
                    ok_b, _ = verify_true_blink_sequence(list(st["ears"]))
                    if ok_b:
                        st["live_confirmed"] = True

            is_spoof = False
            spoof_reason = ""
            if st["bezel_hits"] >= 3 and not st["live_confirmed"]:
                is_spoof = True
                spoof_reason = "GIẢ MẠO: MÀN HÌNH ĐIỆN THOẠI"
            elif (
                not st["live_confirmed"]
                and fh >= 80
                and st["first_pose_t"] is not None
                and (now - st["first_pose_t"]) >= 4.0
                and len(st["ears"]) >= 10
                and (max(st["ears"]) - min(st["ears"])) < 0.022
            ):
                is_spoof = True
                spoof_reason = "NGHI ẢNH TĨNH (KHÔNG CHỚP MẮT)"

            can_trust_identity = (not is_spoof) and st["live_confirmed"]

            results[tid] = {
                "is_spoof": is_spoof,
                "spoof_reason": spoof_reason,
                "live_confirmed": st["live_confirmed"],
                "can_trust_identity": can_trust_identity,
            }

        for tid in list(self.states.keys()):
            if tid not in active_ids and (now - self.states[tid]["last_seen"]) > 2.0:
                del self.states[tid]

        return results
