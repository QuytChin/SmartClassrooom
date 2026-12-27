"""Giao diện camera tổng thể SMART ROOM: video là trung tâm, UI phẳng và gọn.

Bố cục 1440x900:
  - Header mỏng: thương hiệu, lớp/phiên/camera, trạng thái đồng bộ.
  - Video lớn bên trái (giữ nguyên tỷ lệ, nhãn tên vẽ đúng tọa độ ảnh gốc).
  - Dải số liệu ngay dưới video.
  - Cột điểm danh bên phải.
  - Chân trang: phím tắt và nút thao tác.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CANVAS_W = 1440
CANVAS_H = 900

BG = (12, 17, 24)
PANEL = (18, 26, 37)
PANEL_ALT = (22, 32, 45)
BORDER = (35, 47, 62)
INK = (236, 242, 247)
MUTED = (135, 151, 170)
FAINT = (99, 118, 137)
MINT = (101, 234, 191)
BLUE = (126, 183, 255)
AMBER = (248, 192, 111)
RED = (255, 143, 130)

# Vùng bố cục (x1, y1, x2, y2)
VIDEO_BOX = (20, 80, 1088, 688)
STATS_Y = 704
SIDE_BOX = (1108, 80, 1420, 800)

_FONT_CACHE: Dict[Tuple[bool, int], ImageFont.ImageFont] = {}


def _get_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    size = max(13, int(size))  # chữ nhỏ hơn 13px bị vỡ nét khi cửa sổ co giãn
    key = (bold, size)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
        if bold else
        ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    )
    for path in candidates:
        if Path(path).is_file():
            font = ImageFont.truetype(path, size)
            break
    else:
        font = ImageFont.load_default()
    _FONT_CACHE[key] = font
    return font


def _bgr_to_rgb(color: Tuple[int, int, int]) -> Tuple[int, int, int]:
    return (int(color[2]), int(color[1]), int(color[0]))


def _draw_rounded_rect(draw, xy, radius, fill=None, outline=None, width=1) -> None:
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def _fit(draw, text: str, font, max_width: float) -> str:
    text = str(text)
    if draw.textlength(text, font=font) <= max_width:
        return text
    while len(text) > 1 and draw.textlength(text + "…", font=font) > max_width:
        text = text[:-1]
    return text + "…"


def render_studio_frame(
    video_bgr: Optional[np.ndarray],
    analysis_size: Tuple[int, int],
    tracks_overlay: List[dict],
    session_id: int,
    class_name: str,
    camera_index: Optional[int],
    fps: float,
    elapsed_sec: float,
    head_count: int,
    person_count: int,
    att_summary: dict,
    checked_in_students: Dict[str, dict],
    total_registered: int,
    sync_error: str,
    mode: str,
    debug_mode: bool,
    status_banner: str,
    buttons: List[Tuple[str, str]],
    button_rects: Dict[str, Tuple[int, int, int, int]],
    enroll_state: Optional[dict] = None,
    enroll_required: int = 5,
) -> np.ndarray:
    canvas = np.full((CANVAS_H, CANVAS_W, 3), BG, np.uint8)
    vx1, vy1, vx2, vy2 = VIDEO_BOX
    vw, vh = vx2 - vx1, vy2 - vy1
    dx, dy, dw, dh = vx1, vy1, vw, vh
    has_video = video_bgr is not None and video_bgr.size > 0
    if has_video:
        h, w = video_bgr.shape[:2]
        ratio = min(vw / w, vh / h)
        dw, dh = max(1, round(w * ratio)), max(1, round(h * ratio))
        dx, dy = vx1 + (vw - dw) // 2, vy1 + (vh - dh) // 2
        canvas[dy:dy + dh, dx:dx + dw] = cv2.cvtColor(
            cv2.resize(video_bgr, (dw, dh),
                       interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR),
            cv2.COLOR_BGR2RGB)
    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img, "RGBA")

    def text(x, y, value, size=13, color=INK, bold=False):
        draw.text((x, y), str(value), font=_get_font(size, bold), fill=color)

    def panel(box, fill=PANEL, radius=12, outline=BORDER):
        _draw_rounded_rect(draw, box, radius, fill, outline)

    synced = not sync_error
    live = has_video and mode == "camera"

    # ---- Header ----
    panel((20, 16, 54, 50), MINT, 10, MINT)
    text(28, 21, "SR", 16, (9, 43, 35), True)
    text(66, 14, "SMART ROOM", 16, INK, True)
    cam = camera_index if camera_index is not None else "—"
    text(66, 35, f"{class_name}  ·  Phiên #{session_id}  ·  Camera {cam}", 12, MUTED)
    pill_color = MINT if synced else RED
    label = "Đã đồng bộ" if synced else "Mất đồng bộ"
    pill_w = int(draw.textlength(label, font=_get_font(13, True))) + 46
    panel((1420 - pill_w, 15, 1420, 51), (21, 43, 40) if synced else (57, 35, 35), 18,
          (38, 79, 68) if synced else (105, 56, 56))
    draw.ellipse((1420 - pill_w + 16, 29, 1420 - pill_w + 22, 35), fill=pill_color)
    text(1420 - pill_w + 31, 23, label, 13, pill_color, True)
    draw.line((20, 64, 1420, 64), fill=BORDER)

    # ---- Video ----
    draw.rectangle((vx1, vy1, vx2, vy2), outline=BORDER, width=1)
    if not has_video:
        panel((vx1 + vw // 2 - 170, vy1 + vh // 2 - 40, vx1 + vw // 2 + 170, vy1 + vh // 2 + 40),
              PANEL_ALT, 14)
        text(vx1 + vw // 2 - 112, vy1 + vh // 2 - 26, "Chưa có hình camera", 17, INK, True)
        text(vx1 + vw // 2 - 138, vy1 + vh // 2 + 6, "Kết nối Camo rồi chọn Đổi camera.", 13, MUTED)

    if live and analysis_size[0] > 0 and analysis_size[1] > 0:
        for item in tracks_overlay:
            a, b, c, d = item["box"]
            x1 = max(dx, min(dx + dw - 1, round(dx + a * dw / analysis_size[0])))
            y1 = max(dy, min(dy + dh - 1, round(dy + b * dh / analysis_size[1])))
            x2 = max(x1, min(dx + dw - 1, round(dx + c * dw / analysis_size[0])))
            y2 = max(y1, min(dy + dh - 1, round(dy + d * dh / analysis_size[1])))
            color = _bgr_to_rgb(item["color"])
            draw.rectangle((x1, y1, x2, y2), outline=(*color, 90), width=1)
            arm = max(4, min(18, (x2 - x1) // 4, (y2 - y1) // 4))
            for cx, cy, sx, sy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
                draw.line((cx, cy, cx + sx * arm, cy), fill=color, width=3)
                draw.line((cx, cy, cx, cy + sy * arm), fill=color, width=3)
            name = _fit(draw, item.get("line1", "Chưa xác định"), _get_font(13, True), min(300, dw - 40))
            pose = str(item.get("line2", ""))[:44]
            tag_w = min(dw - 8, max(140, int(draw.textlength(name, font=_get_font(13, True))) + 34))
            tx = max(dx + 4, min(dx + dw - tag_w - 4, x1))
            ty = y1 - 46 if y1 - 46 >= dy + 4 else min(dy + dh - 46, y2 + 6)
            panel((tx, ty, tx + tag_w, ty + 40), (10, 17, 24, 225), 8, (*color, 110))
            draw.ellipse((tx + 10, ty + 9, tx + 16, ty + 15), fill=color)
            text(tx + 22, ty + 3, name, 13, INK, True)
            text(tx + 10, ty + 22, pose, 10, color)

    # Chip trạng thái trên góc video
    chip = ("TRỰC TIẾP" if live else "ẢNH CHỤP" if has_video else "CHỜ TÍN HIỆU")
    chip += f"  ·  {fps:.1f} FPS  ·  {int(elapsed_sec) // 60:02d}:{int(elapsed_sec) % 60:02d}"
    chip_w = int(draw.textlength(chip, font=_get_font(11, True))) + 34
    panel((dx + 10, dy + 10, dx + 10 + chip_w, dy + 36), (10, 17, 24, 205), 13, (60, 78, 100))
    draw.ellipse((dx + 20, dy + 20, dx + 26, dy + 26), fill=MINT if live else AMBER)
    text(dx + 33, dy + 15, chip, 11, INK, True)

    if enroll_state:
        panel((vx1 + 16, vy2 - 66, vx1 + 440, vy2 - 14), (17, 39, 58, 235), 10, (59, 130, 180))
        text(vx1 + 30, vy2 - 58, f"Đăng ký {enroll_state['student_id']} · "
             f"{enroll_state['collected']}/{enroll_required}", 14, (150, 210, 255), True)
        text(vx1 + 30, vy2 - 36, "Giữ một khuôn mặt rõ nét trước camera.", 11, MUTED)

    # ---- Dải số liệu dưới video ----
    stats = [
        ("ĐIỂM DANH", f"{len(checked_in_students)}/{total_registered}", MINT),
        ("ĐẦU / NGƯỜI", f"{head_count} / {person_count}", BLUE),
        ("HƯỚNG CAMERA", str(att_summary.get("facing", 0)), MINT),
        ("LỆCH / CHƯA RÕ", f"{att_summary.get('distracted', 0)} / {att_summary.get('unknown', 0)}", AMBER),
    ]
    card_w = (vw - 3 * 12) // 4
    for i, (title, value, accent) in enumerate(stats):
        x = vx1 + i * (card_w + 12)
        panel((x, STATS_Y, x + card_w, STATS_Y + 80))
        draw.line((x + 16, STATS_Y, x + 52, STATS_Y), fill=accent, width=2)
        text(x + 16, STATS_Y + 14, title, 10, MUTED, True)
        text(x + 16, STATS_Y + 32, value, 28, accent, True)
    text(vx1, STATS_Y + 92, "Hướng đầu chỉ là quan sát hình ảnh, không đồng nghĩa với mức độ tập trung.", 11, FAINT)

    # ---- Cột điểm danh ----
    sx1, sy1, sx2, sy2 = SIDE_BOX
    panel(SIDE_BOX, PANEL, 14)
    text(sx1 + 20, sy1 + 16, "Điểm danh", 18, INK, True)
    text(sx1 + 20, sy1 + 44, "Ghi nhận từ hệ thống", 11, MUTED)
    count_txt = str(len(checked_in_students))
    panel((sx2 - 60, sy1 + 16, sx2 - 20, sy1 + 44), (29, 60, 51), 9, (29, 60, 51))
    text(sx2 - 60 + (40 - draw.textlength(count_txt, font=_get_font(14, True))) / 2,
         sy1 + 20, count_txt, 14, MINT, True)
    ratio = min(1.0, len(checked_in_students) / max(total_registered, 1))
    draw.rounded_rectangle((sx1 + 20, sy1 + 66, sx2 - 20, sy1 + 70), 2, fill=(36, 48, 61))
    if ratio:
        draw.rounded_rectangle((sx1 + 20, sy1 + 66,
                                sx1 + 20 + max(4, int((sx2 - sx1 - 40) * ratio)), sy1 + 70), 2, fill=MINT)
    text(sx1 + 20, sy1 + 80, f"{len(checked_in_students)} / {total_registered} sinh viên đã check-in", 11, MUTED)
    rows = list(checked_in_students.items())
    if not rows:
        text(sx1 + 56, sy1 + 300, "Chưa có lượt điểm danh", 14, INK, True)
        text(sx1 + 40, sy1 + 326, "Danh sách cập nhật sau check-in.", 12, MUTED)
    shown = 9
    for i, (sid, info) in enumerate(rows[:shown]):
        y = sy1 + 116 + i * 60
        name = str(info.get("full_name", sid))
        initials = "".join(p[0] for p in name.split()[-2:]).upper() or "?"
        panel((sx1 + 20, y, sx1 + 58, y + 38), (30, 47, 58), 11, (30, 47, 58))
        text(sx1 + 28, y + 9, initials, 12, (150, 205, 224), True)
        text(sx1 + 70, y, _fit(draw, name, _get_font(13, True), sx2 - sx1 - 110), 13, INK, True)
        stamp = info.get("time") or str(info.get("checked_in_at", ""))[11:19]
        text(sx1 + 70, y + 21, f"{sid}  ·  {stamp}", 10, MUTED)
        draw.line((sx1 + 70, y + 48, sx2 - 20, y + 48), fill=(29, 40, 53))
    if len(rows) > shown:
        text(sx1 + 20, sy2 - 30, f"+ {len(rows) - shown} sinh viên khác trên dashboard", 11, MINT)

    # ---- Chân trang ----
    draw.line((20, 846, 1420, 846), fill=BORDER)
    if status_banner:
        text(20, 822, status_banner[:95], 11, MINT, True)
    text(20, 868, "C  Đổi camera     D  Debug     S  Chụp quét     R  Xuất CSV     Q  Thoát", 11, MUTED)
    button_rects.clear()
    cursor = 1420
    font = _get_font(12, True)
    for action, value in reversed(buttons):
        width = 148
        left = cursor - width
        primary = action in ("capture_scan", "camera")
        active = action == "debug" and debug_mode
        panel((left, 860, cursor, 894), MINT if primary else (29, 46, 63) if active else PANEL_ALT, 10,
              MINT if primary else BORDER)
        tx = left + (width - draw.textlength(value, font=font)) / 2
        text(tx, 868, value, 12, (10, 45, 36) if primary else INK, True)
        button_rects[action] = (left, 860, cursor, 894)
        cursor = left - 10
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
