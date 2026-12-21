"""Giao diện camera SMART ROOM chuẩn studio 1280x720 (nền tối, font TrueType sắc nét).

Tách hoàn toàn khu vực HUD/sidebar/nút bấm ra khỏi khung hình camera để video lớp học
rõ nét, không bị bảng chữ đè lên khuôn mặt sinh viên.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CANVAS_W = 1280
CANVAS_H = 720

# Bảng màu dark-mode phẳng (RGB cho Pillow)
BG_APP = (11, 17, 23)
BG_PANEL = (17, 24, 34)
BG_CARD = (22, 31, 44)
BG_BTN = (28, 39, 54)
BG_BTN_ACTIVE = (30, 64, 175)
BG_PRIMARY = (16, 185, 129)
BORDER_SUBTLE = (35, 48, 66)
BORDER_LIGHT = (56, 74, 98)

TEXT_PRIMARY = (241, 245, 249)
TEXT_SECONDARY = (148, 163, 184)
TEXT_MUTED = (100, 116, 139)
TEXT_DARK = (5, 46, 22)

ACCENT_GREEN = (52, 211, 153)
ACCENT_BLUE = (56, 189, 248)
ACCENT_AMBER = (251, 191, 36)
ACCENT_RED = (248, 113, 113)

_FONT_CACHE: Dict[Tuple[bool, int], ImageFont.FreeTypeFont] = {}


def _get_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    key = (bold, size)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    candidates = (
        [
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if Path(path).is_file():
            font = ImageFont.truetype(path, size)
            _FONT_CACHE[key] = font
            return font
    font = ImageFont.load_default()
    _FONT_CACHE[key] = font
    return font


def _bgr_to_rgb(color: Tuple[int, int, int]) -> Tuple[int, int, int]:
    return (int(color[2]), int(color[1]), int(color[0]))


def _draw_rounded_rect(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[int, int, int, int],
    radius: int,
    fill: Optional[Tuple[int, ...]] = None,
    outline: Optional[Tuple[int, ...]] = None,
    width: int = 1,
) -> None:
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def _draw_pill_stat(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    label: str,
    value: str,
    accent: Tuple[int, int, int],
) -> int:
    font_lbl = _get_font(11, bold=False)
    font_val = _get_font(14, bold=True)
    lb = draw.textbbox((0, 0), label, font=font_lbl)
    vb = draw.textbbox((0, 0), value, font=font_val)
    w = max(lb[2] - lb[0], vb[2] - vb[0]) + 28
    h = 40
    _draw_rounded_rect(draw, (x, y, x + w, y + h), radius=8, fill=BG_CARD, outline=BORDER_SUBTLE, width=1)
    draw.ellipse((x + 9, y + 16, x + 15, y + 22), fill=accent)
    draw.text((x + 21, y + 4), label, font=font_lbl, fill=TEXT_SECONDARY)
    draw.text((x + 21, y + 18), value, font=font_val, fill=TEXT_PRIMARY)
    return x + w + 10


def _draw_corner_box(
    draw: ImageDraw.ImageDraw,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: Tuple[int, int, int],
) -> None:
    # Khung mỏng chính + 4 góc nhấn nhẹ nhìn gọn và hiện đại
    draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
    corner = max(10, min(22, (x2 - x1) // 5, (y2 - y1) // 5))
    w = 3
    draw.line((x1, y1, x1 + corner, y1), fill=color, width=w)
    draw.line((x1, y1, x1, y1 + corner), fill=color, width=w)
    draw.line((x2, y1, x2 - corner, y1), fill=color, width=w)
    draw.line((x2, y1, x2, y1 + corner), fill=color, width=w)
    draw.line((x1, y2, x1 + corner, y2), fill=color, width=w)
    draw.line((x1, y2, x1, y2 - corner), fill=color, width=w)
    draw.line((x2, y2, x2 - corner, y2), fill=color, width=w)
    draw.line((x2, y2, x2, y2 - corner), fill=color, width=w)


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
    """Dựng toàn bộ cửa sổ SMART ROOM 1280x720 với video sắc nét và UI phẳng."""
    canvas_rgb = np.full((CANVAS_H, CANVAS_W, 3), BG_APP, dtype=np.uint8)

    # Vùng video chính bên trái: 952 x 588
    vx1, vy1, vx2, vy2 = 16, 66, 968, 654
    vw, vh = vx2 - vx1, vy2 - vy1
    draw_vx, draw_vy, draw_vw, draw_vh = vx1, vy1, vw, vh

    if video_bgr is not None and video_bgr.size > 0:
        sh, sw = video_bgr.shape[:2]
        scale = min(vw / float(sw), vh / float(sh))
        draw_vw = max(1, int(round(sw * scale)))
        draw_vh = max(1, int(round(sh * scale)))
        draw_vx = vx1 + (vw - draw_vw) // 2
        draw_vy = vy1 + (vh - draw_vh) // 2
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized_rgb = cv2.cvtColor(cv2.resize(video_bgr, (draw_vw, draw_vh), interpolation=interp), cv2.COLOR_BGR2RGB)
        canvas_rgb[draw_vy : draw_vy + draw_vh, draw_vx : draw_vx + draw_vw] = resized_rgb

    img = Image.fromarray(canvas_rgb)
    draw = ImageDraw.Draw(img, "RGBA")

    # 1. Thanh tiêu đề trên cùng (y: 0..56)
    draw.rectangle((0, 0, CANVAS_W, 56), fill=BG_PANEL)
    draw.line((0, 56, CANVAS_W, 56), fill=BORDER_SUBTLE, width=1)

    _draw_rounded_rect(draw, (16, 12, 48, 44), radius=8, fill=BG_PRIMARY)
    draw.text((23, 18), "SR", font=_get_font(14, bold=True), fill=TEXT_DARK)
    draw.text((58, 10), "SMART ROOM", font=_get_font(16, bold=True), fill=TEXT_PRIMARY)
    cam_label = f"Camera {camera_index}" if camera_index is not None else "Chưa có camera"
    draw.text(
        (58, 31),
        f"{class_name} · Phiên #{session_id} · {cam_label}",
        font=_get_font(12, bold=False),
        fill=TEXT_SECONDARY,
    )

    # Các thẻ chỉ số gọn ngay trên thanh header
    px = 410
    px = _draw_pill_stat(draw, px, 8, "Điểm danh", f"{len(checked_in_students)}/{total_registered}", ACCENT_GREEN)
    px = _draw_pill_stat(draw, px, 8, "Đầu / Người", f"{head_count} / {person_count}", ACCENT_BLUE)
    px = _draw_pill_stat(
        draw,
        px,
        8,
        "Hướng bảng / Lệch",
        f"{att_summary.get('facing', 0)} / {att_summary.get('distracted', 0)}",
        ACCENT_AMBER,
    )

    # Trạng thái đồng bộ góc trên phải
    sync_ok = not bool(sync_error)
    sync_color = ACCENT_GREEN if sync_ok else ACCENT_RED
    sync_text = "Đã đồng bộ" if sync_ok else "Mất đồng bộ"
    sb = draw.textbbox((0, 0), sync_text, font=_get_font(12, bold=True))
    sw_txt = sb[2] - sb[0]
    pill_x2 = CANVAS_W - 16
    pill_x1 = pill_x2 - sw_txt - 32
    _draw_rounded_rect(draw, (pill_x1, 14, pill_x2, 42), radius=14, fill=BG_CARD, outline=BORDER_SUBTLE, width=1)
    draw.ellipse((pill_x1 + 10, 24, pill_x1 + 18, 32), fill=sync_color)
    draw.text((pill_x1 + 24, 20), sync_text, font=_get_font(12, bold=True), fill=sync_color)

    # 2. Viền khung video & nhãn trực tiếp
    draw.rectangle((vx1, vy1, vx2, vy2), outline=BORDER_SUBTLE, width=1)
    if video_bgr is None or video_bgr.size == 0:
        draw.text((vx1 + 36, vy1 + 40), "Chế độ ảnh tĩnh", font=_get_font(20, bold=True), fill=TEXT_PRIMARY)
        draw.text(
            (vx1 + 36, vy1 + 74),
            "Chưa có tín hiệu camera. Bấm Đổi camera hoặc chờ kết nối lại.",
            font=_get_font(14, bold=False),
            fill=TEXT_SECONDARY,
        )

    # Vẽ bounding box & nhãn sắc nét lên đúng tọa độ video viewport
    if mode == "camera" and tracks_overlay and analysis_size[0] > 0 and analysis_size[1] > 0:
        sx = draw_vw / float(analysis_size[0])
        sy = draw_vh / float(analysis_size[1])
        font_name = _get_font(13, bold=True)
        font_pose = _get_font(11, bold=False)

        for item in tracks_overlay:
            bx1, by1, bx2, by2 = item["box"]
            x1 = max(draw_vx, min(draw_vx + draw_vw - 1, int(round(draw_vx + bx1 * sx))))
            y1 = max(draw_vy, min(draw_vy + draw_vh - 1, int(round(draw_vy + by1 * sy))))
            x2 = max(draw_vx + 1, min(draw_vx + draw_vw - 1, int(round(draw_vx + bx2 * sx))))
            y2 = max(draw_vy + 1, min(draw_vy + draw_vh - 1, int(round(draw_vy + by2 * sy))))
            rgb_color = _bgr_to_rgb(item["color"])
            _draw_corner_box(draw, x1, y1, x2, y2, rgb_color)

            line1 = item["line1"]
            line2 = item["line2"]
            b1 = draw.textbbox((0, 0), line1, font=font_name)
            b2 = draw.textbbox((0, 0), line2, font=font_pose)
            tag_w = max(b1[2] - b1[0], b2[2] - b2[0]) + 16
            tag_h = 38
            tx1 = max(draw_vx + 4, min(draw_vx + draw_vw - tag_w - 4, x1))
            ty1 = y1 - tag_h - 6
            if ty1 < draw_vy + 4:
                ty1 = min(draw_vy + draw_vh - tag_h - 4, y2 + 6)
            _draw_rounded_rect(
                draw,
                (tx1, ty1, tx1 + tag_w, ty1 + tag_h),
                radius=6,
                fill=(11, 17, 23, 210),
                outline=(*rgb_color, 220),
                width=1,
            )
            draw.text((tx1 + 8, ty1 + 4), line1, font=font_name, fill=TEXT_PRIMARY)
            draw.text((tx1 + 8, ty1 + 21), line2, font=font_pose, fill=rgb_color)

    # Thẻ trạng thái nhỏ ở góc trên trái của khung video
    badge_text = (
        f"TRỰC TIẾP · {fps:.1f} FPS · {int(elapsed_sec // 60):02d}:{int(elapsed_sec % 60):02d}"
        if mode == "camera"
        else "ẢNH CHỤP QUÉT · Bấm Trực tiếp để quay lại"
    )
    bb = draw.textbbox((0, 0), badge_text, font=_get_font(11, bold=True))
    bw = bb[2] - bb[0] + 28
    bx = vx1 + 12
    by = vy1 + 12
    _draw_rounded_rect(draw, (bx, by, bx + bw, by + 26), radius=13, fill=(11, 17, 23, 195), outline=BORDER_LIGHT, width=1)
    dot_col = ACCENT_GREEN if mode == "camera" else ACCENT_AMBER
    draw.ellipse((bx + 9, by + 9, bx + 16, by + 16), fill=dot_col)
    draw.text((bx + 21, by + 6), badge_text, font=_get_font(11, bold=True), fill=TEXT_PRIMARY)

    # Banner đăng ký nếu có
    if enroll_state is not None:
        ew, eh = 420, 54
        ex = vx1 + (vw - ew) // 2
        ey = vy1 + 14
        _draw_rounded_rect(draw, (ex, ey, ex + ew, ey + eh), radius=10, fill=(15, 35, 55, 225), outline=ACCENT_BLUE, width=2)
        draw.text(
            (ex + 16, ey + 8),
            f"ĐANG ĐĂNG KÝ: {enroll_state['student_id']} ({enroll_state['collected']}/{enroll_required})",
            font=_get_font(13, bold=True),
            fill=ACCENT_BLUE,
        )
        draw.text(
            (ex + 16, ey + 29),
            "Giữ 1 khuôn mặt rõ nét trước camera",
            font=_get_font(11, bold=False),
            fill=TEXT_PRIMARY,
        )

    # 3. Cột bên phải: Danh sách điểm danh (x: 984..1264, y: 66..654)
    sx1, sy1, sx2, sy2 = 984, 66, 1264, 654
    _draw_rounded_rect(draw, (sx1, sy1, sx2, sy2), radius=10, fill=BG_PANEL, outline=BORDER_SUBTLE, width=1)
    draw.text((sx1 + 16, sy1 + 14), "DANH SÁCH ĐIỂM DANH", font=_get_font(12, bold=True), fill=TEXT_PRIMARY)
    draw.text(
        (sx1 + 16, sy1 + 34),
        f"{len(checked_in_students)} sinh viên đã ghi nhận",
        font=_get_font(11, bold=False),
        fill=TEXT_SECONDARY,
    )
    draw.line((sx1 + 16, sy1 + 56, sx2 - 16, sy1 + 56), fill=BORDER_SUBTLE, width=1)

    if not checked_in_students:
        draw.text((sx1 + 16, sy1 + 74), "Chưa có sinh viên check-in.", font=_get_font(12, bold=False), fill=TEXT_MUTED)
    else:
        y_cursor = sy1 + 68
        for sid, info in list(checked_in_students.items())[:10]:
            full_name = str(info.get("full_name", ""))[:22]
            t_str = str(info.get("time", ""))
            draw.ellipse((sx1 + 16, y_cursor + 6, sx1 + 23, y_cursor + 13), fill=ACCENT_GREEN)
            draw.text((sx1 + 31, y_cursor), full_name, font=_get_font(13, bold=True), fill=TEXT_PRIMARY)
            draw.text((sx1 + 31, y_cursor + 18), f"{sid} · {t_str}", font=_get_font(11, bold=False), fill=TEXT_SECONDARY)
            y_cursor += 46
            if y_cursor < sy2 - 58:
                draw.line((sx1 + 16, y_cursor - 6, sx2 - 16, y_cursor - 6), fill=(26, 36, 50), width=1)

    draw.text(
        (sx1 + 16, sy2 - 28),
        "Hướng đầu chỉ là quan sát hình ảnh.",
        font=_get_font(11, bold=False),
        fill=TEXT_MUTED,
    )

    # 4. Thanh chân trang & nút thao tác (y: 666..720)
    draw.rectangle((0, 666, CANVAS_W, CANVAS_H), fill=BG_PANEL)
    draw.line((0, 666, CANVAS_W, 666), fill=BORDER_SUBTLE, width=1)

    if status_banner:
        draw.text((16, 684), status_banner[:78], font=_get_font(12, bold=True), fill=ACCENT_GREEN)
    else:
        draw.text(
            (16, 685),
            "C: Đổi camera  ·  D: Debug XLAS  ·  S: Chụp quét  ·  R: Xuất CSV  ·  Q: Thoát",
            font=_get_font(12, bold=False),
            fill=TEXT_SECONDARY,
        )

    button_rects.clear()
    font_btn = _get_font(12, bold=True)
    btn_h = 34
    btn_y1 = 676
    btn_y2 = btn_y1 + btn_h
    gap = 8
    right_cursor = CANVAS_W - 16

    for action_name, label in reversed(buttons):
        tb = draw.textbbox((0, 0), label, font=font_btn)
        btn_w = max(96, (tb[2] - tb[0]) + 28)
        bx2 = right_cursor
        bx1 = bx2 - btn_w
        is_primary = action_name in ("capture_scan", "camera")
        is_active = action_name == "debug" and debug_mode
        fill = BG_PRIMARY if is_primary else (BG_BTN_ACTIVE if is_active else BG_BTN)
        outline = BG_PRIMARY if is_primary else (ACCENT_BLUE if is_active else BORDER_LIGHT)
        txt_col = TEXT_DARK if is_primary else TEXT_PRIMARY
        _draw_rounded_rect(draw, (bx1, btn_y1, bx2, btn_y2), radius=8, fill=fill, outline=outline, width=1)
        tx = bx1 + (btn_w - (tb[2] - tb[0])) // 2
        ty = btn_y1 + (btn_h - (tb[3] - tb[1])) // 2 - 2
        draw.text((tx, ty), label, font=font_btn, fill=txt_col)
        button_rects[action_name] = (bx1, btn_y1, bx2, btn_y2)
        right_cursor = bx1 - gap

    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
