"""Module tiền xử lý ảnh số và phân đoạn Chương 5 (C5_Segmentation).

Các kỹ thuật XLAS triển khai:
1. CIELAB Adaptive Gamma Correction + CLAHE (tăng sáng/tương phản không lệch màu).
2. Laplacian Variance (Chương 5, tr. 27) để đo độ nét và lọc khung hình mờ.
3. Sobel Gradient (tr. 17-20) + Adaptive Gaussian Thresholding (tr. 48-50)
   + Morphology Open/Close (tr. 72) + Connected Components để kiểm định ROI
   (thay thế bộ lọc kênh Saturation vốn lỗi trên ảnh thiếu sáng/xám).
4. Debug Pipeline Panel để trực quan hóa từng bước XLAS khi bảo vệ đồ án.
"""

import math
from typing import Optional, Tuple

import cv2
import numpy as np

from config import (
    ADAPTIVE_GAMMA_MAX,
    ADAPTIVE_GAMMA_MIN,
    CLAHE_CLIP_LIMIT,
    CLAHE_TILE_GRID_SIZE,
    LOW_CONTRAST_STDDEV_THRESHOLD,
    LOW_LIGHT_LUMINANCE_THRESHOLD,
)


class ImagePreprocessor:
    """Tiền xử lý ảnh số theo hướng thích ứng độ sáng và chuẩn hóa chất lượng ROI."""

    def __init__(self):
        # Khởi tạo CLAHE và kernel hình thái học 1 lần thay vì tạo lại mỗi frame
        self.clahe = cv2.createCLAHE(
            clipLimit=CLAHE_CLIP_LIMIT,
            tileGridSize=CLAHE_TILE_GRID_SIZE,
        )
        self.morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._gamma_lut_cache = {}

    def _get_gamma_lut(self, gamma: float) -> np.ndarray:
        key = round(gamma, 2)
        if key not in self._gamma_lut_cache:
            table = np.array(
                [min(255, int(((v / 255.0) ** key) * 255.0 + 0.5)) for v in range(256)],
                dtype=np.uint8,
            )
            self._gamma_lut_cache[key] = table
        return self._gamma_lut_cache[key]

    def enhance_illumination(self, bgr_frame: np.ndarray) -> Tuple[np.ndarray, dict]:
        """Tăng sáng thích ứng bằng Adaptive Gamma + CLAHE trên kênh L của CIELAB."""
        lab = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        mean_arr, std_arr = cv2.meanStdDev(l_ch)
        mean_l = float(mean_arr[0, 0])
        std_l = float(std_arr[0, 0])

        gamma_used = 1.0
        clahe_used = False

        if mean_l < LOW_LIGHT_LUMINANCE_THRESHOLD:
            # Adaptive Gamma: đưa trung bình độ sáng tiến về vùng cân bằng (0.5)
            norm_mean = max(mean_l / 255.0, 0.05)
            gamma = math.log(0.5) / math.log(norm_mean)
            gamma_used = max(ADAPTIVE_GAMMA_MIN, min(ADAPTIVE_GAMMA_MAX, gamma))
            l_ch = cv2.LUT(l_ch, self._get_gamma_lut(gamma_used))

        if std_l < LOW_CONTRAST_STDDEV_THRESHOLD:
            l_ch = self.clahe.apply(l_ch)
            clahe_used = True

        enhanced_bgr = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
        info = {
            "mean_l": mean_l,
            "std_l": std_l,
            "gamma": gamma_used,
            "clahe": clahe_used,
        }
        return enhanced_bgr, info

    @staticmethod
    def compute_sharpness(bgr_roi: np.ndarray) -> float:
        """Đo độ nét bằng phương sai toán tử đạo hàm bậc 2 Laplacian (Chương 5, tr. 27)."""
        if bgr_roi is None or bgr_roi.size == 0:
            return 0.0
        gray = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    def segment_ch5_edge_and_mask(self, bgr_img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Phân đoạn biên Sobel + ngưỡng cục bộ Adaptive Gaussian + Morphology (Chương 5)."""
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Đạo hàm bậc 1 Sobel theo trục x, y (tr. 17-20)
        gx = cv2.Sobel(blurred, cv2.CV_16S, 1, 0, ksize=3)
        gy = cv2.Sobel(blurred, cv2.CV_16S, 0, 1, ksize=3)
        grad_mag = cv2.magnitude(gx.astype(np.float32), gy.astype(np.float32))
        grad_u8 = np.clip(grad_mag, 0, 255).astype(np.uint8)

        # Ngưỡng cục bộ Adaptive Gaussian (tr. 48-50) xử lý chiếu sáng không đều
        mask = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            11,
            3,
        )
        # Hình thái học Opening + Closing khử nhiễu hạt (tr. 72)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.morph_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.morph_kernel)
        return grad_u8, mask

    def validate_roi_ch5(
        self,
        bgr_frame: np.ndarray,
        box: Tuple[int, int, int, int],
        min_edge_mean: float = 6.0,
    ) -> bool:
        """Kiểm định ROI không phải vùng phẳng bằng mật độ biên Sobel + thành phần liên thông."""
        x1, y1, x2, y2 = box
        roi = bgr_frame[y1:y2, x1:x2]
        if roi.size == 0 or roi.shape[0] < 12 or roi.shape[1] < 12:
            return False

        grad_u8, mask = self.segment_ch5_edge_and_mask(roi)
        if float(grad_u8.mean()) < min_edge_mean:
            return False

        count, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
        if count <= 1:
            return False
        fg_ratio = float(np.count_nonzero(mask)) / max(roi.shape[0] * roi.shape[1], 1)
        return 0.01 <= fg_ratio <= 0.90

    def build_debug_panel(
        self,
        raw_bgr: np.ndarray,
        enhanced_bgr: np.ndarray,
        enhance_info: dict,
        aligned_face: Optional[np.ndarray] = None,
        sharpness: float = 0.0,
        similarity: float = 0.0,
        render_text=None,
    ) -> np.ndarray:
        """Tạo lưới 2x2 trực quan hóa các bước Xử lý ảnh số (bật bằng phím D)."""
        def label(image, text, xy, color, scale):
            if render_text:
                render_text(image, text, xy, color, scale)
            else:
                cv2.putText(image, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

        tile_w, tile_h = 420, 250

        p1 = cv2.resize(raw_bgr, (tile_w, tile_h))
        p2 = cv2.resize(enhanced_bgr, (tile_w, tile_h))
        grad_u8, mask = self.segment_ch5_edge_and_mask(p2)
        # Trộn biên Sobel (xanh lá) + mask Adaptive (trắng mờ) để nhìn trực quan
        p3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        p3[:, :, 1] = np.maximum(p3[:, :, 1], grad_u8)

        p4 = np.full((tile_h, tile_w, 3), (22, 28, 38), dtype=np.uint8)
        if aligned_face is not None and aligned_face.size > 0:
            face_vis = cv2.resize(aligned_face, (160, 160))
            p4[45:205, 20:180] = face_vis
            cv2.rectangle(p4, (20, 45), (180, 205), (90, 220, 255), 1)
            cv2.putText(p4, "Aligned 112x112", (20, 228), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 230, 255), 1)
        else:
            label(p4, "Chưa có mẫu" if render_text else "No sample", (35, 130), (140, 160, 180), 0.65)

        cv2.putText(p4, f"L mean: {enhance_info['mean_l']:.1f}", (200, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 240, 250), 1)
        cv2.putText(p4, f"L std:  {enhance_info['std_l']:.1f}", (200, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 240, 250), 1)
        cv2.putText(p4, f"Gamma:  {enhance_info['gamma']:.2f}", (200, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 235, 170), 1)
        cv2.putText(p4, f"Laplacian: {sharpness:.1f}", (200, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (90, 220, 255), 1)
        cv2.putText(p4, f"Cosine: {similarity:.3f}", (200, 195), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (90, 220, 255), 1)

        labels = [
            (p1, "1. Ảnh gốc (BGR)" if render_text else "1. BGR"),
            (p2, f"2. CIELAB Gamma={enhance_info['gamma']:.2f} + CLAHE={'ON' if enhance_info['clahe'] else 'OFF'}"),
            (p3, "3. Sobel + Adaptive Thresh + Morph (C5)"),
            (p4, "4. Căn chỉnh khuôn mặt và chỉ số" if render_text else "4. Face alignment"),
        ]
        for panel, title in labels:
            cv2.rectangle(panel, (0, 0), (tile_w, 28), (15, 20, 30), -1)
            label(panel, title, (8, 20), (90, 220, 255), 0.52)

        top = np.hstack((p1, p2))
        bottom = np.hstack((p3, p4))
        return np.vstack((top, bottom))
