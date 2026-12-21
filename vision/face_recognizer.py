"""Module phát hiện khuôn mặt (YuNet), căn chỉnh hình học 5 điểm (Affine 112x112)
và nhận diện khuôn mặt bằng vector đặc trưng 128D (SFace + Cosine Similarity).
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import (
    SFACE_COSINE_THRESHOLD,
    SFACE_MODEL_PATH,
    YUNET_MODEL_PATH,
    YUNET_NMS_THRESHOLD,
    YUNET_SCORE_THRESHOLD,
    YUNET_TOP_K,
)


class FaceRecognitionEngine:
    """Pipeline nhận diện đa khuôn mặt chạy thời gian thực trên CPU bằng OpenCV YuNet + SFace."""

    def __init__(
        self,
        yunet_path: Path = YUNET_MODEL_PATH,
        sface_path: Path = SFACE_MODEL_PATH,
        score_threshold: float = YUNET_SCORE_THRESHOLD,
        cosine_threshold: float = SFACE_COSINE_THRESHOLD,
    ):
        if not Path(yunet_path).is_file():
            raise FileNotFoundError(f"Không tìm thấy model YuNet: {yunet_path}")
        if not Path(sface_path).is_file():
            raise FileNotFoundError(f"Không tìm thấy model SFace: {sface_path}")

        self.detector = cv2.FaceDetectorYN.create(
            str(yunet_path),
            "",
            (320, 320),
            score_threshold,
            YUNET_NMS_THRESHOLD,
            YUNET_TOP_K,
        )
        self.recognizer = cv2.FaceRecognizerSF.create(str(sface_path), "")
        self.cosine_threshold = float(cosine_threshold)
        self._last_size: Optional[Tuple[int, int]] = None

    def detect_faces(self, bgr_frame: np.ndarray) -> List[dict]:
        """Phát hiện tất cả khuôn mặt + 5 điểm mốc (2 mắt, mũi, 2 khóe miệng)."""
        h, w = bgr_frame.shape[:2]
        if self._last_size != (w, h):
            self.detector.setInputSize((w, h))
            self._last_size = (w, h)

        _, raw_faces = self.detector.detect(bgr_frame)
        if raw_faces is None or len(raw_faces) == 0:
            return []

        results = []
        for row in raw_faces:
            x, y, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            score = float(row[14])
            x1 = max(0, int(round(x)))
            y1 = max(0, int(round(y)))
            x2 = min(w - 1, int(round(x + bw)))
            y2 = min(h - 1, int(round(y + bh)))
            if x2 - x1 < 16 or y2 - y1 < 16:
                continue
            landmarks_5 = [
                (float(row[4]), float(row[5])),    # Mắt phải
                (float(row[6]), float(row[7])),    # Mắt trái
                (float(row[8]), float(row[9])),    # Chóp mũi
                (float(row[10]), float(row[11])),  # Khóe miệng phải
                (float(row[12]), float(row[13])),  # Khóe miệng trái
            ]
            results.append(
                {
                    "box": (x1, y1, x2, y2),
                    "score": score,
                    "landmarks_5": landmarks_5,
                    "raw": row.copy(),
                }
            )
        results.sort(key=lambda item: item["score"], reverse=True)
        return results

    def align_and_extract(
        self,
        bgr_frame: np.ndarray,
        face_raw: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Căn chỉnh khuôn mặt về chuẩn 112x112 (Affine 5 điểm) và trích xuất embedding 128D."""
        aligned_face = self.recognizer.alignCrop(bgr_frame, face_raw)
        feature = self.recognizer.feature(aligned_face)
        embedding = np.asarray(feature, dtype=np.float32).reshape(-1)
        return aligned_face, embedding

    def match_embedding(
        self,
        embedding: np.ndarray,
        gallery: Dict[str, dict],
    ) -> Tuple[Optional[str], str, float]:
        """So khớp vector 128D bằng Cosine Similarity với toàn bộ sinh viên đã đăng ký."""
        if not gallery:
            return None, "Chưa đăng ký", 0.0

        query = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
        best_sid: Optional[str] = None
        best_name = "Unknown"
        best_sim = -1.0

        for sid, info in gallery.items():
            for ref_vec in info["embeddings"]:
                ref = np.asarray(ref_vec, dtype=np.float32).reshape(1, -1)
                sim = float(
                    self.recognizer.match(
                        query,
                        ref,
                        cv2.FaceRecognizerSF_FR_COSINE,
                    )
                )
                if sim > best_sim:
                    best_sim = sim
                    best_sid = sid
                    best_name = info["full_name"]

        if best_sim >= self.cosine_threshold and best_sid is not None:
            return best_sid, best_name, best_sim
        return None, "Unknown", max(0.0, best_sim)

    def verify_1to1(
        self,
        embedding: np.ndarray,
        student_id: str,
        gallery: Dict[str, dict],
        threshold: Optional[float] = None,
    ) -> Tuple[bool, float]:
        """Xác minh 1:1 cho thiết bị check-in: chỉ so khớp với đúng 1 hồ sơ student_id."""
        info = gallery.get(student_id.strip())
        if not info or not info.get("embeddings"):
            return False, 0.0
        query = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
        best_sim = -1.0
        for ref_vec in info["embeddings"]:
            ref = np.asarray(ref_vec, dtype=np.float32).reshape(1, -1)
            sim = float(
                self.recognizer.match(query, ref, cv2.FaceRecognizerSF_FR_COSINE)
            )
            if sim > best_sim:
                best_sim = sim
        th = self.cosine_threshold if threshold is None else float(threshold)
        return best_sim >= th, max(0.0, best_sim)
