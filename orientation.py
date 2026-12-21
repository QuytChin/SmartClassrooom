"""Local head direction relative to a fixed board. No face descriptors on disk."""
import argparse
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path

import cv2
import numpy as np


@contextmanager
def landmarker(min_face_px=48):
    try:
        import mediapipe as mp
    except ImportError:
        raise SystemExit("Cài thêm requirements_pose.txt để dùng hướng đầu.") from None
    vision = mp.tasks.vision
    asset = Path(__file__).parent / "models" / "face_landmarker.task"
    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=asset.read_bytes()),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=8, min_face_detection_confidence=0.7,
        min_face_presence_confidence=0.7,
        output_facial_transformation_matrixes=True,
    )
    with vision.FaceLandmarker.create_from_options(options) as model:
        def detect(rgb):
            result = model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            return extract(result, rgb.shape[1], rgb.shape[0], min_face_px)
        yield detect


def extract(result, width, height, min_face_px=48):
    faces = []
    for points, matrix in zip(result.face_landmarks, result.facial_transformation_matrixes):
        xy = np.array([(p.x * width, p.y * height) for p in points])
        transform = np.asarray(matrix, dtype=float)
        if (transform.shape != (4, 4) or len(xy) < 468
                or not np.isfinite(xy).all() or not np.isfinite(transform).all()):
            continue
        linear = transform[:3, :3]
        singular_values = np.linalg.svd(linear, compute_uv=False)
        scale = float(np.mean(singular_values))
        if (scale <= 1e-8 or np.max(singular_values) - np.min(singular_values) > .03 * scale):
            continue
        rotation = linear / scale
        if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=.03)
                or np.linalg.det(rotation) <= 0):
            continue
        lo, hi = xy.min(axis=0), xy.max(axis=0)
        if (lo < 0).any() or (hi >= [width, height]).any() or min(hi - lo) < min_face_px:
            continue
        axis = rotation[:, 2]
        faces.append(((*lo, *hi), axis / np.linalg.norm(axis)))
    return faces


def angle(axis, reference):
    return float(np.degrees(np.arccos(np.clip(np.dot(axis, reference), -1, 1))))


def scan_heads(rgb, heads, detect):
    """Bound CPU work and preserve original pixel scale for quality checks."""
    height, width = rgb.shape[:2]
    faces = []
    eligible = [(box, score) for box, score in heads
                if min(box[2]-box[0], box[3]-box[1]) >= 48]
    for (x1, y1, x2, y2), _ in sorted(eligible, key=lambda h: -h[1])[:8]:
        pad = max(x2-x1, y2-y1) // 3
        x, y = max(0, x1-pad), max(0, y1-pad)
        crop = rgb[y:min(height, y2+pad), x:min(width, x2+pad)]
        for (l, t, r, b), axis in detect(np.ascontiguousarray(crop)):
            if x1 <= x+(l+r)/2 < x2 and y1 <= y+(t+b)/2 < y2:
                faces.append(((l+x, t+y, r+x, b+y), axis))
    return faces


def fit(board, other, size):
    if min(len(board), len(other)) < 10:
        raise ValueError("Cần ít nhất 10 mẫu mặt rõ cho mỗi nhóm.")
    center = np.median(board, axis=0)
    if np.linalg.norm(center) < .5:
        raise ValueError("Hướng tham chiếu không ổn định.")
    center /= np.linalg.norm(center)
    near = float(np.percentile([angle(x, center) for x in board], 90))
    far = float(np.percentile([angle(x, center) for x in other], 10))
    if far - near < 5:
        raise ValueError("Hai nhóm chưa tách được với khoảng đệm 5 độ.")
    return dict(size=list(size), axis=center.tolist(), near=near, far=far)


def load_profile(path):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    axis = np.asarray(data["axis"], dtype=float)
    if (axis.shape != (3,) or not np.isclose(np.linalg.norm(axis), 1)
            or not 0 <= data["near"] < data["far"] <= 180
            or data["far"] - data["near"] < 5
            or len(data["size"]) != 2 or not all(type(x) is int and x > 0 for x in data["size"])):
        raise ValueError("Thông số hiệu chuẩn không hợp lệ.")
    return data


def classify_heads(detections, faces, profile):
    outputs = [{"box": tuple(map(float, box)), "confidence": float(confidence),
                "pose_label": "unknown", "matched_face": False}
               for box, confidence in detections]
    candidates = []
    for (left, top, right, bottom), axis in faces:
        owners = []
        for idx, ((x1, y1, x2, y2), _) in enumerate(detections):
            overlap = max(0, min(right, x2)-max(left, x1)) * max(0, min(bottom, y2)-max(top, y1))
            if overlap >= .7 * (right-left) * (bottom-top):
                owners.append(idx)
        candidates.append((owners, axis))
    uses = Counter(i for owners, _ in candidates for i in owners)
    for owners, axis in candidates:
        owner = owners[0] if len(owners) == 1 and uses[owners[0]] == 1 else None
        if owner is None:
            continue
        outputs[owner]["matched_face"] = True
        if profile is not None:
            deviation = angle(axis, profile["axis"])
            if deviation <= profile["near"]:
                outputs[owner]["pose_label"] = "board"
            elif deviation >= profile["far"]:
                outputs[owner]["pose_label"] = "other"
    return outputs


def summarize_predictions(predictions):
    counts = Counter(item["pose_label"] for item in predictions)
    unknown = counts["unknown"]
    return dict(matched_faces=sum(item["matched_face"] for item in predictions),
                board_count=counts["board"], other_count=counts["other"],
                unknown_count=unknown, unknown_rate=unknown/len(predictions) if predictions else "")


def summarize(detections, faces, profile):
    predictions = classify_heads(detections, faces, profile)
    result = summarize_predictions(predictions)
    return result


def sample(path, detect):
    capture = cv2.VideoCapture(str(path))
    axes = []
    try:
        if not capture.isOpened():
            raise ValueError("Không mở được video hiệu chuẩn.")
        for i in range(600):
            ok, frame = capture.read()
            if not ok:
                break
            if i % 5:
                continue
            size = frame.shape[1], frame.shape[0]
            faces = detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if len(faces) == 1:
                axes.append(faces[0][1])
        if not axes:
            raise ValueError("Không có mẫu một mặt rõ.")
        return axes, size
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description="Hiệu chuẩn bằng hai clip một người đã gán nhãn.")
    parser.add_argument("board", type=Path)
    parser.add_argument("other", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.board.resolve() == args.other.resolve():
        parser.error("Cần hai clip riêng.")
    with landmarker() as detect:
        board, size = sample(args.board, detect)
        other, other_size = sample(args.other, detect)
    if size != other_size:
        parser.error("Hai clip phải cùng kích thước.")
    profile = fit(board, other, size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(profile, stream, indent=2)
    print(f"Mẫu hiệu chuẩn về bảng / hướng khác: {len(board)} / {len(other)}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None
