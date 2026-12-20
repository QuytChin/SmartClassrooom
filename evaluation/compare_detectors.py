"""Compare two independent estimates of visible people on the same labeled frames."""
import argparse
import csv
import math
from pathlib import Path
from time import perf_counter

import cv2

from demo_lop_hoc import PersonDetector
from evaluation.evaluate_counts import evaluate, markdown, read_csv


def lite2(threshold):
    import mediapipe as mp
    vision = mp.tasks.vision
    model = Path(__file__).resolve().parents[1] / "models" / "efficientdet_lite2.tflite"
    return vision.ObjectDetector.create_from_options(vision.ObjectDetectorOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model.read_bytes()),
        category_allowlist=["person"], score_threshold=threshold,
    ))


def count_people(model, rgb):
    import mediapipe as mp
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    return sum(any(c.category_name == "person" for c in det.categories)
               for det in model.detect(image).detections)


def compare(video, labels, output, head_threshold=.10, body_threshold=.25):
    rows = read_csv(labels)
    if not rows or any(r.get("target") != "visible_people" for r in rows):
        raise ValueError("Cần nhãn visible_people cho cả hai detector.")
    if any(r.get("region", "0.0,0.0,1.0,1.0") != "0.0,0.0,1.0,1.0" for r in rows):
        raise ValueError("Chỉ so sánh trên toàn ảnh để tránh khác biệt tâm đầu và thân.")
    frames = {int(r["frame"]) for r in rows}
    if len(frames) != len(rows) or min(frames) < 1:
        raise ValueError("Chỉ số frame phải dương và duy nhất.")
    if not all(.01 <= x <= .99 for x in (head_threshold, body_threshold)):
        raise ValueError("Ngưỡng phải trong khoảng 0,01–0,99.")
    logs = {"11n-head": [], "EfficientDet-Lite2": []}
    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not math.isfinite(fps) or fps < 1:
            raise ValueError("Không mở được video hoặc thiếu FPS.")
        with PersonDetector("11n-head.pt") as head, lite2(body_threshold) as body:
            for i in range(1, max(frames)+1):
                ok, image = cap.read()
                if not ok:
                    raise ValueError(f"Video dừng ở frame {i-1}, chưa đủ mẫu có nhãn.")
                if i not in frames:
                    continue
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                for name, threshold in zip(logs, (head_threshold, body_threshold)):
                    start = perf_counter()
                    if name == "11n-head":
                        n = len(head.process(rgb, confidence=threshold, preprocess="original"))
                    else:
                        n = count_people(body, rgb)
                    elapsed = (perf_counter() - start) * 1000
                    logs[name].append(dict(frame=i, timestamp_seconds=round((i-1)/fps, 3),
                                           detected_count=n, inference_ms=round(elapsed, 4),
                                           model=name, confidence=threshold, preprocess="original",
                                           target="visible_people"))
    finally:
        cap.release()
    output.mkdir(parents=True, exist_ok=False)
    runs = {}
    for name, records in logs.items():
        path = output / f"{name}.csv"
        with path.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)
        runs[name] = evaluate(labels, path)
        runs[name]["display_name"] = name
    note = (f"\nĐếm người nhìn thấy trên toàn ảnh. Lượt 1 dùng YOLO11n-head ở {head_threshold}, "
            f"lượt 2 dùng EfficientDet Lite2 person ở {body_threshold}. "
            "Chỉ chạy inference trên frame có nhãn, gồm lần gọi đầu. Không cộng hai số đếm.\n")
    (output / "comparison.md").write_text(markdown(runs) + note, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "labels", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--head-threshold", type=float, default=.10)
    parser.add_argument("--body-threshold", type=float, default=.25)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Chọn thư mục kết quả mới.")
    try:
        compare(**vars(args))
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
