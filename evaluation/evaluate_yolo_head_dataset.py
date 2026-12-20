"""Evaluate a head detector on an image split with YOLO-format head boxes."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path
from statistics import mean

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.evaluate_scut_head import BoxMetrics
from demo_lop_hoc import PersonDetector


def read_yolo_boxes(path, width, height):
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        values = [float(value) for value in line.split()]
        if len(values) != 5 or int(values[0]) != 0:
            continue
        _, center_x, center_y, box_width, box_height = values
        boxes.append((
            (center_x - box_width / 2) * width,
            (center_y - box_height / 2) * height,
            (center_x + box_width / 2) * width,
            (center_y + box_height / 2) * height,
        ))
    return boxes


def evaluate(data, split, model, confidence, imgsz, preprocess, limit, output):
    root = Path(data)
    image_dir, label_dir = root / "images" / split, root / "labels" / split
    images = sorted(path for path in image_dir.iterdir()
                    if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if limit:
        images = images[:limit]
    if not images:
        raise ValueError(f"No images under {image_dir}")
    box_metrics = BoxMetrics()
    rows = []
    with PersonDetector(model, enable_roi_filter=False, enable_tiling=False) as detector:
        for index, image_path in enumerate(images, 1):
            frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if frame is None:
                raise FileNotFoundError(f"Could not read {image_path}")
            height, width = frame.shape[:2]
            label_path = label_dir / f"{image_path.stem}.txt"
            truth = read_yolo_boxes(label_path, width, height)
            started = time.perf_counter()
            predictions = detector.process(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                confidence=confidence,
                preprocess=preprocess,
                imgsz=imgsz,
            )
            inference_ms = (time.perf_counter() - started) * 1000
            tp50 = box_metrics.add(truth, predictions)
            count_pred = len(predictions)
            rows.append({
                "image_id": image_path.stem,
                "count_gt": len(truth),
                "count_pred": count_pred,
                "abs_error": abs(count_pred - len(truth)),
                "tp50": tp50,
                "fp50": count_pred - tp50,
                "fn50": len(truth) - tp50,
                "inference_ms": round(inference_ms, 3),
            })
            if index % 25 == 0 or index == len(images):
                print(f"Processed {index}/{len(images)} {split} images", flush=True)
    errors = [row["abs_error"] for row in rows]
    timings = [row["inference_ms"] for row in rows]
    summary = {
        **box_metrics.summary(),
        "dataset": str(root.resolve()),
        "split": split,
        "images": len(rows),
        "model": str(model),
        "confidence": confidence,
        "imgsz": imgsz,
        "preprocess": preprocess,
        "roi_filter": False,
        "tiling": False,
        "mae": mean(errors),
        "exact_count_percent": 100 * sum(error == 0 for error in errors) / len(errors),
        "mean_inference_ms": mean(timings),
        "inference_fps": 1000 / mean(timings),
        "count_gt_total": sum(row["count_gt"] for row in rows),
        "count_pred_total": sum(row["count_pred"] for row in rows),
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Per-image results: {output}")
    print(f"Aggregate metrics: {output.with_suffix('.json')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--model", required=True)
    parser.add_argument("--confidence", type=float, default=0.10)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--preprocess", choices=("original", "gaussian3", "gaussian5", "gamma", "clahe", "adaptive"), default="original")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0.01 <= args.confidence <= 0.99 or args.imgsz < 32 or args.limit < 0:
        parser.error("Invalid confidence, image size, or limit")
    evaluate(args.data, args.split, args.model, args.confidence, args.imgsz,
             args.preprocess, args.limit, args.output)


if __name__ == "__main__":
    main()
