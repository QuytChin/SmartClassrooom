"""One-pass CPU threshold sweep for independently annotated Head/Person sets."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path
from statistics import mean

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.evaluate_counts import counting_accuracy_percent
from evaluation.evaluate_scut_head import BoxMetrics
from evaluation.evaluate_yolo_head_dataset import read_yolo_boxes
from demo_lop_hoc import PersonDetector


def parse_thresholds(value):
    thresholds = sorted({float(item) for item in value.split(",")})
    if not thresholds or thresholds[0] <= 0 or thresholds[-1] > 0.99:
        raise ValueError("Thresholds must be unique values in (0, 0.99].")
    return thresholds


def sweep(data, split, model, thresholds, imgsz, limit=0, iou=0.5):
    root = Path(data)
    image_dir, label_dir = root / "images" / split, root / "labels" / split
    paths = sorted(path for path in image_dir.iterdir()
                   if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if limit:
        paths = paths[:limit]
    if not paths:
        raise ValueError(f"No images under {image_dir}")
    cached = {"head": [], "person": []}
    inference_ms = []
    with PersonDetector(model, enable_roi_filter=False, enable_tiling=False) as detector:
        for index, path in enumerate(paths, 1):
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(path)
            height, width = image.shape[:2]
            labels = label_dir / f"{path.stem}.txt"
            truth = {"head": read_yolo_boxes(labels, width, height, 0),
                     "person": read_yolo_boxes(labels, width, height, 1)}
            started = time.perf_counter()
            heads = detector.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                                     confidence=min(thresholds), preprocess="original",
                                     imgsz=imgsz, iou=iou)
            inference_ms.append((time.perf_counter() - started) * 1000)
            predictions = {"head": heads, "person": list(detector.last_people)}
            for name in cached:
                cached[name].append((truth[name], predictions[name]))
            if index % 100 == 0 or index == len(paths):
                print(f"Cached {index}/{len(paths)} images", flush=True)

    results = []
    for class_name, examples in cached.items():
        for threshold in thresholds:
            metric = BoxMetrics()
            pred_counts, gt_counts = [], []
            for truth, predicted in examples:
                selected = [(box, score) for box, score in predicted if score >= threshold]
                metric.add(truth, selected)
                pred_counts.append(len(selected))
                gt_counts.append(len(truth))
            errors = [abs(predicted - actual)
                      for predicted, actual in zip(pred_counts, gt_counts)]
            summary = metric.summary()
            results.append({
                "class": class_name,
                "confidence": threshold,
                **summary,
                "count_mae": mean(errors),
                "counting_accuracy_percent": counting_accuracy_percent(pred_counts, gt_counts),
                "exact_count_percent": 100 * sum(error == 0 for error in errors) / len(errors),
                "count_gt_total": sum(gt_counts),
                "count_pred_total": sum(pred_counts),
            })
    return {
        "dataset": str(root.resolve()), "split": split, "images": len(paths),
        "model": model, "imgsz": imgsz, "preprocess": "original",
        "nms_iou": iou,
        "minimum_inference_confidence": min(thresholds),
        "mean_inference_ms": mean(inference_ms),
        "inference_fps": 1000 / mean(inference_ms), "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--model", required=True)
    parser.add_argument("--thresholds", default="0.005,0.01,0.02,0.03,0.05,0.075,0.1,0.15,0.2,0.3,0.4,0.5")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--iou", type=float, default=0.5,
                        help="Ultralytics NMS IoU threshold (0 < iou < 1).")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.iou < 1:
        parser.error("--iou must be between 0 and 1")
    thresholds = parse_thresholds(args.thresholds)
    result = sweep(args.data, args.split, args.model, thresholds, args.imgsz, args.limit, args.iou)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        fields = [key for key in result["results"][0]]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(result["results"])
    print(json.dumps({key: value for key, value in result.items() if key != "results"}, indent=2))
    print(f"Threshold results: {args.output}")


if __name__ == "__main__":
    main()
