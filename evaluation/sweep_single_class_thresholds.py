"""Sweep score thresholds for a one-class detector on YOLO-format labels."""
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
from ultralytics import YOLO


def parse_thresholds(value):
    thresholds = sorted({float(item) for item in value.split(",")})
    if not thresholds or thresholds[0] <= 0 or thresholds[-1] > 0.99:
        raise ValueError("Thresholds must be unique values in (0, 0.99].")
    return thresholds


def sweep(data, split, model_path, target, gt_class, model_class, thresholds, imgsz, limit=0):
    root = Path(data)
    image_dir, label_dir = root / "images" / split, root / "labels" / split
    paths = sorted(path for path in image_dir.iterdir()
                   if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if limit:
        paths = paths[:limit]
    if not paths:
        raise ValueError(f"No images under {image_dir}")
    model = YOLO(str(model_path))
    cached, inference_ms = [], []
    for index, path in enumerate(paths, 1):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(path)
        height, width = image.shape[:2]
        truth = read_yolo_boxes(label_dir / f"{path.stem}.txt", width, height, gt_class)
        started = time.perf_counter()
        result = model.predict(image, imgsz=imgsz, conf=min(thresholds), iou=0.5,
                               max_det=700, classes=[model_class], verbose=False)[0]
        inference_ms.append((time.perf_counter() - started) * 1000)
        predictions = []
        if result.boxes is not None:
            for box in result.boxes:
                predictions.append((tuple(map(float, box.xyxy[0].cpu().numpy())),
                                    float(box.conf.item())))
        cached.append((truth, predictions))
        if index % 100 == 0 or index == len(paths):
            print(f"Cached {index}/{len(paths)} images", flush=True)

    rows = []
    for threshold in thresholds:
        metric = BoxMetrics()
        pred_counts, gt_counts = [], []
        for truth, predictions in cached:
            selected = [(box, score) for box, score in predictions if score >= threshold]
            metric.add(truth, selected)
            pred_counts.append(len(selected))
            gt_counts.append(len(truth))
        errors = [abs(predicted - actual)
                  for predicted, actual in zip(pred_counts, gt_counts)]
        rows.append({
            "class": target, "confidence": threshold, **metric.summary(),
            "count_mae": mean(errors),
            "counting_accuracy_percent": counting_accuracy_percent(pred_counts, gt_counts),
            "exact_count_percent": 100 * sum(error == 0 for error in errors) / len(errors),
            "count_gt_total": sum(gt_counts), "count_pred_total": sum(pred_counts),
        })
    return {
        "dataset": str(root.resolve()), "split": split, "images": len(paths),
        "model": str(model_path), "model_names": model.names,
        "model_class": model_class, "target": target, "imgsz": imgsz,
        "minimum_inference_confidence": min(thresholds),
        "mean_inference_ms": mean(inference_ms), "inference_fps": 1000 / mean(inference_ms),
        "results": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--target", choices=("head", "person"), required=True)
    parser.add_argument("--gt-class", type=int, choices=(0, 1), required=True)
    parser.add_argument("--model-class", type=int, required=True)
    parser.add_argument("--thresholds", default="0.005,0.01,0.02,0.03,0.05,0.075,0.1,0.15,0.2,0.3,0.4,0.5")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = sweep(args.data, args.split, args.model, args.target, args.gt_class,
                   args.model_class, parse_thresholds(args.thresholds), args.imgsz, args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n",
                                                  encoding="utf-8")
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result["results"][0]))
        writer.writeheader()
        writer.writerows(result["results"])
    print(json.dumps({key: value for key, value in result.items() if key != "results"}, indent=2))


if __name__ == "__main__":
    main()
