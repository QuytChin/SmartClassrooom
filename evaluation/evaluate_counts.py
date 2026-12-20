"""Compare a frame-count log to manually labeled counts without inventing labels.

Ground truth CSV schema: frame,count_gt. Prediction CSV is emitted by the app
with --frame-log and contains frame,detected_count,smoothed_count,inference_ms.
"""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import sys


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def evaluate(ground_truth_path, prediction_path, use_smoothed=False):
    truth_rows = read_csv(ground_truth_path)
    prediction_rows = read_csv(prediction_path)
    truth = {int(row["frame"]): int(row["count_gt"]) for row in truth_rows}
    prediction_key = "smoothed_count" if use_smoothed else "detected_count"
    predictions = {int(row["frame"]): int(row[prediction_key]) for row in prediction_rows}
    prediction_rows_by_frame = {int(row["frame"]): row for row in prediction_rows}
    frames = sorted(truth.keys() & predictions.keys())
    if not frames:
        raise ValueError("Không có frame trùng giữa nhãn và log dự đoán.")
    def summarize(selected_frames, selected_rows):
        errors = [abs(predictions[frame] - truth[frame]) for frame in selected_frames]
        latency = [float(row["inference_ms"]) for row in selected_rows if row.get("inference_ms")]
        processing_fps = [
            float(row["processing_fps"])
            for row in selected_rows
            if row.get("processing_fps") and float(row["processing_fps"]) > 0
        ]
        return {
            "frames_evaluated": len(selected_frames),
            "mae": mean(errors) if errors else None,
            "exact_count_percent": 100 * sum(error == 0 for error in errors) / len(errors) if errors else None,
            "mean_inference_ms": mean(latency) if latency else None,
            "inference_fps": 1000 / mean(latency) if latency else None,
            "mean_processing_fps": mean(processing_fps) if processing_fps else None,
        }

    result = summarize(frames, [prediction_rows_by_frame[frame] for frame in frames])
    result.update({
        "prediction_column": prediction_key,
        "unmatched_ground_truth_frames": len(truth.keys() - predictions.keys()),
        "unmatched_prediction_frames": len(predictions.keys() - truth.keys()),
        "preprocess": prediction_rows[0].get("preprocess", "not_recorded") if prediction_rows else "not_recorded",
    })
    return result


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ground_truth", help="CSV có cột frame,count_gt")
    parser.add_argument("predictions", nargs="+", help="Một hoặc nhiều CSV frame log của ứng dụng")
    parser.add_argument("--smoothed", action="store_true", help="Đánh giá số đếm sau lọc median")
    parser.add_argument("--output", help="Tùy chọn ghi kết quả JSON")
    args = parser.parse_args()
    runs = {}
    for prediction_path in args.predictions:
        result = evaluate(args.ground_truth, prediction_path, args.smoothed)
        result["source"] = Path(prediction_path).name
        runs[Path(prediction_path).stem] = result
    baseline = next((value for value in runs.values() if value.get("preprocess") == "original"), None)
    for value in runs.values():
        if baseline:
            value["delta_mae_vs_original"] = baseline["mae"] - value["mae"]
            value["delta_fps_vs_original"] = value["inference_fps"] - baseline["inference_fps"]
    rendered = json.dumps(runs, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
