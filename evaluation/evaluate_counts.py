"""Compare a frame-count log to manually labeled counts without inventing labels.

Ground truth CSV schema: frame,count_gt. Prediction CSV is emitted by the app
with --frame-log and contains frame,detected_count,smoothed_count,inference_ms.
"""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def evaluate(ground_truth_path, prediction_path, use_smoothed=False):
    truth_rows = read_csv(ground_truth_path)
    prediction_rows = read_csv(prediction_path)
    truth = {int(row["frame"]): int(row["count_gt"]) for row in truth_rows}
    prediction_key = "smoothed_count" if use_smoothed else "detected_count"
    predictions = {int(row["frame"]): int(row[prediction_key]) for row in prediction_rows}
    frames = sorted(truth.keys() & predictions.keys())
    if not frames:
        raise ValueError("Không có frame trùng giữa nhãn và log dự đoán.")
    errors = [abs(predictions[frame] - truth[frame]) for frame in frames]
    latency = [float(row["inference_ms"]) for row in prediction_rows if row.get("inference_ms")]
    result = {
        "frames_evaluated": len(frames),
        "prediction_column": prediction_key,
        "mae": mean(errors),
        "exact_count_percent": 100 * sum(error == 0 for error in errors) / len(errors),
        "mean_inference_ms": mean(latency) if latency else None,
        "inference_fps": 1000 / mean(latency) if latency else None,
        "unmatched_ground_truth_frames": len(truth.keys() - predictions.keys()),
        "unmatched_prediction_frames": len(predictions.keys() - truth.keys()),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ground_truth", help="CSV có cột frame,count_gt")
    parser.add_argument("predictions", help="CSV frame log của ứng dụng")
    parser.add_argument("--smoothed", action="store_true", help="Đánh giá số đếm sau lọc median")
    parser.add_argument("--output", help="Tùy chọn ghi kết quả JSON")
    args = parser.parse_args()
    result = evaluate(args.ground_truth, args.predictions, args.smoothed)
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
