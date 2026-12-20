"""Select a blind subset of frame numbers for a later annotation pass."""
import argparse
import csv
import random
from math import ceil
from pathlib import Path
import sys


def sample_frames(labels_path, fraction=.20, seed=2026):
    if not 0 < fraction <= 1:
        raise ValueError("fraction phải lớn hơn 0 và không quá 1.")
    with Path(labels_path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "frame" not in reader.fieldnames:
            raise ValueError("CSV nhãn phải có cột frame.")
        rows = list(reader)
    if any((row.get("annotation_status") or "").strip().lower() == "incomplete" for row in rows):
        raise ValueError("Không lấy mẫu từ lượt gán nhãn chưa hoàn tất.")
    frames = []
    for row in rows:
        raw = (row.get("frame") or "").strip()
        if not raw:
            continue  # Ignore the complete-session marker; count is never read or copied.
        frame = int(raw)
        if frame < 1 or frame in frames:
            raise ValueError("Frame phải dương và duy nhất.")
        frames.append(frame)
    if not frames:
        raise ValueError("Không có frame để lấy mẫu.")
    count = min(len(frames), max(1, ceil(len(frames) * fraction)))
    return sorted(random.Random(seed).sample(frames, count))


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path, help="CSV lượt đầu; count không được ghi vào file xuất")
    parser.add_argument("output", type=Path, help="CSV chỉ gồm danh sách frame, tạo mới")
    parser.add_argument("--fraction", type=float, default=.20)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    try:
        frames = sample_frames(args.labels, args.fraction, args.seed)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["frame"])
            writer.writerows((frame,) for frame in frames)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Đã chọn {len(frames)} / số frame đã gán nhãn. Seed: {args.seed}.")


if __name__ == "__main__":
    main()
