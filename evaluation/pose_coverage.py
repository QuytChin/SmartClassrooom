"""Run with python -m evaluation.pose_coverage from the project root."""
import argparse
import csv
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2

from demo_lop_hoc import PersonDetector
from orientation import landmarker, summarize, scan_heads


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-frame", action="store_true")
    parser.add_argument("--min-face-px", type=int, choices=(24, 32, 48), default=48)
    args = parser.parse_args()
    root = Path("data/SCUT_HEAD_Part_A")
    samples = (root / "ImageSets/Main/val.txt").read_text().split()
    path = Path("outputs/pose_coverage.csv" if args.full_frame else "outputs/pose_crops.csv")
    path.parent.mkdir(exist_ok=True)
    rows = []
    if args.min_face_px != 48:
        path = path.with_stem(f"{path.stem}_{args.min_face_px}")
    with PersonDetector() as model, landmarker(args.min_face_px) as detect:
        for sample in samples:
            image = cv2.imread(str(root / "JPEGImages" / f"{sample}.jpg"))
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            heads = model.process(rgb, confidence=.10, preprocess="original", imgsz=640)
            start = perf_counter()
            faces = detect(rgb) if args.full_frame else scan_heads(rgb, heads, detect)
            result = summarize(heads, faces, None)
            ms = (perf_counter() - start) * 1000
            rows.append(dict(sample=sample, heads=len(heads), usable=len(faces),
                             matched=result["matched_faces"], pose_ms=round(ms, 3)))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), {k: sum(r[k] for r in rows) for k in ("heads", "usable", "matched")})
    print("Images with matches", sum(r["matched"] > 0 for r in rows))
    print("Median ms", median(r["pose_ms"] for r in rows))


if __name__ == "__main__":
    main()
