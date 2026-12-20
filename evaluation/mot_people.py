"""Count visible pedestrians and static people in the official MOT17-09 preview."""
import csv
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import cv2

from evaluation.compare_detectors import compare


def main():
    video = Path("data/MOT17-09-DPM-raw.mp4")
    cap = cv2.VideoCapture(str(video))
    try:
        props = [cap.get(i) for i in (cv2.CAP_PROP_FRAME_COUNT, cv2.CAP_PROP_FPS,
                                      cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)]
        if props != [525, 30, 960, 540]:
            raise ValueError("Expected MOT17-09-DPM preview at 960x540, 525 frames, 30 FPS")
    finally:
        cap.release()
    with ZipFile("data/MOT17Labels.zip") as archive:
        lines = archive.read("train/MOT17-09-DPM/gt/gt.txt").decode().splitlines()
    counts = Counter(int(r[0]) for r in csv.reader(lines)
                     if int(r[7]) in (1, 7) and float(r[8]) > 0)
    folder = Path("outputs/mot09")
    folder.mkdir(parents=True, exist_ok=True)
    labels = folder / "counts.csv"
    if labels.exists() or (folder / "paired").exists():
        raise FileExistsError("Archive current MOT17 results before rerunning.")
    with labels.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "timestamp_seconds", "target", "count_gt", "ambiguous",
                         "lighting", "distance", "occlusion", "posture", "region"])
        for frame in range(1, 526, 30):
            writer.writerow([frame, (frame-1)/30, "visible_people", counts[frame], "false",
                             "daylight", "unknown", "mixed", "mixed", "0.0,0.0,1.0,1.0"])
    compare(video, labels, folder / "paired_person_v2")


if __name__ == "__main__":
    main()
