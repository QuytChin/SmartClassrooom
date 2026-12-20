"""Download Open Images head-box subsets and convert them to YOLO labels."""
import argparse
import csv
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from PIL import Image

HEAD_CLASS = "/m/04hgtk"
# The official downloader uses the public Open Images S3 bucket. The older
# storage.googleapis.com bucket endpoint now returns 403 for these image IDs.
IMAGE_BASE = "https://open-images-dataset.s3.amazonaws.com"
ALLOWED_LICENSES = {"https://creativecommons.org/licenses/by/2.0"}


def read_head_boxes(annotation_csv: Path, limit: int, seed: int):
    by_image = {}
    with annotation_csv.open("r", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row.get("LabelName") != HEAD_CLASS:
                continue
            if row.get("IsGroupOf", "0") == "1":
                continue
            image_id = row["ImageID"]
            box = tuple(float(row[key]) for key in ("XMin", "YMin", "XMax", "YMax"))
            if not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
                continue
            rounded = tuple(round(value, 7) for value in box)
            current = by_image.setdefault(image_id, [])
            if rounded not in current:
                current.append(rounded)
    all_images = len(by_image)
    if limit:
        image_ids = sorted(
            by_image,
            key=lambda image_id: hashlib.sha256(f"{seed}:{image_id}".encode()).hexdigest(),
        )[:limit]
        by_image = {image_id: by_image[image_id] for image_id in image_ids}
    return by_image, all_images


def download_one(image_id, source_split, image_dir, timeout=30):
    destination = image_dir / f"{image_id}.jpg"
    if destination.is_file() and destination.stat().st_size > 0:
        try:
            with Image.open(destination) as image:
                image.verify()
            return image_id, True, "cached"
        except Exception:
            destination.unlink(missing_ok=True)
    url = f"{IMAGE_BASE}/{source_split}/{image_id}.jpg"
    last_error = "download failed"
    for attempt in range(3):
        temporary = destination.with_suffix(".jpg.part")
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            temporary.write_bytes(response.content)
            with Image.open(temporary) as image:
                image.verify()
            os.replace(temporary, destination)
            return image_id, True, "downloaded"
        except Exception as error:
            temporary.unlink(missing_ok=True)
            last_error = f"{type(error).__name__}: {error}"
            if attempt < 2:
                time.sleep(0.5 * (attempt + 1))
    return image_id, False, last_error


def convert_boxes(boxes):
    lines = []
    for x1, y1, x2, y2 in boxes:
        width, height = x2 - x1, y2 - y1
        lines.append(f"0 {(x1+x2)/2:.7f} {(y1+y2)/2:.7f} {width:.7f} {height:.7f}")
    return lines


def read_allowed_image_ids(metadata_csv: Path):
    allowed = set()
    with Path(metadata_csv).open("r", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            license_url = row.get("License", "").strip().rstrip("/")
            if license_url in ALLOWED_LICENSES:
                allowed.add(row["ImageID"])
    return allowed


def prepare_split(annotation_csv, metadata_csv, source_split, yolo_split,
                  output, limit, seed, workers):
    boxes, all_images = read_head_boxes(annotation_csv, 0, seed)
    allowed_ids = read_allowed_image_ids(metadata_csv)
    boxes = {image_id: image_boxes for image_id, image_boxes in boxes.items()
             if image_id in allowed_ids}
    licensed_images = len(boxes)
    if limit:
        selected = sorted(
            boxes,
            key=lambda image_id: hashlib.sha256(f"{seed}:{image_id}".encode()).hexdigest(),
        )[:limit]
        boxes = {image_id: boxes[image_id] for image_id in selected}
    image_dir = output / "images" / yolo_split
    label_dir = output / "labels" / yolo_split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    downloaded, failed = [], []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        tasks = [executor.submit(download_one, image_id, source_split, image_dir)
                 for image_id in boxes]
        for index, task in enumerate(as_completed(tasks), 1):
            image_id, ok, detail = task.result()
            if ok:
                downloaded.append(image_id)
                (label_dir / f"{image_id}.txt").write_text(
                    "\n".join(convert_boxes(boxes[image_id])) + "\n", encoding="utf-8"
                )
            else:
                failed.append({"image_id": image_id, "error": detail})
            if index % 100 == 0 or index == len(tasks):
                print(f"{yolo_split}: downloaded/checked {index}/{len(tasks)}", flush=True)
    return {
        "source_split": source_split,
        "annotation_csv": str(annotation_csv),
        "metadata_csv": str(metadata_csv),
        "candidate_images": all_images,
        "allowed_license_images": licensed_images,
        "requested_images": len(boxes),
        "downloaded_images": len(downloaded),
        "valid_head_boxes": sum(len(boxes[image_id]) for image_id in downloaded),
        "failed_images": failed,
    }


def prepare(train_csv, train_metadata, val_csv, val_metadata, output,
            train_limit, val_limit, seed, workers):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    train = prepare_split(
        Path(train_csv), Path(train_metadata), "train", "train", output,
        train_limit, seed, workers,
    )
    val = prepare_split(
        Path(val_csv), Path(val_metadata), "validation", "val", output,
        val_limit, seed, workers,
    )
    yaml_path = output / "dataset.yaml"
    yaml_path.write_text(
        f"path: {output.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
        "nc: 1\nnames: [head]\n",
        encoding="utf-8",
    )
    summary = {"class_mid": HEAD_CLASS, "seed": seed, "train": train, "val": val}
    (output / "preparation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary, yaml_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, default=Path("data/raw/oidv6-train-annotations-bbox.csv"))
    parser.add_argument("--train-metadata", type=Path, default=Path("data/raw/oidv6-train-images-with-labels-with-rotation.csv"))
    parser.add_argument("--val-csv", type=Path, default=Path("data/raw/oidv5-validation-annotations-bbox.csv"))
    parser.add_argument("--val-metadata", type=Path, default=Path("data/raw/oidv5-validation-images-with-rotation.csv"))
    parser.add_argument("--output", type=Path, default=Path(".codex-build/openimages_head_v1"))
    parser.add_argument("--train-limit", type=int, default=0, help="0 keeps every labeled train image")
    parser.add_argument("--val-limit", type=int, default=0, help="0 keeps every labeled validation image")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.train_limit < 0 or args.val_limit < 0 or args.workers < 1:
        parser.error("Limits must be non-negative and workers must be positive")
    summary, yaml_path = prepare(
        args.train_csv, args.train_metadata, args.val_csv, args.val_metadata, args.output,
        args.train_limit, args.val_limit, args.seed, args.workers,
    )
    print(json.dumps({key: {k: v for k, v in value.items() if k != "failed_images"}
                      for key, value in summary.items() if key in ("train", "val")}, indent=2))
    print(f"Dataset YAML: {yaml_path}")


if __name__ == "__main__":
    main()
