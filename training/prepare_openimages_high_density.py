"""Add license-filtered, higher-density Open Images training samples locally.

The script reuses the locally cached Open Images annotations/metadata and the
existing project subset, downloads only new selected training images, then
builds a merged YOLO dataset without modifying existing data.
"""
import argparse
import collections
import csv
import hashlib
import json
import random
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import cv2
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.prepare_openimages_head_person import _sanitize_yolo_line, _yolo_line

CLASS_IDS = {"/m/04hgtk": 0, "/m/01g317": 1}
LICENSE = "https://creativecommons.org/licenses/by/2.0/"
SOURCE_URL = "https://storage.googleapis.com/openimages/web/download_v6.html"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_candidates(annotation_csv, metadata_csv, existing_root):
    existing_ids = {path.stem for split in ("train", "val")
                    for path in (Path(existing_root) / "images" / split).glob("*.jpg")}
    boxes = collections.defaultdict(lambda: {0: set(), 1: set()})
    invalid, grouped = set(), set()
    with Path(annotation_csv).open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            class_id = CLASS_IDS.get(row.get("LabelName"))
            if class_id is None:
                continue
            image_id = row["ImageID"]
            if image_id in existing_ids:
                continue
            if row.get("IsGroupOf") == "1" or row.get("IsDepiction") == "1":
                grouped.add(image_id)
                continue
            try:
                box = tuple(float(row[key]) for key in ("XMin", "YMin", "XMax", "YMax"))
            except (KeyError, TypeError, ValueError):
                invalid.add(image_id)
                continue
            x1, y1, x2, y2 = box
            if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                invalid.add(image_id)
                continue
            boxes[image_id][class_id].add(box)
    candidates = {
        image_id: per_class for image_id, per_class in boxes.items()
        if image_id not in invalid and image_id not in grouped
        and per_class[0] and 4 <= len(per_class[1]) <= 8
    }
    metadata = {}
    with Path(metadata_csv).open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            image_id = row.get("ImageID")
            if image_id in candidates and row.get("License") == LICENSE:
                metadata[image_id] = row
    return {image_id: (candidates[image_id], metadata[image_id])
            for image_id in candidates.keys() & metadata.keys()}


def _download(item):
    image_id, destination = item
    url = f"https://open-images-dataset.s3.amazonaws.com/train/{image_id}.jpg"
    request = urllib.request.Request(url, headers={"User-Agent": "SmartClassroom-research/1.0"})
    last_error = None
    for _ in range(3):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read()
            if not data.startswith(b"\xff\xd8"):
                raise ValueError("response was not JPEG")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
            if cv2.imread(str(destination)) is None:
                destination.unlink(missing_ok=True)
                raise ValueError("downloaded image could not be decoded")
            return image_id, None
        except Exception as error:
            last_error = str(error)
    return image_id, last_error


def prepare(annotation_csv, metadata_csv, existing_root, output, seed=2026, workers=8):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to replace non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    existing_root = Path(existing_root)
    candidates = discover_candidates(annotation_csv, metadata_csv, existing_root)
    pools = collections.defaultdict(list)
    for image_id, (per_class, metadata) in candidates.items():
        pools[len(per_class[1])].append((image_id, per_class, metadata))
    rng = random.Random(seed)
    chosen = []
    for count in sorted(pools):
        rng.shuffle(pools[count])
        chosen.extend(pools[count])
    download_dir = output / "_download_cache" / "images" / "train"
    destinations = {image_id: download_dir / f"{image_id}.jpg"
                    for image_id, _, _ in chosen}
    errors = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_download, (image_id, destination))
                   for image_id, destination in destinations.items()]
        for future in as_completed(futures):
            image_id, error = future.result()
            if error:
                errors.append({"ImageID": image_id, "error": error})
    successful_ids = {image_id for image_id, path in destinations.items() if path.is_file()}

    # Re-scan annotations for successful IDs so label order and exact source
    # rows are reproduced from the official CSV, not an intermediate cache.
    annotation_rows = collections.defaultdict(list)
    with Path(annotation_csv).open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            image_id = row.get("ImageID")
            class_id = CLASS_IDS.get(row.get("LabelName"))
            if image_id not in successful_ids or class_id is None:
                continue
            if row.get("IsGroupOf") == "1" or row.get("IsDepiction") == "1":
                continue
            try:
                box = tuple(float(row[key]) for key in ("XMin", "YMin", "XMax", "YMax"))
            except (KeyError, TypeError, ValueError):
                continue
            if all(0 <= value <= 1 for value in box) and box[0] < box[2] and box[1] < box[3]:
                annotation_rows[image_id].append((class_id, box, row))

    manifest = []
    for image_id in sorted(successful_ids):
        per_class = {0: [], 1: []}
        attrs = collections.Counter()
        for class_id, box, source_row in annotation_rows[image_id]:
            line = _yolo_line(class_id, box)
            if line not in per_class[class_id]:
                per_class[class_id].append(line)
                attrs[f"class_{class_id}_occluded_{source_row.get('IsOccluded', '-1')}"] += 1
                attrs[f"class_{class_id}_truncated_{source_row.get('IsTruncated', '-1')}"] += 1
        if not per_class[0] or not per_class[1]:
            raise RuntimeError(f"Selected image lost a class after annotation validation: {image_id}")
        label_path = output / "labels" / "train" / f"{image_id}.txt"
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text("\n".join(per_class[0] + per_class[1]) + "\n", encoding="utf-8")
        image_path = destinations[image_id]
        metadata = candidates[image_id][1]
        manifest.append({
            "split": "train", "ImageID": image_id, "License": metadata.get("License", ""),
            "Author": metadata.get("Author", ""), "Title": metadata.get("Title", ""),
            "OriginalURL": metadata.get("OriginalURL", ""),
            "OriginalLandingURL": metadata.get("OriginalLandingURL", ""),
            "AuthorProfileURL": metadata.get("AuthorProfileURL", ""),
            "OriginalMD5": metadata.get("OriginalMD5", ""),
            "head_boxes": len(per_class[0]), "person_boxes": len(per_class[1]),
            "image_sha256": sha256(image_path), "download_bytes": image_path.stat().st_size,
            "attributes": json.dumps(dict(attrs), sort_keys=True),
        })

    # Copy the previously cleaned dataset without altering it or its source.
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            source_dir = existing_root / kind / split
            dest_dir = output / kind / split
            dest_dir.mkdir(parents=True, exist_ok=True)
            for source in source_dir.glob("*"):
                destination = dest_dir / source.name
                if destination.exists():
                    raise RuntimeError(f"Unexpected source ID overlap: {source.name}")
                shutil.copy2(source, destination)
                if kind == "labels":
                    lines = destination.read_text(encoding="utf-8").splitlines()
                    destination.write_text(
                        "\n".join(_sanitize_yolo_line(line) for line in lines if line.strip()) + "\n",
                        encoding="utf-8",
                    )
    # Add new images/labels after copying the existing train split.
    for image_id in successful_ids:
        source = destinations[image_id]
        target = output / "images" / "train" / f"{image_id}.jpg"
        if target.exists():
            raise RuntimeError(f"Unexpected source ID overlap: {image_id}")
        source.replace(target)
    shutil.rmtree(output / "_download_cache")

    old_manifest_path = existing_root / "attribution_manifest.csv"
    old_rows = []
    if old_manifest_path.is_file():
        with old_manifest_path.open(newline="", encoding="utf-8-sig") as stream:
            old_rows = list(csv.DictReader(stream))
    fields = list(dict.fromkeys([*(key for row in old_rows for key in row),
                                 *(key for row in manifest for key in row)]))
    with (output / "attribution_manifest.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(old_rows + manifest)
    (output / "dataset.yaml").write_text(
        f"path: {output.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
        "nc: 2\nnames: [head, person]\n", encoding="utf-8")
    summary = {
        "source": "Open Images V6 official train split; existing cleaned local subset plus new high-density samples",
        "source_url": SOURCE_URL, "download_date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "image_license_filter": LICENSE, "annotation_license": "CC BY 4.0 (Google LLC)",
        "seed": seed, "class_ids": {"0": "head", "1": "person"},
        "existing_train_images": len(list((output / "images/train").glob("*.jpg"))) - len(successful_ids),
        "added_high_density_images": len(successful_ids),
        "person_count_histogram_added": dict(sorted(collections.Counter(
            row["person_boxes"] for row in manifest).items())),
        "failed_downloads": errors,
        "annotation_sha256": sha256(annotation_csv), "metadata_sha256": sha256(metadata_csv),
        "head_boxes_added": sum(row["head_boxes"] for row in manifest),
        "person_boxes_added": sum(row["person_boxes"] for row in manifest),
        "train_images_total": len(list((output / "images/train").glob("*.jpg"))),
        "val_images_total": len(list((output / "images/val").glob("*.jpg"))),
    }
    (output / "preparation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("data/raw/oidv6-train-annotations-bbox.csv"))
    parser.add_argument("--metadata", type=Path, default=Path("data/raw/oidv6-train-images-with-labels-with-rotation.csv"))
    parser.add_argument("--existing", type=Path, default=Path(".codex-build/datasets/openimages_head_person_v2"))
    parser.add_argument("--output", type=Path, default=Path(".codex-build/datasets/openimages_head_person_v3"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not args.annotations.is_file() or not args.metadata.is_file():
        parser.error("Local Open Images annotation and metadata CSVs are required.")
    print(json.dumps(prepare(args.annotations, args.metadata, args.existing,
                             args.output, args.seed, args.workers), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
