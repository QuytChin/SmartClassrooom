"""Prepare clean, aligned Open Images Head/Person labels for YOLO26n.

Images containing a target-class group-of box or depiction are excluded rather
than silently converting incomplete annotations to negatives. Occluded and
truncated real-object boxes are retained.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


CLASS_IDS = {"/m/04hgtk": 0, "/m/01g317": 1}  # Human head, Person
LICENSE_CC_BY_2 = "https://creativecommons.org/licenses/by/2.0/"
DATASET_URL = "https://storage.googleapis.com/openimages/web/download_v6.html"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _yolo_line(class_id, box):
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        return None
    center_x, center_y = round((x1 + x2) / 2, 8), round((y1 + y2) / 2, 8)
    width, height = round(x2 - x1, 8), round(y2 - y1, 8)
    # Decimal rounding can put an edge ~1e-8 beyond an image boundary. Nudge
    # only edge-touching boxes inward so every emitted YOLO box remains valid.
    width = min(width, max(0.0, 2 * center_x - 2e-8),
                max(0.0, 2 * (1 - center_x) - 2e-8))
    height = min(height, max(0.0, 2 * center_y - 2e-8),
                 max(0.0, 2 * (1 - center_y) - 2e-8))
    return f"{class_id} {center_x:.8f} {center_y:.8f} {width:.8f} {height:.8f}"


def _sanitize_yolo_line(line):
    """Repair tiny edge excursions caused by older decimal rounding."""
    parts = line.split()
    if len(parts) != 5:
        raise ValueError(f"Expected one YOLO box line, got: {line!r}")
    class_id = int(parts[0])
    center_x, center_y, width, height = map(float, parts[1:])
    if (class_id not in (0, 1) or not all(0 <= value <= 1
                                         for value in (center_x, center_y))
            or width <= 0 or height <= 0):
        raise ValueError(f"Invalid YOLO box line: {line!r}")
    width = min(width, max(0.0, 2 * center_x - 2e-8),
                max(0.0, 2 * (1 - center_x) - 2e-8))
    height = min(height, max(0.0, 2 * center_y - 2e-8),
                 max(0.0, 2 * (1 - center_y) - 2e-8))
    if width <= 0 or height <= 0:
        raise ValueError(f"Box collapsed while repairing boundary: {line!r}")
    return f"{class_id} {center_x:.8f} {center_y:.8f} {width:.8f} {height:.8f}"


def _selected_images(root, split):
    directory = Path(root) / "images" / split
    return {p.stem: p for p in directory.glob("*.jpg")}


def _load_allowed_metadata(path, selected_ids, split):
    """Return license-verified image metadata for the already selected files."""
    metadata = {}
    with Path(path).open("r", newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            image_id = row.get("ImageID", "")
            if image_id not in selected_ids:
                continue
            expected_subset = "validation" if split == "val" else split
            if row.get("Subset", expected_subset) != expected_subset:
                raise ValueError(f"Image {image_id} is in the wrong split.")
            metadata[image_id] = row
    missing = selected_ids - metadata.keys()
    if missing:
        raise ValueError(f"{len(missing)} selected image(s) lack source metadata.")
    wrong_license = [iid for iid, row in metadata.items()
                     if row.get("License") != LICENSE_CC_BY_2]
    return {iid: row for iid, row in metadata.items() if iid not in wrong_license}, wrong_license


def prepare_split(annotation_csv, source_root, output, split, allowed_image_ids=None):
    image_paths = _selected_images(source_root, split)
    if allowed_image_ids is not None:
        image_paths = {iid: path for iid, path in image_paths.items() if iid in allowed_image_ids}
    boxes = defaultdict(lambda: {0: [], 1: []})
    excluded = Counter()
    box_attrs = defaultdict(Counter)
    invalid_ids = set()
    group_or_depiction_ids = set()
    duplicate_boxes = 0

    with Path(annotation_csv).open("r", newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            image_id = row.get("ImageID", "")
            class_id = CLASS_IDS.get(row.get("LabelName"))
            if image_id not in image_paths or class_id is None:
                continue
            if row.get("IsGroupOf", "0") == "1" or row.get("IsDepiction", "0") == "1":
                group_or_depiction_ids.add(image_id)
                excluded["target_group_or_depiction_rows"] += 1
                continue
            try:
                box = tuple(float(row[key]) for key in ("XMin", "YMin", "XMax", "YMax"))
            except (KeyError, TypeError, ValueError):
                invalid_ids.add(image_id)
                excluded["malformed_box_rows"] += 1
                continue
            line = _yolo_line(class_id, box)
            if line is None:
                invalid_ids.add(image_id)
                excluded["invalid_box_rows"] += 1
                continue
            if line in boxes[image_id][class_id]:
                duplicate_boxes += 1
            else:
                boxes[image_id][class_id].append(line)
                box_attrs[image_id][f"class_{class_id}_occluded_{row.get('IsOccluded', '-1')}"] += 1
                box_attrs[image_id][f"class_{class_id}_truncated_{row.get('IsTruncated', '-1')}"] += 1

    image_dir = Path(output) / "images" / split
    label_dir = Path(output) / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    retained_attrs = Counter()
    for image_id, source in sorted(image_paths.items()):
        if image_id in group_or_depiction_ids:
            counts["excluded_group_or_depiction_images"] += 1
            continue
        if image_id in invalid_ids:
            counts["excluded_invalid_images"] += 1
            continue
        head, person = boxes[image_id][0], boxes[image_id][1]
        if not head or not person:
            counts["excluded_missing_class_images"] += 1
            continue
        destination = image_dir / source.name
        try:
            os.link(source, destination)
        except OSError:
            shutil.copy2(source, destination)
        (label_dir / f"{image_id}.txt").write_text(
            "\n".join(head + person) + "\n", encoding="utf-8"
        )
        counts["images"] += 1
        counts["head_boxes"] += len(head)
        counts["person_boxes"] += len(person)
        retained_attrs.update(box_attrs[image_id])

    counts["candidate_images"] = len(image_paths)
    counts["duplicate_boxes_removed"] = duplicate_boxes
    counts["excluded_target_group_or_depiction_rows"] = excluded["target_group_or_depiction_rows"]
    counts["excluded_invalid_box_rows"] = excluded["invalid_box_rows"] + excluded["malformed_box_rows"]
    counts["occluded_boxes_retained"] = sum(
        value for key, value in retained_attrs.items() if key.endswith("occluded_1")
    )
    counts["truncated_boxes_retained"] = sum(
        value for key, value in retained_attrs.items() if key.endswith("truncated_1")
    )
    counts["attribute_rows"] = dict(sorted(retained_attrs.items()))
    return dict(counts)


def _write_attribution(path, rows):
    fields = ["split", "ImageID", "License", "Author", "Title", "OriginalURL",
              "OriginalLandingURL", "AuthorProfileURL", "OriginalMD5"]
    with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def prepare(source_root, train_csv, val_csv, train_metadata_csv, val_metadata_csv, output):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    all_metadata = {}
    wrong_license = Counter()
    for split, path in (("train", train_metadata_csv), ("val", val_metadata_csv)):
        selected_ids = set(_selected_images(source_root, split))
        metadata, rejected = _load_allowed_metadata(path, selected_ids, split)
        all_metadata[split] = metadata
        wrong_license[split] = len(rejected)

    summary = {
        "source": "Open Images V6 train + official validation metadata used by the V6 release",
        "source_url": DATASET_URL,
        "download_date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "class_ids": {"0": "head (/m/04hgtk)", "1": "person (/m/01g317)"},
        "license_filter": LICENSE_CC_BY_2,
        "images_license_note": "Image license checked per source metadata; annotations are Google CC BY 4.0.",
        "train": prepare_split(train_csv, source_root, output, "train", set(all_metadata["train"])),
        "val": prepare_split(val_csv, source_root, output, "val", set(all_metadata["val"])),
        "rejected_license_images": dict(wrong_license),
        "annotation_sha256": {"train": sha256(train_csv), "val": sha256(val_csv)},
        "metadata_sha256": {"train": sha256(train_metadata_csv), "val": sha256(val_metadata_csv)},
    }
    attribution_rows = [
        {"split": split, **row}
        for split, metadata in all_metadata.items()
        for image_id, row in metadata.items()
        if (output / "images" / split / f"{image_id}.jpg").is_file()
    ]
    _write_attribution(output / "attribution_manifest.csv", attribution_rows)
    (output / "dataset.yaml").write_text(
        f"path: {output.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
        "nc: 2\nnames: [head, person]\n", encoding="utf-8"
    )
    (output / "preparation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(".codex-build/openimages_head_v2"))
    parser.add_argument("--train-csv", type=Path, default=Path("data/raw/oidv6-train-annotations-bbox.csv"))
    parser.add_argument("--val-csv", type=Path, default=Path("data/raw/oidv5-validation-annotations-bbox.csv"))
    parser.add_argument("--train-metadata-csv", type=Path,
                        default=Path("data/raw/oidv6-train-images-with-labels-with-rotation.csv"))
    parser.add_argument("--val-metadata-csv", type=Path,
                        default=Path("data/raw/oidv5-validation-images-with-rotation.csv"))
    parser.add_argument("--output", type=Path,
                        default=Path(".codex-build/datasets/openimages_head_person_v2"))
    args = parser.parse_args()
    result = prepare(args.source, args.train_csv, args.val_csv,
                     args.train_metadata_csv, args.val_metadata_csv, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
