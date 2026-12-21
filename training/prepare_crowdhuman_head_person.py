"""Prepare clean, density-filtered CrowdHuman boxes as YOLO Head/Person data.

Images and annotations stay local. The converter rejects samples with ignored
crowd regions or uncertain head labels because Ultralytics has no ignore-region
mask and missing labels would be treated as detector negatives.
"""
import argparse
import csv
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

import cv2

from training.prepare_openimages_head_person import _sanitize_yolo_line, _yolo_line


def _pixel_xywh_to_yolo(box, width, height):
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        x, y, box_width, box_height = (float(value) for value in box)
    except (TypeError, ValueError):
        return None
    x2, y2 = x + box_width, y + box_height
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(width), x2), min(float(height), y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1 / width, y1 / height, x2 / width, y2 / height)


def parse_record(record, width, height, min_people=4, max_people=8):
    """Return class-ordered YOLO lines, or None for incomplete/unsafe samples."""
    ground_truth = record.get("gtboxes")
    if not isinstance(ground_truth, list):
        return None
    persons = []
    for item in ground_truth:
        if not isinstance(item, dict):
            return None
        if item.get("tag") == "mask":
            return None
        if item.get("tag") != "person":
            continue
        extra = item.get("extra") or {}
        head_attr = item.get("head_attr") or {}
        if extra.get("ignore", 0) or head_attr.get("ignore", 0) or head_attr.get("unsure", 0):
            return None
        persons.append(item)
    if not min_people <= len(persons) <= max_people:
        return None

    head_lines, person_lines = [], []
    for item in persons:
        head = _pixel_xywh_to_yolo(item.get("hbox"), width, height)
        person = _pixel_xywh_to_yolo(item.get("fbox"), width, height)
        # Keep only images where every accepted person has both reliable boxes.
        if head is None or person is None:
            return None
        head_lines.append(_sanitize_yolo_line(_yolo_line(0, head)))
        person_lines.append(_sanitize_yolo_line(_yolo_line(1, person)))
    return head_lines + person_lines


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(annotation_path, image_root, existing_root, output_root, min_people=4, max_people=8):
    annotation_path, image_root = Path(annotation_path), Path(image_root)
    existing_root, output_root = Path(existing_root), Path(output_root)
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"Refusing to replace non-empty output: {output_root}")
    image_by_stem = {}
    for path in image_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}:
            image_by_stem[path.stem] = path

    selected = []
    with annotation_path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid ODGT JSON on line {line_number}") from error
            image_id = Path(str(record.get("ID", ""))).stem
            image_path = image_by_stem.get(image_id)
            if not image_path:
                continue
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                continue
            height, width = image.shape[:2]
            labels = parse_record(record, width, height, min_people, max_people)
            if labels is not None:
                selected.append((image_id, image_path, labels, width, height))

    output_root.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            source_dir = existing_root / kind / split
            target_dir = output_root / kind / split
            target_dir.mkdir(parents=True, exist_ok=True)
            for source in source_dir.glob("*"):
                shutil.copy2(source, target_dir / source.name)

    existing_ids = {path.stem for split in ("train", "val")
                    for path in (output_root / "images" / split).glob("*")}
    manifest_rows = []
    added = 0
    for image_id, source, lines, width, height in selected:
        if image_id in existing_ids:
            continue
        image_target = output_root / "images" / "train" / f"{image_id}{source.suffix.lower()}"
        label_target = output_root / "labels" / "train" / f"{image_id}.txt"
        shutil.copy2(source, image_target)
        label_target.write_text("\n".join(lines) + "\n", encoding="utf-8")
        head_count = sum(line.startswith("0 ") for line in lines)
        person_count = sum(line.startswith("1 ") for line in lines)
        manifest_rows.append({
            "split": "train", "ImageID": image_id, "source_dataset": "CrowdHuman",
            "source_image": source.name, "image_sha256": _sha256(image_target),
            "width": width, "height": height, "head_boxes": head_count,
            "person_boxes": person_count,
        })
        added += 1

    manifest_path = output_root / "crowdhuman_attribution_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(manifest_rows[0]) if manifest_rows else
                                ["split", "ImageID", "source_dataset", "source_image",
                                 "image_sha256", "width", "height", "head_boxes", "person_boxes"])
        writer.writeheader()
        writer.writerows(manifest_rows)
    (output_root / "dataset.yaml").write_text(
        f"path: {output_root.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
        "nc: 2\nnames: [head, person]\n", encoding="utf-8")
    summary = {
        "source": "CrowdHuman official training images and annotation_train.odgt",
        "source_url": "https://www.crowdhuman.org/download",
        "terms": "Non-commercial research/education only; do not redistribute images.",
        "download_date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "annotation_sha256": _sha256(annotation_path),
        "min_people": min_people, "max_people": max_people,
        "selected_available_images": len(selected), "added_images": added,
        "head_boxes_added": sum(int(row["head_boxes"]) for row in manifest_rows),
        "person_boxes_added": sum(int(row["person_boxes"]) for row in manifest_rows),
        "total_train_images": len(list((output_root / "images" / "train").glob("*"))),
        "val_images": len(list((output_root / "images" / "val").glob("*"))),
        "ignore_policy": "Reject mask regions and any image with ignored/uncertain persons or incomplete head/body boxes.",
    }
    (output_root / "crowdhuman_preparation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--existing", type=Path, default=Path(".codex-build/datasets/openimages_head_person_v3"))
    parser.add_argument("--output", type=Path, default=Path(".codex-build/datasets/openimages_crowdhuman_head_person_v1"))
    parser.add_argument("--min-people", type=int, default=4)
    parser.add_argument("--max-people", type=int, default=8)
    args = parser.parse_args()
    if not args.annotations.is_file() or not args.images.is_dir():
        parser.error("CrowdHuman ODGT annotations and extracted image directory are required.")
    if args.min_people < 1 or args.max_people < args.min_people:
        parser.error("Person-count range is invalid.")
    print(json.dumps(prepare(args.annotations, args.images, args.existing, args.output,
                             args.min_people, args.max_people), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
