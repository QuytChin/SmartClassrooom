"""Prepare aligned Head/Person labels from the local CC BY Open Images subset."""
import argparse
import csv
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path


CLASS_IDS = {"/m/04hgtk": 0, "/m/01g317": 1}  # Human head, Person


def _yolo_line(class_id, box):
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        return None
    return f"{class_id} {(x1+x2)/2:.7f} {(y1+y2)/2:.7f} {x2-x1:.7f} {y2-y1:.7f}"


def _selected_images(root, split):
    directory = Path(root) / "images" / split
    return {p.stem: p for p in directory.glob("*.jpg")}


def prepare_split(annotation_csv, source_root, output, split):
    image_paths = _selected_images(source_root, split)
    boxes = defaultdict(list)
    with Path(annotation_csv).open("r", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            image_id = row.get("ImageID", "")
            class_id = CLASS_IDS.get(row.get("LabelName"))
            if image_id not in image_paths or class_id is None or row.get("IsGroupOf", "0") == "1":
                continue
            box = tuple(float(row[key]) for key in ("XMin", "YMin", "XMax", "YMax"))
            line = _yolo_line(class_id, box)
            if line and line not in boxes[(image_id, class_id)]:
                boxes[(image_id, class_id)].append(line)

    image_dir = Path(output) / "images" / split
    label_dir = Path(output) / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    counts = {"images": 0, "head_boxes": 0, "person_boxes": 0}
    for image_id, source in image_paths.items():
        head = boxes.get((image_id, 0), [])
        person = boxes.get((image_id, 1), [])
        # A missing class must not be represented by a negative label when the
        # source annotation only provides a different task/class subset.
        if not head or not person:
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
    return counts


def prepare(source_root, train_csv, val_csv, output):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "source": "Open Images V6 train + V5 validation, selected CC BY 2.0 head-image subset",
        "class_ids": {"0": "head (/m/04hgtk)", "1": "person (/m/01g317)"},
        "license_filter": "CC BY 2.0, inherited from source subset metadata filter",
        "train": prepare_split(train_csv, source_root, output, "train"),
        "val": prepare_split(val_csv, source_root, output, "val"),
    }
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
    parser.add_argument("--output", type=Path, default=Path(".codex-build/openimages_head_person_v1"))
    args = parser.parse_args()
    result = prepare(args.source, args.train_csv, args.val_csv, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
