"""Select and download a small held-out, annotated Open Images Head/Person set.

Selection uses official Open Images test annotations and per-image CC BY 2.0
metadata. It keeps non-depiction occluded/truncated objects, excludes any image
with a target group-of/depiction/invalid box, and balances Person counts of 4/5.
"""
import argparse
import collections
import csv
import hashlib
import json
import random
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.prepare_openimages_head_person import _yolo_line

CLASS_IDS = {"/m/04hgtk": 0, "/m/01g317": 1}
LICENSE_CC_BY_2 = "https://creativecommons.org/licenses/by/2.0/"
DATASET_URL = "https://storage.googleapis.com/openimages/web/download_v6.html"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_candidates(annotation_csv, metadata_csv):
    metadata = {}
    with Path(metadata_csv).open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if (row.get("Subset") == "test"
                    and row.get("License") == LICENSE_CC_BY_2):
                metadata[row["ImageID"]] = row

    boxes = collections.defaultdict(lambda: {0: [], 1: []})
    excluded = collections.Counter()
    invalid_ids, group_or_depiction_ids = set(), set()
    with Path(annotation_csv).open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            class_id = CLASS_IDS.get(row.get("LabelName"))
            if class_id is None:
                continue
            image_id = row["ImageID"]
            if image_id not in metadata:
                continue
            if row.get("IsGroupOf") == "1" or row.get("IsDepiction") == "1":
                group_or_depiction_ids.add(image_id)
                excluded["group_or_depiction_rows"] += 1
                continue
            try:
                box = tuple(float(row[key]) for key in ("XMin", "YMin", "XMax", "YMax"))
            except (KeyError, TypeError, ValueError):
                invalid_ids.add(image_id)
                excluded["malformed_rows"] += 1
                continue
            x1, y1, x2, y2 = box
            if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                invalid_ids.add(image_id)
                excluded["invalid_rows"] += 1
                continue
            boxes[image_id][class_id].append((box, row))

    candidates = {4: [], 5: []}
    for image_id, per_class in boxes.items():
        if image_id in group_or_depiction_ids or image_id in invalid_ids:
            continue
        if not per_class[0] or not per_class[1]:
            continue
        person_count = len(per_class[1])
        if person_count in candidates:
            candidates[person_count].append((image_id, per_class, metadata[image_id]))
    return candidates, excluded


def _download_one(item):
    image_id, destination = item
    if destination.is_file() and cv2.imread(str(destination)) is not None:
        return image_id, None
    url = f"https://open-images-dataset.s3.amazonaws.com/test/{image_id}.jpg"
    request = urllib.request.Request(url, headers={"User-Agent": "SmartClassroom-research/1.0"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read()
            if not data.startswith(b"\xff\xd8"):
                raise ValueError("download is not a JPEG")
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                destination.write_bytes(data)
            image = cv2.imread(str(destination), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("OpenCV could not decode downloaded JPEG")
            return image_id, None
        except Exception as error:  # retain a failed ID in the summary, try next candidate
            if attempt == 2:
                return image_id, str(error)
    return image_id, "download failed"


def select_and_download(annotation_csv, metadata_csv, output, per_count=50, seed=2026, workers=4):
    if per_count < 1 or workers < 1:
        raise ValueError("per_count and workers must be positive")
    output = Path(output)
    image_dir, label_dir = output / "images" / "test", output / "labels" / "test"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    candidates, excluded = read_candidates(annotation_csv, metadata_csv)
    rng = random.Random(seed)
    chosen = {}
    for person_count in (4, 5):
        pool = candidates[person_count]
        rng.shuffle(pool)
        successes = []
        failed = []
        by_id = {row[0]: row for row in pool}
        batch_size = max(workers, min(per_count, workers * 4))
        for start in range(0, len(pool), batch_size):
            batch = pool[start:start + batch_size]
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(_download_one, (row[0], image_dir / f"{row[0]}.jpg"))
                           for row in batch]
                for future in as_completed(futures):
                    image_id, error = future.result()
                    if error:
                        failed.append({"image_id": image_id, "error": error})
                    else:
                        successes.append(by_id[image_id])
            if len(successes) >= per_count:
                break
        if len(successes) < per_count:
            raise RuntimeError(
                f"Only downloaded {len(successes)}/{per_count} images with {person_count} people."
            )
        # Batches may overshoot the target when multiple downloads finish in
        # parallel. Keep the first successful items in the seeded pool order.
        chosen[person_count] = successes[:per_count]

    attribution = []
    box_attrs = collections.Counter()
    selected_ids = set()
    for person_count, rows in chosen.items():
        for image_id, per_class, metadata in rows:
            selected_ids.add(image_id)
            label_lines = []
            for class_id in (0, 1):
                for box, source_row in per_class[class_id]:
                    x1, y1, x2, y2 = box
                    label_lines.append(_yolo_line(class_id, box))
                    for field in ("IsOccluded", "IsTruncated", "IsInside"):
                        box_attrs[f"class_{class_id}_{field.lower()}_{source_row.get(field, '-1')}"] += 1
            label_path = label_dir / f"{image_id}.txt"
            label_path.write_text("\n".join(label_lines) + "\n", encoding="utf-8")
            image_path = image_dir / f"{image_id}.jpg"
            attribution.append({
                "split": "test", "ImageID": image_id,
                "person_count_gt": person_count,
                "head_count_gt": len(per_class[0]),
                "License": metadata.get("License", ""),
                "Author": metadata.get("Author", ""),
                "Title": metadata.get("Title", ""),
                "OriginalURL": metadata.get("OriginalURL", ""),
                "OriginalLandingURL": metadata.get("OriginalLandingURL", ""),
                "AuthorProfileURL": metadata.get("AuthorProfileURL", ""),
                "OriginalMD5": metadata.get("OriginalMD5", ""),
                "download_sha256": sha256(image_path),
                "download_bytes": image_path.stat().st_size,
            })

    # A prior interrupted/overshooting run may have left extra files behind.
    # The evaluator walks the directories, so enforce exact manifest membership.
    for path in image_dir.glob("*"):
        if path.is_file() and path.stem not in selected_ids:
            path.unlink()
    for path in label_dir.glob("*"):
        if path.is_file() and path.stem not in selected_ids:
            path.unlink()

    manifest_path = output / "attribution_manifest.csv"
    fields = list(attribution[0])
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted(attribution, key=lambda row: row["ImageID"]))
    summary = {
        "source": "Open Images official test split; boxes file linked from the V6 download page",
        "source_url": DATASET_URL,
        "download_date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "image_license_filter": LICENSE_CC_BY_2,
        "annotation_license": "CC BY 4.0 (Google LLC)",
        "class_ids": {"0": "head (/m/04hgtk)", "1": "person (/m/01g317)"},
        "selection": {"person_count_per_image": [4, 5], "images_per_person_count": per_count,
                      "seed": seed, "excluded_any_target_group_of_depiction_or_invalid": True},
        "counts": {"images": len(attribution),
                   "head_boxes": sum(row["head_count_gt"] for row in attribution),
                   "person_boxes": sum(row["person_count_gt"] for row in attribution),
                   "person_count_4_images": sum(row["person_count_gt"] == 4 for row in attribution),
                   "person_count_5_images": sum(row["person_count_gt"] == 5 for row in attribution)},
        "box_attributes": dict(sorted(box_attrs.items())),
        "candidate_exclusions": dict(excluded),
        "sha256": {"annotations": sha256(annotation_csv), "metadata": sha256(metadata_csv)},
        "test_image_ids": sorted(selected_ids),
        "note": "Public still-image evaluation only; not classroom-camera or video accuracy.",
    }
    (output / "preparation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output / "dataset.yaml").write_text(
        f"path: {output.resolve().as_posix()}\ntest: images/test\n"
        "nc: 2\nnames: [head, person]\n", encoding="utf-8"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path,
                        default=Path(".codex-build/datasets/openimages_v6_test/source/test-annotations-bbox.csv"))
    parser.add_argument("--metadata", type=Path,
                        default=Path(".codex-build/datasets/openimages_v6_test/source/test-images-with-rotation.csv"))
    parser.add_argument("--output", type=Path,
                        default=Path(".codex-build/datasets/openimages_head_person_test_v1"))
    parser.add_argument("--per-person-count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    result = select_and_download(args.annotations, args.metadata, args.output,
                                 args.per_person_count, args.seed, args.workers)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
