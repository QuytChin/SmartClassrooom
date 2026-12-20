"""Prepare an independent high-density Head/Person validation subset locally."""
import argparse
import collections
import csv
import hashlib
import json
import random
import shutil
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.prepare_openimages_head_person import (
    LICENSE_CC_BY_2, _sanitize_yolo_line, _yolo_line, sha256,
)

CLASS_IDS = {"/m/04hgtk": 0, "/m/01g317": 1}


def read_candidates(annotation_csv, metadata_csv, existing_root):
    existing = {path.stem for split in ("train", "val")
                for path in (Path(existing_root) / "images" / split).glob("*.jpg")}
    boxes = collections.defaultdict(lambda: {0: [], 1: []})
    rejected = set()
    with Path(annotation_csv).open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            image_id = row.get("ImageID", "")
            if image_id in existing:
                continue
            class_id = CLASS_IDS.get(row.get("LabelName"))
            if class_id is None:
                continue
            if row.get("IsGroupOf") == "1" or row.get("IsDepiction") == "1":
                rejected.add(image_id)
                continue
            try:
                box = tuple(float(row[key]) for key in ("XMin", "YMin", "XMax", "YMax"))
            except (KeyError, TypeError, ValueError):
                rejected.add(image_id)
                continue
            if not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
                rejected.add(image_id)
                continue
            boxes[image_id][class_id].append((box, row))
    candidate_ids = {image_id for image_id, per_class in boxes.items()
                     if image_id not in rejected and per_class[0]
                     and len(per_class[1]) in (4, 5)}
    metadata = {}
    with Path(metadata_csv).open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            image_id = row.get("ImageID", "")
            if image_id in candidate_ids and row.get("License") == LICENSE_CC_BY_2:
                metadata[image_id] = row
    return {image_id: (boxes[image_id], metadata[image_id])
            for image_id in candidate_ids & metadata.keys()}


def download(image_id, destination):
    url = f"https://open-images-dataset.s3.amazonaws.com/validation/{image_id}.jpg"
    request = urllib.request.Request(url, headers={"User-Agent": "SmartClassroom-research/1.0"})
    error = None
    for _ in range(3):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read()
            if not data.startswith(b"\xff\xd8"):
                raise ValueError("not a JPEG")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
            if cv2.imread(str(destination)) is None:
                destination.unlink(missing_ok=True)
                raise ValueError("undecodable JPEG")
            return image_id, None
        except Exception as exc:
            error = str(exc)
    return image_id, error


def prepare(annotation_csv, metadata_csv, existing_root, output, seed=2026, workers=4):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to replace non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    existing_root = Path(existing_root)
    candidates = read_candidates(annotation_csv, metadata_csv, existing_root)
    existing_rows = []
    base_counts = collections.Counter()
    for path in sorted((existing_root / "labels" / "val").glob("*.txt")):
        lines = path.read_text(encoding="utf-8").splitlines()
        people = sum(line.startswith("1 ") for line in lines)
        if people in (4, 5):
            head_count = sum(line.startswith("0 ") for line in lines)
            base_counts[people] += 1
            existing_rows.append((path.stem, people, head_count))
    pools = {4: [], 5: []}
    for image_id, (per_class, metadata) in candidates.items():
        pools[len(per_class[1])].append((image_id, per_class, metadata))
    rng = random.Random(seed)
    chosen = []
    for count in (4, 5):
        rng.shuffle(pools[count])
        chosen.extend(pools[count])

    cache = output / "_download_cache" / "images" / "val"
    errors = []
    cache_paths = {image_id: cache / f"{image_id}.jpg" for image_id, _, _ in chosen}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(download, image_id, path)
                   for image_id, path in cache_paths.items()]
        for future in as_completed(futures):
            image_id, error = future.result()
            if error:
                errors.append({"ImageID": image_id, "error": error})
    successful = {image_id for image_id, path in cache_paths.items() if path.is_file()}
    image_dir, label_dir = output / "images" / "val", output / "labels" / "val"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for image_id, person_count, head_count in existing_rows:
        shutil.copy2(existing_root / "images/val" / f"{image_id}.jpg", image_dir / f"{image_id}.jpg")
        shutil.copy2(existing_root / "labels/val" / f"{image_id}.txt", label_dir / f"{image_id}.txt")
        manifest.append({"ImageID": image_id, "split": "validation", "License": LICENSE_CC_BY_2,
                         "head_count_gt": head_count, "person_count_gt": person_count,
                         "source_subset": "existing Open Images validation subset"})
    new_count = collections.Counter()
    for image_id, per_class, metadata in chosen:
        if image_id not in successful:
            continue
        new_count[len(per_class[1])] += 1
        lines = [_yolo_line(cls, box) for cls in (0, 1) for box, _ in per_class[cls]]
        label_dir.joinpath(f"{image_id}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        cache_paths[image_id].replace(image_dir / f"{image_id}.jpg")
        manifest.append({"ImageID": image_id, "split": "validation", "License": metadata.get("License", ""),
                         "Author": metadata.get("Author", ""), "Title": metadata.get("Title", ""),
                         "OriginalURL": metadata.get("OriginalURL", ""),
                         "OriginalLandingURL": metadata.get("OriginalLandingURL", ""),
                         "AuthorProfileURL": metadata.get("AuthorProfileURL", ""),
                         "OriginalMD5": metadata.get("OriginalMD5", ""),
                         "head_count_gt": len(per_class[0]), "person_count_gt": len(per_class[1]),
                         "image_sha256": sha256(image_dir / f"{image_id}.jpg"),
                         "source_subset": "new Open Images official validation image"})
    for label_path in label_dir.glob("*.txt"):
        lines = label_path.read_text(encoding="utf-8").splitlines()
        label_path.write_text(
            "\n".join(_sanitize_yolo_line(line) for line in lines if line.strip()) + "\n",
            encoding="utf-8",
        )
    shutil.rmtree(output / "_download_cache")
    fields = list(dict.fromkeys(key for row in manifest for key in row))
    with (output / "attribution_manifest.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest)
    (output / "dataset.yaml").write_text(
        f"path: {output.resolve().as_posix()}\nval: images/val\nnc: 2\nnames: [head, person]\n",
        encoding="utf-8")
    summary = {
        "source_url": "https://storage.googleapis.com/openimages/web/download_v6.html",
        "split": "official Open Images validation; no test images used",
        "download_date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "license_filter": LICENSE_CC_BY_2, "annotation_license": "CC BY 4.0 (Google LLC)",
        "existing_images": len(existing_rows), "new_images_downloaded": len(successful),
        "new_person_count_histogram": dict(sorted(new_count.items())),
        "images_by_person_count": dict(sorted(collections.Counter(
            row["person_count_gt"] for row in manifest).items())),
        "images": len(manifest), "head_boxes": sum(row["head_count_gt"] for row in manifest),
        "person_boxes": sum(row["person_count_gt"] for row in manifest),
        "failed_downloads": errors, "seed": seed,
        "annotation_sha256": sha256(annotation_csv), "metadata_sha256": sha256(metadata_csv),
    }
    (output / "preparation_summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                                      encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("data/raw/oidv5-validation-annotations-bbox.csv"))
    parser.add_argument("--metadata", type=Path, default=Path("data/raw/oidv5-validation-images-with-rotation.csv"))
    parser.add_argument("--existing", type=Path, default=Path(".codex-build/datasets/openimages_head_person_v2"))
    parser.add_argument("--output", type=Path, default=Path(".codex-build/datasets/openimages_target_val_v1"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(prepare(args.annotations, args.metadata, args.existing,
                             args.output, args.seed, args.workers), indent=2))


if __name__ == "__main__":
    main()
