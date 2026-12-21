"""Build a YOLO dataset with conservative pseudo Head labels for COCO people.

Only COCO images where every Person ground-truth box contains exactly one
high-confidence YOLO26n Head prediction are retained. This avoids exposing
unlabeled Head instances as negatives in the ordinary YOLO classification loss.
Head boxes remain explicitly marked as pseudo-labels in the output manifest.
"""
import argparse
import csv
import os
import shutil
from pathlib import Path

import cv2
from ultralytics import YOLO


def read_person_boxes(path, width, height):
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5 or int(parts[0]) != 1:
            continue
        x, y, w, h = map(float, parts[1:])
        boxes.append(((x-w/2)*width, (y-h/2)*height,
                      (x+w/2)*width, (y+h/2)*height))
    return boxes


def contained(box, person, min_fraction=0.8):
    x1, y1, x2, y2 = box
    px1, py1, px2, py2 = person
    ix1, iy1, ix2, iy2 = max(x1, px1), max(y1, py1), min(x2, px2), min(y2, py2)
    area = max(0, ix2-ix1) * max(0, iy2-iy1)
    return area / max(1e-9, (x2-x1)*(y2-y1)) >= min_fraction


def yolo_box(cls, box, width, height):
    x1, y1, x2, y2 = box
    x1, x2 = max(0, x1), min(width, x2)
    y1, y2 = max(0, y1), min(height, y2)
    cx, cy = (x1+x2)/(2*width), (y1+y2)/(2*height)
    bw, bh = (x2-x1)/width, (y2-y1)/height
    return f"{cls} {cx:.8f} {cy:.8f} {bw:.8f} {bh:.8f}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--coco", type=Path, default=Path(".codex-build/datasets/coco_person_4_5_v1"))
    p.add_argument("--openimages", type=Path, default=Path(".codex-build/datasets/openimages_head_person_v3"))
    p.add_argument("--model", type=Path, default=Path(".codex-build/training_runs/yolo26n_person_transfer_weight_soup_v1/yolo26n_head_base_person_finetuned_alpha_0.25.pt"))
    p.add_argument("--output", type=Path, default=Path(".codex-build/datasets/openimages_coco_pseudo_head_v1"))
    p.add_argument("--confidence", type=float, default=0.8)
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--limit", type=int, default=0, help="Optional deterministic smoke limit.")
    a = p.parse_args()
    if a.output.exists() and any(a.output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {a.output}")
    if not a.model.is_file():
        raise FileNotFoundError(a.model)
    model = YOLO(str(a.model))
    coco_images = sorted((a.coco / "images/train").glob("*.jpg"))
    if a.limit:
        coco_images = coco_images[:a.limit]
    out_images, out_labels = a.output / "images/train", a.output / "labels/train"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)
    rows, totals = [], {"candidate_images": len(coco_images), "retained_images": 0,
                        "person_gt": 0, "pseudo_head": 0, "rejected_missing_or_ambiguous": 0}
    coco_labels = a.coco / "labels/train"
    for n, image_path in enumerate(coco_images, 1):
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Unreadable COCO image: {image_path}")
        h, w = image.shape[:2]
        person_boxes = read_person_boxes(coco_labels / f"{image_path.stem}.txt", w, h)
        if not person_boxes:
            continue
        result = model.predict(image, conf=a.confidence, imgsz=a.imgsz, verbose=False)[0]
        head = []
        if result.boxes is not None:
            for b in result.boxes:
                if int(b.cls.item()) == 0 and float(b.conf.item()) >= a.confidence:
                    head.append((b.xyxy[0].tolist(), float(b.conf.item())))
        assigned, used = [], set()
        valid = True
        for person in person_boxes:
            matches = [(score, i, box) for i, (box, score) in enumerate(head)
                       if i not in used and contained(box, person)]
            if len(matches) != 1:
                valid = False
                break
            score, idx, box = matches[0]
            used.add(idx)
            assigned.append((box, score))
        if not valid:
            totals["rejected_missing_or_ambiguous"] += 1
            continue
        label_lines = [yolo_box(0, box, w, h) for box, _ in assigned]
        label_lines += [yolo_box(1, box, w, h) for box in person_boxes]
        dst = out_images / image_path.name
        try:
            os.link(image_path, dst)
        except OSError:
            shutil.copy2(image_path, dst)
        (out_labels / f"{image_path.stem}.txt").write_text("\n".join(label_lines)+"\n", encoding="utf-8")
        rows.append({"image": image_path.name, "person_gt_boxes": len(person_boxes),
                     "pseudo_head_boxes": len(assigned), "min_pseudo_confidence": min(s for _, s in assigned),
                     "head_label_source": "pseudo YOLO26n, confidence >= configured threshold, >=80% box contained in Person GT"})
        totals["retained_images"] += 1
        totals["person_gt"] += len(person_boxes)
        totals["pseudo_head"] += len(assigned)
        if n % 100 == 0 or n == len(coco_images):
            print(f"Processed {n}/{len(coco_images)}; retained {totals['retained_images']}", flush=True)
    manifest = a.output / "pseudo_label_manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["image"])
        writer.writeheader(); writer.writerows(rows)
    oi = a.openimages
    # Merge Open Images ground-truth training samples with the retained COCO
    # pseudo-label subset; validation remains untouched Open Images ground truth.
    for split in ("images/train", "labels/train"):
        source_dir = oi / split
        destination_dir = a.output / split
        for src in source_dir.iterdir():
            dst = destination_dir / src.name
            if dst.exists():
                raise FileExistsError(f"Dataset filename collision: {dst}")
            try: os.link(src, dst)
            except OSError: shutil.copy2(src, dst)
    val_dir = a.output / "images/val"
    val_labels = a.output / "labels/val"
    val_dir.mkdir(parents=True, exist_ok=True); val_labels.mkdir(parents=True, exist_ok=True)
    for src in (oi / "images/val").glob("*"):
        try: os.link(src, val_dir / src.name)
        except OSError: shutil.copy2(src, val_dir / src.name)
    for src in (oi / "labels/val").glob("*.txt"):
        try: os.link(src, val_labels / src.name)
        except OSError: shutil.copy2(src, val_labels / src.name)
    (a.output / "dataset.yaml").write_text(
        f"path: {a.output.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
        "nc: 2\nnames: [head, person]\n", encoding="utf-8")
    import json
    (a.output / "preparation_summary.json").write_text(json.dumps(
        {"method": "pseudo Head only; retained COCO images require exactly one high-confidence Head inside each Person GT box; all other COCO images excluded to avoid unlabeled Head negatives", "confidence": a.confidence, "imgsz": a.imgsz, **totals}, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
