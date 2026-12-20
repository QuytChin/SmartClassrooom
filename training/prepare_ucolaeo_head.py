"""Convert UCO-LAEO frame-level head boxes into a show-disjoint YOLO dataset."""
import argparse
import json
import shutil
from pathlib import Path

from PIL import Image


SHOW_SPLITS = {"got": "train", "mr": "train", "sv": "val", "twd": "test"}


def parse_head_annotations(path: Path):
    """Return frame-indexed xyxy boxes; source frame indexes start at zero."""
    frames = []
    current = None
    expected_index = 1
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = raw.split()
        if not fields:
            continue
        if len(fields) == 1:
            try:
                frame_index = int(fields[0])
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: invalid frame index") from error
            if frame_index != expected_index:
                raise ValueError(f"{path}:{line_number}: expected frame {expected_index}, got {frame_index}")
            if current is not None:
                frames.append(current)
            current = []
            expected_index += 1
            continue
        if len(fields) < 4:
            raise ValueError(f"{path}:{line_number}: malformed head box")
        x1, y1, x2, y2 = map(int, fields[:4])
        if x2 > x1 and y2 > y1:
            current.append((x1, y1, x2, y2))
    if current is not None:
        frames.append(current)
    return frames


def yolo_lines(boxes, width, height):
    lines = []
    for x1, y1, x2, y2 in boxes:
        x1, x2 = max(0, x1), min(width, x2)
        y1, y2 = max(0, y1), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        lines.append(
            f"0 {(x1 + x2) / (2 * width):.7f} {(y1 + y2) / (2 * height):.7f} "
            f"{(x2 - x1) / width:.7f} {(y2 - y1) / height:.7f}"
        )
    return lines


def prepare(source_root: Path, output: Path):
    frame_root = source_root / "frames"
    annotation_root = source_root / "annotations" / "annotations_head"
    if not frame_root.is_dir() or not annotation_root.is_dir():
        raise FileNotFoundError("Expected UCO-LAEO frames/ and annotations/annotations_head/")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    totals = {split: {"videos": set(), "images": 0, "boxes": 0} for split in ("train", "val", "test")}
    excluded_mismatches = []
    for annotation in sorted(annotation_root.glob("*_heads.txt")):
        clip = annotation.name.removesuffix("_heads.txt").lower()
        prefix = next((key for key in SHOW_SPLITS if clip.startswith(key)), None)
        if prefix is None:
            raise ValueError(f"Unknown UCO-LAEO clip ID: {clip}")
        split = SHOW_SPLITS[prefix]
        frame_dir = frame_root / clip
        if not frame_dir.is_dir():
            raise FileNotFoundError(frame_dir)
        boxes_by_frame = parse_head_annotations(annotation)
        images = sorted(frame_dir.glob("*.jpg"))
        if len(images) != len(boxes_by_frame):
            # The release warns that some frame/annotation pairs may be misaligned.
            # Exclude the full clip instead of guessing an offset.
            excluded_mismatches.append({"clip": clip, "images": len(images), "annotation_frames": len(boxes_by_frame)})
            continue
        image_dir = output / "images" / split
        label_dir = output / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        totals[split]["videos"].add(clip)
        for image_path, boxes in zip(images, boxes_by_frame):
            # Empty labels can be legitimate frames with no visible heads.
            with Image.open(image_path) as image:
                width, height = image.size
            labels = yolo_lines(boxes, width, height)
            stem = f"U_{clip}_{image_path.stem}"
            shutil.copyfile(image_path, image_dir / f"{stem}.jpg")
            (label_dir / f"{stem}.txt").write_text("\n".join(labels) + ("\n" if labels else ""), encoding="utf-8")
            totals[split]["images"] += 1
            totals[split]["boxes"] += len(labels)
    counts = {
        split: {**values, "videos": sorted(values["videos"])}
        for split, values in totals.items()
    }
    (output / "dataset.yaml").write_text(
        f"path: {output.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnc: 1\nnames: [head]\n",
        encoding="utf-8",
    )
    summary = {"splits": counts, "excluded_frame_annotation_mismatches": excluded_mismatches}
    (output / "preparation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    counts["excluded_frame_annotation_mismatches"] = excluded_mismatches
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(".codex-build/ucolaeo/ucolaeodb"))
    parser.add_argument("--output", type=Path, default=Path(".codex-build/ucolaeo_head_v1"))
    args = parser.parse_args()
    counts = prepare(args.source, args.output)
    for split in ("train", "val", "test"):
        values = counts[split]
        print(f"{split}: {values['images']} frames, {values['boxes']} boxes, {len(values['videos'])} clips")
    print(f"Excluded frame/annotation mismatches: {len(counts['excluded_frame_annotation_mismatches'])}")


if __name__ == "__main__":
    main()
