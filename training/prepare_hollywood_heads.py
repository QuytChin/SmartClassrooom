"""Convert VGG Hollywood Heads frames/boxes into movie-disjoint YOLO splits."""
import argparse
import hashlib
import shutil
import zipfile
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path

from PIL import Image


EXPECTED_SHA256 = "a8427d1713801b98e8a7fc366ebed89c3fed534ed6e0dd523ba433253097e767"
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


def parse_annotations(text):
    samples = {}
    current_file = None
    current_boxes = []
    current_box = None

    def finish_box():
        if current_box is not None and "bbox" in current_box:
            current_boxes.append(current_box["bbox"])

    def finish_sample():
        nonlocal current_file, current_boxes, current_box
        finish_box()
        if current_file is not None:
            if current_file in samples:
                raise ValueError(f"Duplicate annotation file: {current_file}")
            samples[current_file] = current_boxes
        current_file = None
        current_boxes = []
        current_box = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line == "########## NEW FILE ##########":
            finish_sample()
        elif line.startswith("file:"):
            current_file = line.removeprefix("file:").strip()
            if not current_file.startswith("keyframes/"):
                raise ValueError(f"Unexpected annotation path: {current_file}")
        elif line.startswith("object:"):
            finish_box()
            current_box = {}
        elif line.startswith("bbox:") and current_box is not None:
            values = tuple(float(value.strip()) for value in line.removeprefix("bbox:").split(","))
            if len(values) != 4:
                raise ValueError(f"Invalid bbox: {line}")
            current_box["bbox"] = values
    finish_sample()
    return samples


def movie_key(filename):
    stem = Path(filename).stem
    if "-frame-" not in stem:
        raise ValueError(f"Cannot derive movie key from {filename}")
    return stem.rsplit("-frame-", 1)[0]


def assign_movie_splits(samples):
    groups = defaultdict(list)
    for filename in samples:
        groups[movie_key(filename)].append(filename)
    targets = {split: len(samples) * ratio for split, ratio in RATIOS.items()}
    assigned = {split: [] for split in RATIOS}
    counts = Counter()
    # Largest movies first; deterministic hash order breaks equal-size ties.
    movies = sorted(
        groups,
        key=lambda name: (-len(groups[name]), hashlib.sha256(name.encode("utf-8")).hexdigest()),
    )
    for movie in movies:
        split = min(RATIOS, key=lambda name: (counts[name] / targets[name], name))
        assigned[split].append(movie)
        counts[split] += len(groups[movie])
    movie_to_split = {movie: split for split, names in assigned.items() for movie in names}
    return {filename: movie_to_split[movie_key(filename)] for filename in samples}, assigned


def yolo_boxes(boxes, width, height):
    labels = []
    for x, y, box_width, box_height in boxes:
        x1, y1 = max(0.0, x), max(0.0, y)
        x2, y2 = min(float(width), x + box_width), min(float(height), y + box_height)
        if x2 <= x1 or y2 <= y1:
            continue
        center_x = (x1 + x2) / (2 * width)
        center_y = (y1 + y2) / (2 * height)
        norm_width, norm_height = (x2 - x1) / width, (y2 - y1) / height
        labels.append(f"0 {center_x:.7f} {center_y:.7f} {norm_width:.7f} {norm_height:.7f}")
    return labels


def prepare(archive: Path, output: Path):
    archive, output = Path(archive), Path(output)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError(f"Hollywood Heads SHA-256 mismatch: {digest}")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output is not empty: {output}")

    with zipfile.ZipFile(archive) as source:
        bad_member = source.testzip()
        if bad_member:
            raise ValueError(f"Corrupt ZIP member: {bad_member}")
        samples = parse_annotations(source.read("head-stats.annotation").decode("latin-1"))
        split_by_file, movies_by_split = assign_movie_splits(samples)
        result = {}
        for split in RATIOS:
            image_dir = output / "images" / split
            label_dir = output / "labels" / split
            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)
            box_count = 0
            for member, boxes in samples.items():
                if split_by_file[member] != split:
                    continue
                image_bytes = source.read(member)
                with Image.open(BytesIO(image_bytes)) as image:
                    width, height = image.size
                stem = Path(member).stem
                (image_dir / f"{stem}.png").write_bytes(image_bytes)
                labels = yolo_boxes(boxes, width, height)
                (label_dir / f"{stem}.txt").write_text(
                    "\n".join(labels) + ("\n" if labels else ""), encoding="utf-8"
                )
                box_count += len(labels)
            result[split] = {
                "images": sum(split_by_file[file] == split for file in samples),
                "boxes": box_count,
                "movies": len(movies_by_split[split]),
                "movie_ids": sorted(movies_by_split[split]),
            }

    yaml_path = output / "dataset.yaml"
    yaml_path.write_text(
        f"path: {output.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
        "nc: 1\nnames: [head]\n",
        encoding="utf-8",
    )
    (output / "split_manifest.txt").write_text(
        "VGG Hollywood Heads; deterministic movie-disjoint split.\n"
        "Train/val are eligible for model fitting and selection; test is held out.\n"
        + "\n".join(
            f"{split}: {len(movies_by_split[split])} movie groups; "
            f"{result[split]['images']} frames; {result[split]['boxes']} valid boxes"
            for split in RATIOS
        )
        + "\n",
        encoding="utf-8",
    )
    return result, yaml_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/raw/hollywood-heads.zip"))
    parser.add_argument("--output", type=Path, default=Path(".codex-build/hollywood_heads_v1"))
    args = parser.parse_args()
    counts, yaml_path = prepare(args.archive, args.output)
    for split, values in counts.items():
        print(f"{split}: {values['images']} frames, {values['boxes']} boxes, {values['movies']} movies")
    print(f"Dataset YAML: {yaml_path}")


if __name__ == "__main__":
    main()
