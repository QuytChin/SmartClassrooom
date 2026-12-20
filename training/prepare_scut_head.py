"""Prepare the local academic-only SCUT Part A train/val splits for YOLO."""
import argparse
import hashlib
import shutil
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

EXPECTED_SHA256 = "2a1a0e2a588b10248456fa24abd483d8655aadddbe17628e319cb5e7216a61c9"
PREFIX = "SCUT_HEAD_Part_A/"


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def convert_annotation(xml_bytes, fallback_size=None):
    root = ET.fromstring(xml_bytes)
    width = float(root.findtext("size/width", "0"))
    height = float(root.findtext("size/height", "0"))
    if (width <= 0 or height <= 0) and fallback_size:
        width, height = map(float, fallback_size)
    if width <= 0 or height <= 0:
        raise ValueError("XML thiếu kích thước ảnh hợp lệ.")
    labels = []
    for item in root.findall("object"):
        bounds = item.find("bndbox")
        if bounds is None:
            continue
        x1, y1, x2, y2 = (float(bounds.findtext(key, "nan"))
                          for key in ("xmin", "ymin", "xmax", "ymax"))
        x1, x2 = max(0, min(width, x1)), max(0, min(width, x2))
        y1, y2 = max(0, min(height, y1)), max(0, min(height, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        labels.append(f"0 {(x1+x2)/(2*width):.7f} {(y1+y2)/(2*height):.7f} "
                      f"{(x2-x1)/width:.7f} {(y2-y1)/height:.7f}")
    return "\n".join(labels) + ("\n" if labels else "")


def prepare(archive, output, allow_hash_mismatch=False):
    archive, output = Path(archive), Path(output)
    if not archive.is_file():
        raise FileNotFoundError(archive)
    actual = digest(archive)
    if actual != EXPECTED_SHA256 and not allow_hash_mismatch:
        raise ValueError(f"SHA-256 dataset khác dự kiến: {actual}")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output đã có dữ liệu: {output}")
    output.mkdir(parents=True, exist_ok=True)
    counts = {}
    with zipfile.ZipFile(archive) as source:
        def read_split(name):
            path = PREFIX + f"ImageSets/Main/{name}.txt"
            return source.read(path).decode("utf-8").split()

        splits = {name: read_split(name) for name in ("train", "val", "test")}
        if set(splits["train"]) & set(splits["val"]):
            raise ValueError("Train và val bị trùng frame.")
        if set(splits["train"]) & set(splits["test"]):
            raise ValueError("Train và test bị trùng frame.")
        if set(splits["val"]) & set(splits["test"]):
            raise ValueError("Val và test bị trùng frame.")

        for split in ("train", "val"):
            image_dir = output / "images" / split
            label_dir = output / "labels" / split
            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)
            total_boxes = 0
            for image_id in splits[split]:
                image_member = PREFIX + f"JPEGImages/{image_id}.jpg"
                xml_member = PREFIX + f"Annotations/{image_id}.xml"
                image_path = image_dir / f"{image_id}.jpg"
                with source.open(image_member) as input_stream, image_path.open("xb") as output_stream:
                    shutil.copyfileobj(input_stream, output_stream)
                labels = convert_annotation(source.read(xml_member))
                (label_dir / f"{image_id}.txt").write_text(labels, encoding="utf-8")
                total_boxes += len(labels.splitlines())
            counts[split] = {"images": len(splits[split]), "boxes": total_boxes}

    yaml_path = output / "dataset.yaml"
    root = output.resolve().as_posix()
    yaml_path.write_text(
        f"path: {root}\ntrain: images/train\nval: images/val\nnc: 1\nnames: [head]\n",
        encoding="utf-8",
    )
    return counts, yaml_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/raw/SCUT_HEAD_Part_A.zip"))
    parser.add_argument("--output", type=Path, default=Path(".codex-build/scut_head_yolo"))
    parser.add_argument("--allow-hash-mismatch", action="store_true")
    args = parser.parse_args()
    counts, yaml_path = prepare(args.archive, args.output, args.allow_hash_mismatch)
    print(f"Prepared {counts}; dataset YAML: {yaml_path}")


if __name__ == "__main__":
    main()
