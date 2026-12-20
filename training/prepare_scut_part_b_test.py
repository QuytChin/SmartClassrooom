"""Prepare only the official SCUT-HEAD Part B test split for detector evaluation."""
import argparse
import json
import zipfile
from io import BytesIO
from pathlib import Path

from PIL import Image

try:
    from .prepare_scut_head import convert_annotation, digest
except ImportError:
    from prepare_scut_head import convert_annotation, digest


EXPECTED_SHA256 = "02afedc58065aca9cb5f28333963a818e37564d75d8420f9bcb94d1e6c340a98"
PREFIX = "SCUT_HEAD_Part_B/"


def prepare(archive: Path, output: Path):
    archive, output = Path(archive), Path(output)
    if digest(archive) != EXPECTED_SHA256:
        raise ValueError("SCUT Part B archive SHA-256 mismatch")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output is not empty: {output}")
    image_dir, label_dir = output / "images" / "test", output / "labels" / "test"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    boxes = images = 0
    with zipfile.ZipFile(archive) as source:
        ids = source.read(PREFIX + "ImageSets/Main/test.txt").decode("utf-8").split()
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate IDs in official Part B test split")
        for image_id in ids:
            image_bytes = source.read(PREFIX + f"JPEGImages/{image_id}.jpg")
            with Image.open(BytesIO(image_bytes)) as image:
                size = image.size
                image.verify()
            xml = source.read(PREFIX + f"Annotations/{image_id}.xml")
            labels = convert_annotation(xml, size)
            (image_dir / f"{image_id}.jpg").write_bytes(image_bytes)
            (label_dir / f"{image_id}.txt").write_text(labels, encoding="utf-8")
            images += 1
            boxes += len(labels.splitlines())
    summary = {"source": "SCUT-HEAD Part B official test", "images": images, "boxes": boxes,
               "archive_sha256": EXPECTED_SHA256}
    (output / "preparation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/raw/SCUT_HEAD_Part_B.zip"))
    parser.add_argument("--output", type=Path, default=Path(".codex-build/scut_part_b_test_v1"))
    args = parser.parse_args()
    print(json.dumps(prepare(args.archive, args.output), indent=2))


if __name__ == "__main__":
    main()
