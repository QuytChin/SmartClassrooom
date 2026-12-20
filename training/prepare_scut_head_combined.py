"""Prepare SCUT Part A and B official train/val data without touching either test split."""
import argparse
import shutil
import zipfile
from io import BytesIO
from pathlib import Path
from PIL import Image

try:  # Support both `python training/script.py` and package imports in tests.
    from .prepare_scut_head import EXPECTED_SHA256 as PART_A_SHA256
    from .prepare_scut_head import convert_annotation, digest
except ImportError:
    from prepare_scut_head import EXPECTED_SHA256 as PART_A_SHA256
    from prepare_scut_head import convert_annotation, digest

PART_B_SHA256 = "02afedc58065aca9cb5f28333963a818e37564d75d8420f9bcb94d1e6c340a98"
PART_B_PREFIX = "SCUT_HEAD_Part_B/"


def copy_part_a(source_root: Path, output: Path):
    result = {}
    for split in ("train", "val"):
        image_src = source_root / "images" / split
        label_src = source_root / "labels" / split
        image_dst = output / "images" / split
        label_dst = output / "labels" / split
        image_dst.mkdir(parents=True, exist_ok=True)
        label_dst.mkdir(parents=True, exist_ok=True)
        files = sorted(image_src.glob("*.jpg"))
        if not files:
            raise ValueError(f"Part A {split} split is empty: {image_src}")
        boxes = 0
        for src in files:
            stem = src.stem
            out_stem = f"A_{stem}"
            shutil.copyfile(src, image_dst / f"{out_stem}.jpg")
            labels = label_src / f"{stem}.txt"
            text = labels.read_text(encoding="utf-8")
            (label_dst / f"{out_stem}.txt").write_text(text, encoding="utf-8")
            boxes += len(text.splitlines())
        result[f"A_{split}"] = {"images": len(files), "boxes": boxes}
    return result


def copy_part_b(archive: Path, output: Path):
    actual = digest(archive)
    if actual != PART_B_SHA256:
        raise ValueError(f"Part B SHA-256 mismatch: {actual}")
    result = {}
    with zipfile.ZipFile(archive) as source:
        bad = source.testzip()
        if bad:
            raise ValueError(f"Corrupt ZIP member: {bad}")
        splits = {
            split: source.read(PART_B_PREFIX + f"ImageSets/Main/{split}.txt").decode("utf-8").split()
            for split in ("train", "val", "test")
        }
        for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
            overlap = set(splits[left]) & set(splits[right])
            if overlap:
                raise ValueError(f"Part B {left}/{right} overlap: {len(overlap)}")
        for split in ("train", "val"):
            images = output / "images" / split
            labels_dir = output / "labels" / split
            images.mkdir(parents=True, exist_ok=True)
            labels_dir.mkdir(parents=True, exist_ok=True)
            total_boxes = 0
            for sample in splits[split]:
                stem = f"B_{sample}"
                image_member = PART_B_PREFIX + f"JPEGImages/{sample}.jpg"
                xml_member = PART_B_PREFIX + f"Annotations/{sample}.xml"
                image_bytes = source.read(image_member)
                with Image.open(BytesIO(image_bytes)) as image:
                    fallback_size = image.size
                (images / f"{stem}.jpg").write_bytes(image_bytes)
                text = convert_annotation(source.read(xml_member), fallback_size=fallback_size)
                (labels_dir / f"{stem}.txt").write_text(text, encoding="utf-8")
                total_boxes += len(text.splitlines())
            result[f"B_{split}"] = {"images": len(splits[split]), "boxes": total_boxes}
    return result


def copy_hollywood(source_root: Path, output: Path):
    result = {}
    for split in ("train", "val"):
        image_src = source_root / "images" / split
        label_src = source_root / "labels" / split
        image_dst = output / "images" / split
        label_dst = output / "labels" / split
        image_dst.mkdir(parents=True, exist_ok=True)
        label_dst.mkdir(parents=True, exist_ok=True)
        files = sorted(path for path in image_src.iterdir() if path.is_file())
        if not files:
            raise ValueError(f"Hollywood Heads {split} split is empty: {image_src}")
        boxes = 0
        for src in files:
            out_stem = f"H_{src.stem}"
            shutil.copyfile(src, image_dst / f"{out_stem}{src.suffix.lower()}")
            labels = label_src / f"{src.stem}.txt"
            if not labels.is_file():
                raise FileNotFoundError(labels)
            text = labels.read_text(encoding="utf-8")
            (label_dst / f"{out_stem}.txt").write_text(text, encoding="utf-8")
            boxes += len(text.splitlines())
        result[f"H_{split}"] = {"images": len(files), "boxes": boxes}
    return result


def copy_openimages(source_root: Path, output: Path):
    result = {}
    for split in ("train", "val"):
        image_src = source_root / "images" / split
        label_src = source_root / "labels" / split
        image_dst = output / "images" / split
        label_dst = output / "labels" / split
        image_dst.mkdir(parents=True, exist_ok=True)
        label_dst.mkdir(parents=True, exist_ok=True)
        files = sorted(image_src.glob("*.jpg"))
        if not files:
            raise ValueError(f"Open Images {split} split is empty: {image_src}")
        boxes = 0
        for src in files:
            out_stem = f"O_{src.stem}"
            shutil.copyfile(src, image_dst / f"{out_stem}.jpg")
            text = (label_src / f"{src.stem}.txt").read_text(encoding="utf-8")
            (label_dst / f"{out_stem}.txt").write_text(text, encoding="utf-8")
            boxes += len(text.splitlines())
        result[f"O_{split}"] = {"images": len(files), "boxes": boxes}
    return result


def copy_ucolaeo(source_root: Path, output: Path, frame_stride: int = 5):
    result = {}
    for split in ("train", "val"):
        image_src = source_root / "images" / split
        label_src = source_root / "labels" / split
        image_dst = output / "images" / split
        label_dst = output / "labels" / split
        image_dst.mkdir(parents=True, exist_ok=True)
        label_dst.mkdir(parents=True, exist_ok=True)
        files = sorted(image_src.glob("*.jpg"))
        if not files:
            raise ValueError(f"UCO-LAEO {split} split is empty: {image_src}")
        boxes = 0
        for src in files:
            frame_index = int(src.stem.rsplit("_", 1)[1])
            if frame_index % frame_stride:
                continue
            out_stem = src.stem
            shutil.copyfile(src, image_dst / f"{out_stem}.jpg")
            text = (label_src / f"{src.stem}.txt").read_text(encoding="utf-8")
            (label_dst / f"{out_stem}.txt").write_text(text, encoding="utf-8")
            boxes += len(text.splitlines())
        result[f"U_{split}"] = {"images": sum(1 for path in files if int(path.stem.rsplit("_", 1)[1]) % frame_stride == 0), "boxes": boxes, "frame_stride": frame_stride}
    return result


def prepare(part_a: Path, part_b: Path, output: Path, hollywood: Path | None = None,
            openimages: Path | None = None, ucolaeo: Path | None = None,
            ucolaeo_frame_stride: int = 5):
    if not part_a.is_dir():
        raise FileNotFoundError(part_a)
    if not part_b.is_file():
        raise FileNotFoundError(part_b)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    counts = copy_part_a(part_a, output)
    counts.update(copy_part_b(part_b, output))
    if hollywood is not None:
        if not hollywood.is_dir():
            raise FileNotFoundError(hollywood)
        counts.update(copy_hollywood(hollywood, output))
    if openimages is not None:
        if not openimages.is_dir():
            raise FileNotFoundError(openimages)
        counts.update(copy_openimages(openimages, output))
    if ucolaeo is not None:
        if not ucolaeo.is_dir():
            raise FileNotFoundError(ucolaeo)
        if ucolaeo_frame_stride < 1:
            raise ValueError("UCO-LAEO frame stride must be positive")
        counts.update(copy_ucolaeo(ucolaeo, output, ucolaeo_frame_stride))
    root = output.resolve().as_posix()
    yaml_path = output / "dataset.yaml"
    yaml_path.write_text(
        f"path: {root}\ntrain: images/train\nval: images/val\nnc: 1\nnames: [head]\n",
        encoding="utf-8",
    )
    (output / "provenance.txt").write_text(
        "SCUT-HEAD A/B official train/val plus movie-disjoint Hollywood Heads, Open Images and UCO-LAEO train/val.\n"
        f"Part A archive SHA-256: {PART_A_SHA256}\n"
        f"Part B archive SHA-256: {PART_B_SHA256}\n"
        f"Hollywood input: {hollywood.resolve() if hollywood else 'not included'}\n"
        f"Open Images input: {openimages.resolve() if openimages else 'not included'}\n"
        f"UCO-LAEO input: {ucolaeo.resolve() if ucolaeo else 'not included'}\n"
        "All official/test partitions are excluded from the training YAML.\n"
        "Academic/non-commercial use only where specified by dataset source.\n",
        encoding="utf-8",
    )
    return counts, yaml_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part-a", type=Path, default=Path(".codex-build/scut_head_yolo"))
    parser.add_argument("--part-b", type=Path, default=Path("data/raw/SCUT_HEAD_Part_B.zip"))
    parser.add_argument("--hollywood", type=Path, default=Path(".codex-build/hollywood_heads_v1"))
    parser.add_argument("--openimages", type=Path)
    parser.add_argument("--ucolaeo", type=Path)
    parser.add_argument("--ucolaeo-frame-stride", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path(".codex-build/scut_head_combined_v4"))
    args = parser.parse_args()
    counts, yaml_path = prepare(args.part_a, args.part_b, args.output, args.hollywood, args.openimages, args.ucolaeo, args.ucolaeo_frame_stride)
    print(f"Prepared {counts}; dataset YAML: {yaml_path}")


if __name__ == "__main__":
    main()
