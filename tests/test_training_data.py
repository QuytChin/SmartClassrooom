import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
import numpy as np

from demo_lop_hoc import PersonDetector, parse_args
from config import is_yolo_model_path_available
from training.prepare_hollywood_heads import assign_movie_splits, parse_annotations, yolo_boxes
from training.prepare_openimages_head import convert_boxes, read_head_boxes
from training.prepare_openimages_head_person import _sanitize_yolo_line, _yolo_line, prepare_split
from training.prepare_crowdhuman_head_person import parse_record, prepare as prepare_crowdhuman
from training.prepare_ucolaeo_head import parse_head_annotations, yolo_lines
from training.prepare_scut_head_combined import copy_ucolaeo


class HollywoodHeadsPreparationTests(unittest.TestCase):
    def test_annotation_parser_reads_multiple_boxes_and_frames(self):
        text = """########## NEW FILE ##########
file: keyframes/Movie_A-frame-1.png

object: 1
bbox: 10,20,30,40

object: 2
bbox: 50,60,20,10
########## NEW FILE ##########
file: keyframes/Movie_B-frame-2.png

object: 3
bbox: 1,2,3,4
"""
        parsed = parse_annotations(text)
        self.assertEqual(parsed["keyframes/Movie_A-frame-1.png"], [(10.0, 20.0, 30.0, 40.0), (50.0, 60.0, 20.0, 10.0)])
        self.assertEqual(parsed["keyframes/Movie_B-frame-2.png"], [(1.0, 2.0, 3.0, 4.0)])

    def test_movie_groups_never_cross_splits(self):
        samples = {
            f"keyframes/Movie_{movie}-frame-{frame}.png": []
            for movie, count in (("A", 5), ("B", 4), ("C", 3), ("D", 2), ("E", 1))
            for frame in range(count)
        }
        split_by_file, _ = assign_movie_splits(samples)
        movie_splits = {}
        for filename, split in split_by_file.items():
            movie = filename.split("/", 1)[1].rsplit("-frame-", 1)[0]
            movie_splits.setdefault(movie, set()).add(split)
        self.assertTrue(all(len(splits) == 1 for splits in movie_splits.values()))
        self.assertEqual(set(split_by_file), set(samples))

    def test_box_clipping_and_normalization(self):
        labels = yolo_boxes([(-5, 10, 25, 20), (90, 90, 20, 20)], 100, 100)
        self.assertEqual(labels, ["0 0.1000000 0.2000000 0.2000000 0.2000000", "0 0.9500000 0.9500000 0.1000000 0.1000000"])


class OpenImagesPreparationTests(unittest.TestCase):
    def test_edge_boxes_remain_inside_image_after_decimal_rounding(self):
        line = _yolo_line(1, (0.0, 0.0, 0.14453125, 0.2447917))
        _, center_x, center_y, width, height = map(float, line.split())
        self.assertGreaterEqual(center_x - width / 2, 0)
        self.assertGreaterEqual(center_y - height / 2, 0)
        self.assertLessEqual(center_x + width / 2, 1)
        self.assertLessEqual(center_y + height / 2, 1)

    def test_old_rounding_edge_excursion_is_repaired(self):
        line = _sanitize_yolo_line("1 0.0722656 0.1223958 0.1445312 0.2447917")
        _, center_x, center_y, width, height = map(float, line.split())
        self.assertGreaterEqual(center_x - width / 2, 0)
        self.assertGreaterEqual(center_y - height / 2, 0)

    def test_reads_only_human_head_and_deduplicates_boxes(self):
        fields = ["ImageID", "Source", "LabelName", "Confidence", "XMin", "XMax", "YMin", "YMax", "IsGroupOf"]
        rows = [
            ["a", "xclick", "/m/04hgtk", "1", "0.1", "0.3", "0.2", "0.4", "0"],
            ["a", "xclick", "/m/04hgtk", "1", "0.1", "0.3", "0.2", "0.4", "0"],
            ["a", "xclick", "/m/04bcr3", "1", "0.1", "0.3", "0.2", "0.4", "0"],
            ["b", "xclick", "/m/04hgtk", "1", "0.1", "0.3", "0.2", "0.4", "1"],
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotations.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(fields)
                writer.writerows(rows)
            boxes, total = read_head_boxes(path, limit=0, seed=1)
        self.assertEqual(total, 1)
        self.assertEqual(boxes, {"a": [(0.1, 0.2, 0.3, 0.4)]})

    def test_normalized_openimages_box_conversion(self):
        self.assertEqual(convert_boxes([(0.1, 0.2, 0.3, 0.6)]), ["0 0.2000000 0.4000000 0.2000000 0.4000000"])

    def test_joint_head_person_split_drops_images_missing_either_class(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            (source / "images/train").mkdir(parents=True)
            (source / "images/train/both.jpg").write_bytes(b"x")
            (source / "images/train/head-only.jpg").write_bytes(b"x")
            annotations = root / "ann.csv"
            fields = ["ImageID", "LabelName", "IsGroupOf", "XMin", "YMin", "XMax", "YMax"]
            rows = [
                ["both", "/m/04hgtk", "0", ".1", ".1", ".3", ".3"],
                ["both", "/m/01g317", "0", ".1", ".1", ".8", ".9"],
                ["head-only", "/m/04hgtk", "0", ".2", ".2", ".4", ".4"],
            ]
            with annotations.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(fields)
                writer.writerows(rows)
            summary = prepare_split(annotations, source, root / "out", "train")
            labels = (root / "out/labels/train/both.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(summary["images"], 1)
            self.assertEqual(summary["head_boxes"], 1)
            self.assertEqual(summary["person_boxes"], 1)
            self.assertEqual([line.split()[0] for line in labels], ["0", "1"])
            self.assertFalse((root / "out/images/train/head-only.jpg").exists())

    def test_group_or_depiction_excludes_whole_image_but_occluded_boxes_are_kept(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            image_dir = source / "images/train"
            image_dir.mkdir(parents=True)
            for image_id in ("clean", "group", "depiction"):
                (image_dir / f"{image_id}.jpg").write_bytes(b"fixture")
            fields = ["ImageID", "LabelName", "IsGroupOf", "IsDepiction", "IsOccluded",
                      "IsTruncated", "XMin", "YMin", "XMax", "YMax"]
            rows = [
                ["clean", "/m/04hgtk", "0", "0", "1", "0", ".1", ".1", ".2", ".2"],
                ["clean", "/m/01g317", "0", "0", "0", "1", ".1", ".1", ".8", ".9"],
                ["group", "/m/04hgtk", "0", "0", "0", "0", ".1", ".1", ".2", ".2"],
                ["group", "/m/01g317", "1", "0", "1", "0", ".1", ".1", ".8", ".9"],
                ["depiction", "/m/04hgtk", "0", "1", "0", "0", ".1", ".1", ".2", ".2"],
                ["depiction", "/m/01g317", "0", "0", "0", "0", ".1", ".1", ".8", ".9"],
            ]
            annotations = root / "ann.csv"
            with annotations.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(fields)
                writer.writerows(rows)
            summary = prepare_split(annotations, source, root / "out", "train")
            self.assertEqual(summary["images"], 1)
            self.assertEqual(summary["head_boxes"], 1)
            self.assertEqual(summary["person_boxes"], 1)
            self.assertEqual(summary["occluded_boxes_retained"], 1)
            self.assertEqual(summary["truncated_boxes_retained"], 1)
            self.assertEqual(summary["excluded_group_or_depiction_images"], 2)
            self.assertTrue((root / "out/images/train/clean.jpg").is_file())
            self.assertFalse((root / "out/images/train/group.jpg").exists())
            self.assertFalse((root / "out/images/train/depiction.jpg").exists())


class UcoLaeoPreparationTests(unittest.TestCase):
    def test_parses_one_based_frame_markers_and_empty_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "clip_heads.txt"
            path.write_text("1\n10 20 30 40 front\n2\n3\n50 60 80 90 left\n", encoding="utf-8")
            self.assertEqual(parse_head_annotations(path), [[(10, 20, 30, 40)], [], [(50, 60, 80, 90)]])

    def test_clips_and_normalizes_boxes(self):
        self.assertEqual(yolo_lines([(-5, 10, 25, 20)], 100, 100), ["0 0.1250000 0.1500000 0.2500000 0.1000000"])

    def test_combiner_samples_video_frames_at_requested_stride(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "source"
            output = Path(directory) / "combined"
            for split in ("train", "val"):
                image_dir = root / "images" / split
                label_dir = root / "labels" / split
                image_dir.mkdir(parents=True)
                label_dir.mkdir(parents=True)
                for index in range(6):
                    stem = f"U_got01_{index:06d}"
                    Image.new("RGB", (10, 10)).save(image_dir / f"{stem}.jpg")
                    (label_dir / f"{stem}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            counts = copy_ucolaeo(root, output, frame_stride=2)
            self.assertEqual(counts["U_train"], {"images": 3, "boxes": 3, "frame_stride": 2})
            self.assertEqual(counts["U_val"], {"images": 3, "boxes": 3, "frame_stride": 2})


class CrowdHumanPreparationTests(unittest.TestCase):
    @staticmethod
    def record(count=4):
        boxes = []
        for index in range(count):
            boxes.append({
                "tag": "person", "fbox": [10 + index * 10, 10, 8, 30],
                "hbox": [11 + index * 10, 11, 6, 7],
                "extra": {"ignore": 0},
                "head_attr": {"ignore": 0, "unsure": 0},
            })
        return {"ID": "sample.jpg", "gtboxes": boxes}

    def test_converts_complete_four_person_record_to_two_classes(self):
        labels = parse_record(self.record(), 100, 100)
        self.assertEqual(len(labels), 8)
        self.assertTrue(all(line.startswith("0 ") for line in labels[:4]))
        self.assertTrue(all(line.startswith("1 ") for line in labels[4:]))

    def test_rejects_images_with_mask_or_uncertain_head_annotations(self):
        record = self.record()
        record["gtboxes"].append({"tag": "mask", "fbox": [0, 0, 10, 10]})
        self.assertIsNone(parse_record(record, 100, 100))
        record = self.record()
        record["gtboxes"][0]["head_attr"]["unsure"] = 1
        self.assertIsNone(parse_record(record, 100, 100))

    def test_rejects_person_counts_outside_configured_range(self):
        self.assertIsNone(parse_record(self.record(3), 100, 100))
        self.assertIsNone(parse_record(self.record(9), 100, 100))

    def test_prepares_local_density_subset_without_changing_existing_dataset(self):
        import json
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images = root / "source_images" / "nested"
            images.mkdir(parents=True)
            Image.new("RGB", (100, 100)).save(images / "sample.jpg")
            annotations = root / "annotation_train.odgt"
            annotations.write_text(json.dumps(self.record()) + "\n", encoding="utf-8")
            existing = root / "existing"
            for split in ("train", "val"):
                image_dir, label_dir = existing / "images" / split, existing / "labels" / split
                image_dir.mkdir(parents=True)
                label_dir.mkdir(parents=True)
                stem = f"existing_{split}"
                Image.new("RGB", (10, 10)).save(image_dir / f"{stem}.jpg")
                (label_dir / f"{stem}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            output = root / "out"
            summary = prepare_crowdhuman(annotations, root / "source_images", existing, output)
            self.assertEqual(summary["added_images"], 1)
            self.assertEqual(summary["head_boxes_added"], 4)
            self.assertEqual(summary["person_boxes_added"], 4)
            self.assertTrue((output / "images" / "train" / "sample.jpg").is_file())
            self.assertTrue((output / "images" / "val" / "existing_val.jpg").is_file())
            self.assertEqual((existing / "labels" / "train" / "existing_train.txt").read_text(encoding="utf-8"),
                             "0 0.5 0.5 0.2 0.2\n")


class DetectorCheckpointPathTests(unittest.TestCase):
    def test_runtime_model_path_accepts_pt_and_openvino_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model.pt"
            checkpoint.write_bytes(b"weights")
            openvino_dir = root / "openvino"
            openvino_dir.mkdir()
            (openvino_dir / "model.xml").write_text("<xml />", encoding="utf-8")
            invalid_dir = root / "not_a_model"
            invalid_dir.mkdir()
            self.assertTrue(is_yolo_model_path_available(checkpoint))
            self.assertTrue(is_yolo_model_path_available(openvino_dir))
            self.assertFalse(is_yolo_model_path_available(invalid_dir))

    def test_cli_defaults_to_head_detector(self):
        with patch("sys.argv", ["demo_lop_hoc.py"]):
            args = parse_args()
            self.assertEqual(args.model, "yolo26n-head-person.pt")
            self.assertEqual(args.confidence, 0.05)
            self.assertEqual(args.imgsz, 960)

    def test_detector_accepts_an_existing_explicit_checkpoint_path(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "best.pt"
            checkpoint.write_bytes(b"test checkpoint placeholder")
            with patch("demo_lop_hoc.YOLO") as yolo:
                yolo.return_value.names = {0: "head", 1: "person"}
                detector = PersonDetector(str(checkpoint))
            yolo.assert_called_once_with(str(checkpoint.resolve()))
            self.assertIs(detector.detector, yolo.return_value)

    def test_detector_accepts_openvino_model_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory) / "openvino_model"
            model_dir.mkdir()
            (model_dir / "model.xml").write_text("<xml />", encoding="utf-8")
            with patch("demo_lop_hoc.YOLO") as yolo:
                yolo.return_value.names = {0: "head", 1: "person"}
                detector = PersonDetector(str(model_dir))
            yolo.assert_called_once_with(str(model_dir.resolve()))
            self.assertIs(detector.detector, yolo.return_value)

    def test_detector_requires_joint_head_person_classes(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "yolo26s.pt"
            checkpoint.write_bytes(b"test checkpoint placeholder")
            with patch("demo_lop_hoc.YOLO") as yolo:
                yolo.return_value.names = {0: "head", 1: "person"}
                detector = PersonDetector(str(checkpoint))
            self.assertEqual(detector.target_kind, "head_person")
            self.assertEqual(detector.class_ids, {"head": 0, "person": 1})
            self.assertFalse(detector.enable_roi_filter)
            self.assertFalse(detector.enable_tiling)
            invalid = Path(directory) / "coco.pt"
            invalid.write_bytes(b"test checkpoint placeholder")
            with patch("demo_lop_hoc.YOLO") as yolo:
                yolo.return_value.names = {0: "person", 1: "bicycle"}
                with self.assertRaises(ValueError):
                    PersonDetector(str(invalid))

    def test_frame_uses_one_predict_call_for_both_classes(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "best.pt"
            checkpoint.write_bytes(b"test checkpoint placeholder")
            def make_box(class_id, coords):
                return SimpleNamespace(
                    cls=SimpleNamespace(item=lambda: class_id),
                    conf=SimpleNamespace(item=lambda: 0.8),
                    xyxy=[SimpleNamespace(cpu=lambda: SimpleNamespace(
                        numpy=lambda: np.asarray(coords, dtype=float)
                    ))],
                )
            with patch("demo_lop_hoc.YOLO") as yolo:
                yolo.return_value.names = {0: "head", 1: "person"}
                yolo.return_value.predict.return_value = [
                    SimpleNamespace(boxes=[
                        make_box(0, (5, 5, 20, 20)),
                        make_box(1, (2, 2, 30, 38)),
                    ])
                ]
                detector = PersonDetector(str(checkpoint))
                heads = detector.process(np.zeros((40, 60, 3), dtype=np.uint8))
            self.assertEqual(heads, [((5, 5, 20, 20), 0.8)])
            self.assertEqual(detector.last_people, [((2, 2, 30, 38), 0.8)])
            yolo.return_value.predict.assert_called_once()
            self.assertEqual(yolo.return_value.predict.call_args.kwargs["iou"], 0.5)


if __name__ == "__main__":
    unittest.main()
