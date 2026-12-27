from contextlib import contextmanager
import tempfile
import unittest
from unittest.mock import patch
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from evaluation.evaluate_counts import evaluate, markdown
from evaluation.compare_labels import compare, validate_reannotation
from evaluation.sample_reannotation import sample_frames
from evaluation.region import Region


class _SyntheticCapture:
    def __init__(self, frames, fps=2.0):
        self._frames = list(frames)
        self._fps = float(fps)
        self._idx = 0

    def isOpened(self):
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return self._fps
        return 0.0

    def read(self):
        if self._idx >= len(self._frames):
            return False, None
        frame = self._frames[self._idx].copy()
        self._idx += 1
        return True, frame

    def release(self):
        pass


@contextmanager
def _synthetic_video_fixture(tmp_dir: Path, frame_count: int = 4, fps: float = 2.0):
    """Create a temporary AVI video if codec is available, otherwise provide deterministic capture."""
    video_path = Path(tmp_dir) / "synthetic.avi"
    frames = [np.full((64, 96, 3), 40 + i * 20, dtype=np.uint8) for i in range(frame_count)]
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (96, 64))
    if writer.isOpened():
        for frame in frames:
            writer.write(frame)
        writer.release()
    probe = cv2.VideoCapture(str(video_path)) if video_path.is_file() else None
    readable = bool(probe is not None and probe.isOpened() and probe.get(cv2.CAP_PROP_FPS) >= 1.0)
    if probe is not None:
        probe.release()
    if readable:
        yield video_path
    else:
        with patch("evaluation.label_video.cv2.VideoCapture", return_value=_SyntheticCapture(frames, fps)):
            yield video_path


class LabelTests(unittest.TestCase):
    def test_session_marker_is_ignored_only_when_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            truth = Path(tmp) / "gt.csv"
            pred = Path(tmp) / "pred.csv"
            header = "frame,count_gt,annotation_status\n"
            truth.write_text(header + "1,0,complete\n,,complete\n")
            pred.write_text("frame,detected_count\n1,0\n")
            self.assertEqual(evaluate(truth, pred)["frames_evaluated"], 1)
            truth.write_text(header + "1,0,complete\n,,incomplete\n")
            with self.assertRaises(ValueError):
                evaluate(truth, pred)

    def test_annotation_status_and_reversed_range(self):
        from argparse import Namespace
        from evaluation.label_video import label
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "labels.csv"
            with _synthetic_video_fixture(Path(tmp)) as video_path:
                args = Namespace(video=str(video_path), output=output, session=1, split="test",
                                 lighting=None, distance=None, occlusion=None, posture=None,
                                 region=Region(), target="heads")
                with self.assertRaises(ValueError):
                    label(args, lambda image, frame: [5, 3])
            import csv
            with output.open(encoding="utf8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[-1]["annotation_status"], "incomplete")

    def test_region_edges_and_mismatched_labels(self):
        region = Region.parse("0.25,0,0.75,1")
        boxes = [((x-5, 0, x+5, 10), .8) for x in (24, 25, 74, 75)]
        self.assertEqual(region.select(boxes, 100, 50), boxes[1:3])
        with tempfile.TemporaryDirectory() as tmp:
            truth = Path(tmp) / "labels.csv"
            pred = Path(tmp) / "pred.csv"
            truth.write_text("frame,count_gt\n1,2\n")
            pred.write_text(f'frame,detected_count,region\n1,2,"{region}"\n')
            with self.assertRaises(ValueError):
                evaluate(truth, pred)
            truth.write_text(f'frame,count_gt,region\n1,2,"{region}"\n')
            self.assertEqual(evaluate(truth, pred)["mae"], 0)

    def test_uncertain_and_conditions(self):
        with tempfile.TemporaryDirectory() as tmp:
            truth = Path(tmp) / "gt.csv"
            pred = Path(tmp) / "pred.csv"
            truth.write_text("frame,count_gt,ambiguous,lighting,timestamp_seconds\n"
                             "1,0,false,toi,0\n2,,true,toi,1\n3,5,false,sang,2\n")
            pred.write_text("frame,detected_count,timestamp_seconds\n1,0,0\n2,99,1\n3,3,2\n")
            run = evaluate(truth, pred)
            self.assertEqual(run["mae"], 1)
            self.assertEqual(run["excluded_ambiguous"], 1)
            self.assertEqual(run["unmatched_prediction_frames"], 0)
            self.assertEqual(run["conditions"]["lighting=sang"]["mae"], 2)
            self.assertIn("lighting=toi", markdown({"sample": run}))
            pred.write_text("frame,detected_count,timestamp_seconds\n1,0,1\n")
            with self.assertRaises(ValueError):
                evaluate(truth, pred)
            pred.write_text("frame,detected_count\n1,0\n1,1\n")
            with self.assertRaises(ValueError):
                evaluate(truth, pred)

    def test_reannotation_agreement_excludes_intervals_and_checks_bias(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "first.csv"
            second = Path(tmp) / "second.csv"
            import csv
            fields = ["session_id", "split", "frame", "timestamp_seconds", "count_gt", "ambiguous",
                      "min_count", "max_count", "region", "target", "annotation_status"]
            rows_first = [
                ["s1", "test", 1, 0, 3, "false", 3, 3, "0.0,0.0,1.0,1.0", "heads", ""],
                ["s1", "test", 2, 1, "", "true", 4, 6, "0.0,0.0,1.0,1.0", "heads", ""],
                ["s1", "test", 3, 2, 5, "false", 5, 5, "0.0,0.0,1.0,1.0", "heads", ""],
            ]
            rows_second = [
                ["s1", "test", 1, 0, 4, "false", 4, 4, "0.0,0.0,1.0,1.0", "heads", ""],
                ["s1", "test", 2, 1, 5, "false", 5, 5, "0.0,0.0,1.0,1.0", "heads", ""],
            ]
            for path, rows in ((first, rows_first), (second, rows_second)):
                with path.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(fields)
                    writer.writerows(rows)
            result = compare(first, second)
            self.assertEqual(result["point_pairs"], 1)
            self.assertEqual(result["mae_count_difference"], 1)
            self.assertEqual(result["mean_signed_difference"], 1)
            self.assertEqual(result["interval_pairs"], 1)
            self.assertEqual(result["one_interval_covered_percent"], 100)
            with second.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(fields)
                writer.writerows(rows_second)
                writer.writerow(["s1", "test", "", "", "", "", "", "",
                                 "0.0,0.0,1.0,1.0", "heads", "incomplete"])
            with self.assertRaises(ValueError):
                compare(first, second)

    def test_reannotation_requires_subset_coverage_and_24_hours(self):
        from datetime import datetime, timedelta, timezone
        t1 = datetime(2026, 12, 20, tzinfo=timezone.utc).isoformat()
        t2 = (datetime(2026, 12, 20, tzinfo=timezone.utc) + timedelta(hours=24)).isoformat()
        self.assertEqual(validate_reannotation(10, 2, t1, t2), 2)
        with self.assertRaises(ValueError):
            validate_reannotation(10, 1, t1, t2)
        with self.assertRaises(ValueError):
            t23 = (datetime(2026, 12, 20, tzinfo=timezone.utc) + timedelta(hours=23)).isoformat()
            validate_reannotation(10, 2, t1, t23)
        with self.assertRaises(ValueError):
            validate_reannotation(10, 2, "2026-12-20T10:00:00", t2)

    def test_blind_reannotation_sample_contains_only_deterministic_frames(self):
        import csv
        with tempfile.TemporaryDirectory() as tmp:
            labels = Path(tmp) / "labels.csv"
            manifest = Path(tmp) / "repeat_frames.csv"
            with labels.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["frame", "count_gt", "annotation_status"])
                writer.writerows([[frame, 900 + frame, ""] for frame in range(1, 11)])
                writer.writerow(["", "", "complete"])
            selected = sample_frames(labels, .2, 41)
            self.assertEqual(len(selected), 2)
            self.assertEqual(selected, sample_frames(labels, .2, 41))
            result = subprocess.run([
                sys.executable, "-m", "evaluation.sample_reannotation", str(labels), str(manifest),
                "--fraction", ".2", "--seed", "41",
            ], capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(manifest.read_text(encoding="utf-8").splitlines()[0], "frame")
            self.assertNotIn("900", manifest.read_text(encoding="utf-8"))

    def test_labeler_can_run_only_blind_manifest_frames(self):
        import csv
        from argparse import Namespace
        from evaluation.label_video import label
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "sample.csv"
            manifest.write_text("frame\n2\n", encoding="utf-8")
            output = Path(tmp) / "repeat.csv"
            with _synthetic_video_fixture(Path(tmp)) as video_path:
                args = Namespace(video=str(video_path), output=output, session=1, split="test",
                                 lighting=None, distance=None, occlusion=None, posture=None,
                                 region=Region(), target="heads", frame_list=manifest)
                self.assertEqual(label(args, lambda image, frame: [3]), 1)
            with output.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[0]["frame"], "2")
            self.assertEqual(rows[-1]["annotation_status"], "complete")

    def test_reannotation_cli_writes_markdown(self):
        import csv
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / "first.csv", Path(tmp) / "second.csv"
            output = Path(tmp) / "agreement.md"
            fields = ["session_id", "split", "frame", "timestamp_seconds", "count_gt",
                      "ambiguous", "min_count", "max_count", "region", "target"]
            for path, rows in ((first, [["s1", "test", 1, 0, 2, "false", 2, 2,
                                         "0.0,0.0,1.0,1.0", "heads"]]),
                               (second, [["s1", "test", 1, 0, 3, "false", 3, 3,
                                          "0.0,0.0,1.0,1.0", "heads"]])):
                with path.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(fields)
                    writer.writerows(rows)
            result = subprocess.run([
                sys.executable, "-m", "evaluation.compare_labels", str(first), str(second),
                "--first-time", "2026-12-20T10:00:00+07:00",
                "--second-time", "2026-12-21T10:00:00+07:00", "--markdown", str(output),
            ], capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("exact agreement 0.00%", output.read_text(encoding="utf-8"))
