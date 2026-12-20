import csv
import tempfile
import unittest
from pathlib import Path

from evaluation.evaluate_orientation import evaluate, write_markdown
from evaluation.label_orientation import label as label_orientation
from evaluation.region import Region

FIELDS_GT = ["record_type", "session_id", "split", "frame", "timestamp_seconds",
             "x1", "y1", "x2", "y2", "pose_label", "region", "target",
             "annotation_status"]
FIELDS_PRED = ["frame", "timestamp_seconds", "x1", "y1", "x2", "y2",
               "pose_label", "confidence", "pose_status", "region", "target"]


def save(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def gt_row(kind, frame="", label="", box=(0, 0, 10, 10), status=""):
    x1, y1, x2, y2 = box
    return dict(record_type=kind, session_id="S1", split="test", frame=frame,
                timestamp_seconds=int(frame)-1 if frame else "", x1=x1, y1=y1,
                x2=x2, y2=y2, pose_label=label, region="0.0,0.0,1.0,1.0",
                target="heads", annotation_status=status)


def complete():
    return gt_row("session", status="complete")


def pred_row(frame, label, box=(0, 0, 10, 10), status="calibrated"):
    x1, y1, x2, y2 = box
    return dict(frame=frame, timestamp_seconds=frame-1, x1=x1, y1=y1,
                x2=x2, y2=y2, pose_label=label, confidence=.9,
                pose_status=status, region="0.0,0.0,1.0,1.0", target="heads")


class PoseEvaluationTests(unittest.TestCase):
    def run_eval(self, truth, predictions):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        gt_path, pred_path = Path(temp.name)/"gt.csv", Path(temp.name)/"pred.csv"
        save(gt_path, FIELDS_GT, truth)
        save(pred_path, FIELDS_PRED, predictions)
        return evaluate(gt_path, pred_path)

    def test_per_frame_greedy_iou_and_metrics(self):
        truth = [gt_row("frame", 1), gt_row("head", 1, "board"),
                 gt_row("head", 1, "other", (20, 0, 30, 10)),
                 gt_row("frame", 2), gt_row("head", 2, "unknown"), complete()]
        predictions = [pred_row(1, "board"), pred_row(1, "unknown", (20, 0, 30, 10)),
                       pred_row(1, "board", (60, 0, 70, 10)), pred_row(2, "other")]
        result = self.run_eval(truth, predictions)
        self.assertEqual(result["accuracy"], .5)
        self.assertEqual(result["macro_f1"], .5)
        self.assertEqual(result["unknown_gt_heads"], 1)
        self.assertEqual(result["model_unknown_rate"], .5)
        self.assertEqual(result["unmatched_predictions"], 1)
        self.assertEqual(result["matched_known_heads"], 2)

    def test_missing_prediction_and_uncalibrated_are_unknown(self):
        truth = [gt_row("frame", 1), gt_row("head", 1, "board"),
                 gt_row("head", 1, "other", (20, 0, 30, 10)), complete()]
        result = self.run_eval(truth, [pred_row(1, "board", status="uncalibrated")])
        self.assertEqual(result["accuracy"], 0)
        self.assertEqual(result["model_unknown_rate"], .5)
        self.assertEqual(result["missed_known_heads"], 1)
        self.assertEqual(result["unmatched_predictions"], 0)

    def test_head_rows_are_reviewed_frames_even_without_empty_frame_markers(self):
        truth = [gt_row("head", 1, "board"), complete()]
        result = self.run_eval(truth, [pred_row(1, "board")])
        self.assertEqual(result["frames_reviewed"], 1)
        self.assertEqual(result["accuracy"], 1)

    def test_invalid_session_roi_target_timestamp_and_marker_rejected(self):
        truth = [gt_row("frame", 1), gt_row("head", 1, "board"),
                 gt_row("session", status="complete")]
        pred = [pred_row(1, "board")]
        changes = (lambda rows: rows[0].update(annotation_status="incomplete"),
                   lambda rows: rows[0].update(region="0,0,0.5,1"),
                   lambda rows: rows[0].update(target="people"),
                   lambda rows: rows[0].update(timestamp_seconds=4),
                   lambda rows: rows[-1].update(record_type="other"))
        for change in changes:
            altered = [dict(r) for r in truth]
            change(altered)
            with self.assertRaises(ValueError):
                self.run_eval(altered, pred)

    def test_markdown_omits_image_data(self):
        result = self.run_eval([gt_row("frame", 1), gt_row("head", 1, "board"),
                                complete()], [pred_row(1, "board")])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"report.md"
            write_markdown(result, path)
            report = path.read_text(encoding="utf-8")
            self.assertIn("Macro-F1", report)
            self.assertNotIn("confidence", report)

    def test_orientation_labeler_writes_head_and_one_complete_marker(self):
        from argparse import Namespace
        with tempfile.TemporaryDirectory() as tmp:
            frames = Path(tmp)/"frames.csv"
            frames.write_text("frame\n2\n", encoding="utf-8")
            output = Path(tmp)/"pose_labels.csv"
            args = Namespace(video=Path("outputs/smoke.avi"), frame_list=frames,
                             region=Region(), session=12, split="test", output=output)
            count = label_orientation(
                args, lambda image, frame, region: [(10, 10, 40, 40, "board")])
            self.assertEqual(count, 1)
            with output.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[0]["record_type"], "head")
            self.assertEqual(rows[0]["target"], "heads")
            self.assertEqual(rows[0]["frame"], "2")
            self.assertEqual([r["annotation_status"] for r in rows if r["record_type"] == "session"],
                             ["complete"])
            predictions = Path(tmp)/"predictions.csv"
            prediction = pred_row(2, "board", (10, 10, 40, 40))
            prediction["timestamp_seconds"] = float(rows[0]["timestamp_seconds"])
            save(predictions, FIELDS_PRED, [prediction])
            self.assertEqual(evaluate(output, predictions)["accuracy"], 1)


if __name__ == "__main__":
    unittest.main()
