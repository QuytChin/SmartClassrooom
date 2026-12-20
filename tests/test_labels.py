import tempfile
import unittest
from pathlib import Path

from evaluation.evaluate_counts import evaluate, markdown
from evaluation.compare_labels import compare, validate_reannotation
from evaluation.region import Region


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
            output=Path(tmp)/"labels.csv"
            args=Namespace(video="outputs/smoke.avi",output=output,session=1,split="test",
                           lighting=None,distance=None,occlusion=None,posture=None,
                           region=Region(),target="heads")
            with self.assertRaises(ValueError):
                label(args,lambda image,frame:[5,3])
            import csv
            with output.open(encoding="utf8") as stream:
                rows=list(csv.DictReader(stream))
            self.assertEqual(rows[-1]["annotation_status"],"incomplete")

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
