import tempfile
import unittest
from pathlib import Path

from evaluation.evaluate_counts import evaluate, markdown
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
