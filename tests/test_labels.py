import tempfile
import unittest
from pathlib import Path

from evaluation.evaluate_counts import evaluate, markdown


class LabelTests(unittest.TestCase):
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
