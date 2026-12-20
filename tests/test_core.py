import csv
import tempfile
import unittest
from pathlib import Path

from demo_lop_hoc import PersonDetector, PersonTracker, TemporalCountFilter
from evaluation.evaluate_counts import counting_accuracy_percent, evaluate
from evaluation.evaluate_scut_head import BoxMetrics


class BoxMetricTests(unittest.TestCase):
    def test_duplicate_and_unmatched_image(self):
        metrics = BoxMetrics()
        box = (0, 0, 10, 10)
        metrics.add([box], [(box, .6), (box, .8)])
        metrics.add([], [(box, .9)])
        result = metrics.summary()
        self.assertEqual(result["fp50"], 2)
        self.assertEqual(result["recall50"], 1)
        self.assertEqual(result["map50_95"], .5)

    def test_iou_boundary_and_no_predictions(self):
        metrics = BoxMetrics()
        box = (0, 0, 10, 10)
        metrics.add([box], [])
        self.assertEqual(metrics.summary()["ap50"], 0)
        metrics.add([box], [((0, 0, 5, 10), .9)])
        result = metrics.summary()
        self.assertEqual(result["fn50"], 1)
        self.assertAlmostEqual(result["ap50"], 51 / 101)
        self.assertAlmostEqual(result["map50_95"], 51 / 1010)


class DetectionGeometryTests(unittest.TestCase):
    def test_iou_for_identical_and_partial_boxes(self):
        self.assertAlmostEqual(PersonDetector._box_iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertAlmostEqual(PersonDetector._box_iou((0, 0, 10, 10), (2, 0, 12, 10)), 2 / 3)

    def test_duplicate_suppression_only_compares_different_tiles(self):
        first = ((0, 0, 10, 10), 0.8, 0)
        overlap = ((2, 0, 12, 10), 0.7, 1)
        same_tile = ((2, 0, 12, 10), 0.7, 0)
        self.assertEqual(len(PersonDetector._suppress_duplicate_boxes([first, overlap])), 1)
        self.assertEqual(len(PersonDetector._suppress_duplicate_boxes([first, same_tile])), 2)


class TemporalCountTests(unittest.TestCase):
    def test_median_smoothing_and_reset(self):
        filt = TemporalCountFilter()
        self.assertEqual([filt.update(v) for v in (3, 1, 2)], [3, 2, 2])
        filt.reset()
        self.assertEqual(len(filt.counts), 0)

    def test_head_and_person_trackers_keep_independent_ids_and_counts(self):
        head_tracker = PersonTracker()
        person_tracker = PersonTracker()
        head_filter = TemporalCountFilter()
        person_filter = TemporalCountFilter()
        head_box = ((20, 20, 40, 40), .9)
        person_box = ((10, 5, 55, 100), .8)
        head_track = head_tracker.update([head_box], 1.0)[0]
        person_track = person_tracker.update([person_box], 1.0)[0]
        self.assertEqual((head_track["id"], person_track["id"]), (1, 1))
        self.assertNotEqual(head_track["box"], person_track["box"])
        head_tracker.update([], 1.1)
        still_person = person_tracker.update([person_box], 1.1)
        self.assertTrue(still_person[0]["detected"])
        self.assertEqual(head_filter.update(2), 2)
        self.assertEqual(person_filter.update(5), 5)
        head_filter.reset()
        self.assertEqual(list(head_filter.counts), [])
        self.assertEqual(list(person_filter.counts), [5])

    def test_occluded_head_keeps_track_id_after_short_gap(self):
        tracker = PersonTracker()
        detection = (((20, 20, 40, 40)), .9)
        tracker.update([detection], 1.0)
        first_visible = tracker.update([detection], 1.1)[0]
        tracker.update([], 1.3)
        reappeared = tracker.update([detection], 1.5)[0]
        self.assertEqual(reappeared["id"], first_visible["id"])
        self.assertEqual(len(tracker.tracks), 1)
        self.assertTrue(reappeared["detected"])


class CountEvaluatorTests(unittest.TestCase):
    def test_counting_accuracy_uses_relative_error_definition(self):
        self.assertEqual(counting_accuracy_percent([3, 1], [2, 1]), 75.0)
        self.assertIsNone(counting_accuracy_percent([], []))
        with self.assertRaises(ValueError):
            counting_accuracy_percent([1], [])

    def test_submillisecond_timestamp_difference_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            truth=root/"gt.csv"
            pred=root/"pred.csv"
            self._write_csv(truth,["frame","count_gt","timestamp_seconds"],
                            [{"frame":1,"count_gt":1,"timestamp_seconds":"0.000"}])
            self._write_csv(pred,["frame","detected_count","timestamp_seconds"],
                            [{"frame":1,"detected_count":1,"timestamp_seconds":"0.001"}])
            with self.assertRaises(ValueError):
                evaluate(truth,pred)

    def _write_csv(self, path, fieldnames, rows):
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    def test_metrics_use_matching_frames_and_record_both_fps_types(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            truth = root / "labels.csv"
            predictions = root / "predictions.csv"
            self._write_csv(truth, ["frame", "count_gt"], [
                {"frame": 1, "count_gt": 2},
                {"frame": 2, "count_gt": 1},
                {"frame": 3, "count_gt": 99},
            ])
            self._write_csv(predictions, ["frame", "detected_count", "smoothed_count", "inference_ms", "processing_fps", "preprocess"], [
                {"frame": 1, "detected_count": 3, "smoothed_count": 2, "inference_ms": 10, "processing_fps": 0, "preprocess": "original"},
                {"frame": 2, "detected_count": 1, "smoothed_count": 1, "inference_ms": 20, "processing_fps": 10, "preprocess": "original"},
                {"frame": 4, "detected_count": 0, "smoothed_count": 0, "inference_ms": 5, "processing_fps": 20, "preprocess": "original"},
            ])
            result = evaluate(truth, predictions)
            self.assertEqual(result["frames_evaluated"], 2)
            self.assertEqual(result["mae"], 0.5)
            self.assertEqual(result["exact_count_percent"], 50.0)
            self.assertEqual(result["counting_accuracy_percent"], 75.0)
            self.assertEqual(result["mean_inference_ms"], 15.0)
            self.assertEqual(result["mean_processing_fps"], 10.0)
            self.assertEqual(result["unmatched_ground_truth_frames"], 1)
            self.assertEqual(result["unmatched_prediction_frames"], 1)

    def test_no_matching_frames_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            truth = root / "labels.csv"
            predictions = root / "predictions.csv"
            self._write_csv(truth, ["frame", "count_gt"], [{"frame": 1, "count_gt": 1}])
            self._write_csv(predictions, ["frame", "detected_count", "smoothed_count", "inference_ms"], [
                {"frame": 2, "detected_count": 1, "smoothed_count": 1, "inference_ms": 10},
            ])
            with self.assertRaises(ValueError):
                evaluate(truth, predictions)


if __name__ == "__main__":
    unittest.main()
