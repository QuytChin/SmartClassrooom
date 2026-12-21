"""Tests for SMART ROOM's optional class-specific detector routing."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from typing import List, Optional, Tuple

import numpy as np


class _Scalar:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class _Coordinates:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=float)

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class _Box:
    def __init__(self, class_id, confidence, coords):
        self.cls = _Scalar(class_id)
        self.conf = _Scalar(confidence)
        self.xyxy = [_Coordinates(coords)]


class _Model:
    def __init__(self, names, boxes):
        self.names = names
        self.boxes = boxes
        self.calls = []

    def predict(self, frame, **kwargs):
        self.calls.append(kwargs)
        return [SimpleNamespace(boxes=self.boxes)]


class SmartRoomDetectorRoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tree = ast.parse(Path("smart_room.py").read_text(encoding="utf-8"))
        function = next(node for node in tree.body
                        if isinstance(node, ast.FunctionDef) and node.name == "_detect_yolo_classes")
        display_name = next(node for node in tree.body
                            if isinstance(node, ast.FunctionDef) and node.name == "_model_display_name")
        require_model = next(node for node in tree.body
                             if isinstance(node, ast.FunctionDef) and node.name == "_require_head_model")
        namespace = {
            "Optional": Optional, "Tuple": Tuple, "List": List,
            "Path": Path, "np": np, "YOLO": object,
            "YOLO_HEAD_CONF_THRESHOLD": 0.05,
            "YOLO_HEAD_COUNT_MIN_CONFIDENCE": 0.40,
            "YOLO_HEAD_IMAGE_SIZE": 960,
            "YOLO_PERSON_CONF_THRESHOLD": 0.35,
            "YOLO_PERSON_SPECIALIST_CONF_THRESHOLD": 0.23,
            "YOLO_PERSON_SPECIALIST_IMAGE_SIZE": 640,
            "is_yolo_model_path_available": lambda path: Path(path).name == "exists.pt",
        }
        exec(compile(ast.Module(body=[display_name, require_model, function], type_ignores=[]),
                     "smart_room_detector", "exec"), namespace)
        cls.detect = staticmethod(namespace["_detect_yolo_classes"])
        cls.display_name = staticmethod(namespace["_model_display_name"])
        cls.require_model = staticmethod(namespace["_require_head_model"])

    def test_baseline_keeps_both_classes(self):
        model = _Model({0: "head", 1: "person"}, [
            _Box(0, 0.8, [10, 12, 30, 34]), _Box(1, 0.6, [40, 20, 80, 90]),
        ])
        heads, people = self.detect(model, np.zeros((100, 100, 3), dtype=np.uint8))
        self.assertEqual(len(heads), 1)
        self.assertEqual(len(people), 1)

    def test_person_specialist_replaces_baseline_person_and_uses_frozen_settings(self):
        baseline = _Model({0: "head", 1: "person"}, [
            _Box(0, 0.8, [10, 12, 30, 34]), _Box(1, 0.9, [40, 20, 80, 90]),
        ])
        specialist = _Model({0: "person"}, [_Box(0, 0.3, [35, 18, 84, 94])])
        heads, people = self.detect(
            baseline, np.zeros((100, 100, 3), dtype=np.uint8), person_model=specialist
        )
        self.assertEqual(heads, [(10, 12, 30, 34, 0.8)])
        self.assertEqual(people, [(35, 18, 84, 94, 0.3)])
        self.assertEqual(specialist.calls[0]["conf"], 0.23)
        self.assertEqual(specialist.calls[0]["imgsz"], 640)
        self.assertEqual(specialist.calls[0]["iou"], 0.5)

    def test_person_specialist_rejects_wrong_class_names(self):
        baseline = _Model({0: "head", 1: "person"}, [])
        specialist = _Model({0: "head"}, [])
        with self.assertRaisesRegex(ValueError, "only 'person'"):
            self.detect(baseline, np.zeros((100, 100, 3), dtype=np.uint8), person_model=specialist)

    def test_model_display_uses_training_run_name_for_best_checkpoint(self):
        self.assertEqual(
            self.display_name(Path('.codex-build/training_runs/person_v2/weights/best.pt')),
            'person_v2',
        )

    def test_missing_required_head_model_fails_with_actionable_message(self):
        self.assertEqual(self.require_model(Path("exists.pt")), Path("exists.pt"))
        with self.assertRaisesRegex(FileNotFoundError, "SMART_ROOM_HEAD_MODEL"):
            self.require_model(Path("missing.pt"))


if __name__ == "__main__":
    unittest.main()
