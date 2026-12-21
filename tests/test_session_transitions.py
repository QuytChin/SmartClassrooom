"""Session transition invariants without opening the production database."""
import ast
from datetime import datetime
from pathlib import Path
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock


class SessionTransitionTests(unittest.TestCase):
    def test_recovered_session_uses_persisted_start_time(self):
        tree = ast.parse(Path("server.py").read_text(encoding="utf-8"))
        function = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "_session_started_ts"
        )
        function.decorator_list = []
        namespace = {"datetime": datetime, "time": SimpleNamespace(time=lambda: 999.0)}
        exec(compile(ast.Module(body=[function], type_ignores=[]), "session_start", "exec"), namespace)

        observed = namespace["_session_started_ts"]("2026-12-21 10:30:00")
        expected = datetime(2026, 12, 21, 10, 30).timestamp()
        self.assertEqual(observed, expected)
        self.assertEqual(namespace["_session_started_ts"]("invalid"), 999.0)

    def test_closing_session_finishes_it_and_clears_live_telemetry(self):
        tree = ast.parse(Path("server.py").read_text(encoding="utf-8"))
        function = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "close_active_session"
        )
        function.decorator_list = []
        observation = {
            "updated_at": 100.0, "camera_online": True, "fps": 20.0,
            "observed_count": 8, "person_count": 6, "model_name": "candidate.pt",
            "observed_students": [{"student_id": "S1"}],
        }
        db = Mock()
        namespace = {
            "state_lock": threading.RLock(),
            "active_session": {"id": 10, "class_name": "CLASS_A", "is_open": True},
            "classroom_observation": observation,
            "db": db,
        }
        exec(compile(ast.Module(body=[function], type_ignores=[]), "close_session", "exec"), namespace)

        result = namespace["close_active_session"]()

        db.finish_session.assert_called_once_with(10, 8, 0.0)
        self.assertFalse(result["session"]["is_open"])
        self.assertFalse(observation["camera_online"])
        self.assertEqual(observation["observed_count"], 0)
        self.assertEqual(observation["person_count"], 0)
        self.assertEqual(observation["observed_students"], [])

    def test_closing_session_twice_is_idempotent(self):
        tree = ast.parse(Path("server.py").read_text(encoding="utf-8"))
        function = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "close_active_session"
        )
        function.decorator_list = []
        db = Mock()
        namespace = {
            "state_lock": threading.RLock(),
            "active_session": {"id": 10, "class_name": "CLASS_A", "is_open": False},
            "classroom_observation": {},
            "db": db,
        }
        exec(compile(ast.Module(body=[function], type_ignores=[]), "close_session", "exec"), namespace)

        result = namespace["close_active_session"]()

        db.finish_session.assert_not_called()
        self.assertTrue(result["already_closed"])

    def test_opening_a_session_clears_previous_camera_telemetry(self):
        tree = ast.parse(Path("server.py").read_text(encoding="utf-8"))
        function = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "open_new_session"
        )
        function.decorator_list = []
        observation = {
            "updated_at": 100.0,
            "camera_online": True,
            "fps": 18.0,
            "observed_count": 12,
            "person_count": 7,
            "head_confidence": 0.4,
            "person_confidence": 0.35,
            "detection_fps": 16.0,
            "processing_fps": 18.0,
            "cpu_usage_percent": 30.0,
            "ram_usage_percent": 50.0,
            "app_memory_mb": 700.0,
            "model_name": "model.pt",
            "input_resolution": "960x540",
            "camera_index": 2,
            "unknown_count": 4,
            "facing": 5,
            "distracted": 2,
            "unknown_pose": 3,
            "observed_students": [{"student_id": "S1"}],
        }
        db = Mock()
        db.create_session.return_value = (11, datetime(2026, 12, 21, 10, 30))
        namespace = {
            "state_lock": threading.RLock(),
            "active_session": {
                "id": 10,
                "class_name": "Old class",
                "started_at": "old",
                "started_ts": 1.0,
            },
            "classroom_observation": observation,
            "db": db,
            "time": SimpleNamespace(time=lambda: 200.0),
            "NewSessionPayload": object,
        }
        exec(compile(ast.Module(body=[function], type_ignores=[]), "session_transition", "exec"), namespace)

        result = namespace["open_new_session"](SimpleNamespace(class_name="New class"))

        db.finish_session.assert_called_once_with(10, 12, 0.0)
        db.create_session.assert_called_once_with("New class")
        self.assertEqual(result["session"]["id"], 11)
        self.assertIsNone(observation["updated_at"])
        self.assertFalse(observation["camera_online"])
        self.assertEqual(observation["observed_count"], 0)
        self.assertEqual(observation["person_count"], 0)
        self.assertEqual(observation["observed_students"], [])
        self.assertEqual(observation["model_name"], "")


if __name__ == "__main__":
    unittest.main()
