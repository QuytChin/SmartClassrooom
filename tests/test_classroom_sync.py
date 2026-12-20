"""Contract tests without opening cameras, models, or the project database."""
import ast
import io
from pathlib import Path
import threading
import unittest
from unittest.mock import Mock, patch

from fastapi import HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional

from vision.classroom_sync import ClassroomSync


class CameraContractTests(unittest.TestCase):
    def setUp(self):
        tree = ast.parse(Path("server.py").read_text(encoding="utf-8"))
        names = {"CameraObservationPayload", "CameraEventPayload",
                 "push_camera_observation", "push_camera_event"}
        nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
        for node in nodes:
            if isinstance(node, ast.FunctionDef):
                node.decorator_list = []
        self.db = Mock()
        self.ns = dict(BaseModel=BaseModel, Field=Field, List=List, Optional=Optional,
                       HTTPException=HTTPException, state_lock=threading.Lock(),
                       active_session={"id": 3}, classroom_observation={},
                       db=self.db, time=Mock(time=lambda: 100))
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "server_contract", "exec"), self.ns)

    def test_old_session_event_does_not_write(self):
        payload = self.ns["CameraEventPayload"](session_id=2, event_type="TURN")
        with self.assertRaises(HTTPException) as error:
            self.ns["push_camera_event"](payload)
        self.assertEqual(error.exception.status_code, 409)
        self.db.log_behavior_event.assert_not_called()

    def test_current_event_is_written_once(self):
        payload = self.ns["CameraEventPayload"](
            session_id=3, event_type="TURN", student_id="S1", duration_sec=4)
        self.ns["push_camera_event"](payload)
        self.db.log_behavior_event.assert_called_once()
        self.db.record_inattentive.assert_not_called()

    def test_old_observation_does_not_change_dashboard(self):
        payload = self.ns["CameraObservationPayload"](session_id=2, observed_count=9)
        with self.assertRaises(HTTPException):
            self.ns["push_camera_observation"](payload)
        self.assertEqual(self.ns["classroom_observation"], {})

    def test_observation_uses_current_session(self):
        payload = self.ns["CameraObservationPayload"](
            session_id=3, observed_count=2, person_count=4,
            head_confidence=0.15, person_confidence=0.20,
            detection_fps=8.5, processing_fps=12.0,
            cpu_usage_percent=31.2, ram_usage_percent=58.4,
            app_memory_mb=734.0, model_name="yolo26n-head-person.pt",
            input_resolution="1280x720", camera_index=0,
        )
        self.ns["push_camera_observation"](payload)
        observation = self.ns["classroom_observation"]
        self.assertEqual(observation["observed_count"], 2)
        self.assertEqual(observation["person_count"], 4)
        self.assertEqual(observation["head_confidence"], 0.15)
        self.assertEqual(observation["person_confidence"], 0.2)
        self.assertEqual(observation["detection_fps"], 8.5)
        self.assertEqual(observation["processing_fps"], 12.0)
        self.assertEqual(observation["model_name"], "yolo26n-head-person.pt")
        self.assertEqual(observation["input_resolution"], "1280x720")

    def test_client_snapshot_and_latest_observation_are_isolated(self):
        client = ClassroomSync("http://localhost:8080/")
        client._state = {"session": {"id": 3}}
        snapshot, _ = client.snapshot()
        snapshot["session"]["id"] = 4
        self.assertEqual(client.snapshot()[0]["session"]["id"], 3)
        client.observe({"observed_count": 1})
        payload = {"observed_count": 2}
        client.observe(payload)
        payload["observed_count"] = 99
        self.assertEqual(client._observation["observed_count"], 2)

    def test_camera_api_token_is_sent_as_bearer(self):
        client = ClassroomSync("http://localhost:8080", "secret-camera-token")
        with patch("vision.classroom_sync.urllib.request.urlopen",
                   return_value=io.BytesIO(b"{}")) as open_url:
            client._request("/api/health")
        request = open_url.call_args.args[0]
        self.assertEqual(request.get_header("Authorization"), "Bearer secret-camera-token")

    def test_camera_does_not_own_attendance_or_session_writes(self):
        tree = ast.parse(Path("smart_room.py").read_text(encoding="utf-8"))
        forbidden = {"create_session", "finish_session", "mark_attendance",
                     "log_behavior_event", "record_inattentive"}
        calls = {n.func.attr for n in ast.walk(tree)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
        self.assertFalse(calls & forbidden)

    def test_worker_sends_observation_and_event_with_original_session(self):
        client = ClassroomSync("http://localhost:8080")
        calls = []

        def request(path, payload=None):
            calls.append((path, payload))
            if path == "/api/camera/event":
                client._stop.set()
            return {"session": {"id": 4}, "attendance": []}

        client._request = request
        client.observe({"session_id": 3, "observed_count": 2})
        client.event({"session_id": 3, "event_type": "TURN"})
        client._run()
        self.assertEqual([p for p, _ in calls], [
            "/api/dashboard", "/api/camera/observation", "/api/camera/event"])
        self.assertEqual(calls[-1][1]["session_id"], 3)
        self.assertEqual(client.snapshot()[0]["session"]["id"], 4)


if __name__ == "__main__":
    unittest.main()
