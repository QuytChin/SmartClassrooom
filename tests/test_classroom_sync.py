"""Contract tests without opening cameras, models, or the project database."""
import ast
import io
from pathlib import Path
import threading
import unittest
import urllib.error
from unittest.mock import Mock, patch

from fastapi import HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional

from vision.classroom_sync import ClassroomSync, _describe_http_error
from database.attendance_db import AttendanceDB
import tempfile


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
                       active_session={"id": 3, "class_name": "CLASS_A"}, classroom_observation={},
                       db=self.db, time=Mock(time=lambda: 100))
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "server_contract", "exec"), self.ns)

    def test_http_validation_error_reports_field_without_echoing_value(self):
        body = (
            b'{"detail":[{"loc":["body","fps"],"msg":"Input should be less than or equal to 120",'
            b'"input":987654.0}]}'
        )
        error = urllib.error.HTTPError(
            "http://localhost/api/camera/observation", 422, "invalid payload", {}, io.BytesIO(body)
        )
        message = _describe_http_error(error)
        self.assertIn("body.fps", message)
        self.assertIn("120", message)
        self.assertNotIn("987654", message)

    def test_old_session_event_does_not_write(self):
        payload = self.ns["CameraEventPayload"](session_id=2, event_type="TURN")
        with self.assertRaises(HTTPException) as error:
            self.ns["push_camera_event"](payload)
        self.assertEqual(error.exception.status_code, 409)
        self.db.log_behavior_event.assert_not_called()

    def test_current_event_is_written_once(self):
        self.db.get_student.return_value = {"class_name": "CLASS_A"}
        payload = self.ns["CameraEventPayload"](
            session_id=3, event_id="event-12345678", event_type="TURN",
            student_id="S1", duration_sec=4)
        self.ns["push_camera_event"](payload)
        self.db.log_behavior_event.assert_called_once_with(
            session_id=3, event_type="TURN", duration_sec=4.0,
            student_id="S1", track_id=0, event_id="event-12345678",
        )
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
            "/api/camera/state", "/api/camera/observation", "/api/camera/event"])
        self.assertEqual(calls[-1][1]["session_id"], 3)
        self.assertEqual(client.snapshot()[0]["session"]["id"], 4)
        self.assertEqual(len(calls[-1][1]["event_id"]), 32)

    def test_event_retry_keeps_same_id_until_server_acknowledges(self):
        client = ClassroomSync("http://localhost:8080")
        client.event({"session_id": 3, "event_type": "TURN"})
        event_id = client._events.queue[0]["event_id"]
        client._request = Mock(side_effect=[TimeoutError("response lost"), {"ok": True}])

        with self.assertRaises(TimeoutError):
            client._send_pending("_events", "_pending_event", "/api/camera/event")
        self.assertEqual(client._pending_event["event_id"], event_id)
        self.assertEqual(client._events.qsize(), 0)
        self.assertEqual(client._events.unfinished_tasks, 1)

        client._send_pending("_events", "_pending_event", "/api/camera/event")
        self.assertEqual(client._request.call_count, 1)
        self.assertGreater(client._pending_retry_at["_pending_event"], 0)

        client._pending_retry_at["_pending_event"] = 0.0
        client._send_pending("_events", "_pending_event", "/api/camera/event")
        self.assertIsNone(client._pending_event)
        self.assertEqual(client._events.unfinished_tasks, 0)
        self.assertEqual(
            [call.args[1]["event_id"] for call in client._request.call_args_list],
            [event_id, event_id],
        )

    def test_retry_backoff_is_capped(self):
        client = ClassroomSync("http://localhost:8080")
        client._pending_retry_attempts["_pending_event"] = 20
        with patch("vision.classroom_sync.time.monotonic", return_value=100.0):
            client._defer_pending("_pending_event")
        self.assertEqual(client._pending_retry_at["_pending_event"], 105.0)

    def test_permanently_rejected_event_is_removed_from_retry_queue(self):
        client = ClassroomSync("http://localhost:8080")
        client.event({"session_id": 2, "event_type": "OLD_SESSION"})
        client._request = Mock(side_effect=urllib.error.HTTPError(
            "http://localhost/api/camera/event", 422, "invalid payload", {}, None
        ))

        client._send_pending("_events", "_pending_event", "/api/camera/event")

        self.assertIsNone(client._pending_event)
        self.assertEqual(client._events.unfinished_tasks, 0)
        self.assertIn("422", client.snapshot()[1])

    def test_stale_session_event_is_discarded_without_stale_error(self):
        client = ClassroomSync("http://localhost:8080")
        client.event({"session_id": 2, "event_type": "OLD_SESSION"})
        client._request = Mock(side_effect=urllib.error.HTTPError(
            "http://localhost/api/camera/event", 409, "old session", {}, None
        ))

        client._send_pending("_events", "_pending_event", "/api/camera/event")

        self.assertIsNone(client._pending_event)
        self.assertEqual(client._events.unfinished_tasks, 0)
        self.assertEqual(client.snapshot()[1], "")

    def test_checkin_queue_overflow_is_reported(self):
        client = ClassroomSync("http://localhost:8080")
        for i in range(client._checkins.maxsize):
            client.checkin({"session_id": 3, "student_id": str(i)})
        client.checkin({"session_id": 3, "student_id": "overflow"})
        self.assertEqual(client._checkins.qsize(), client._checkins.maxsize)
        self.assertIn("Hàng đợi điểm danh đầy", client.snapshot()[1])

    def test_queue_overflow_error_survives_successful_state_poll(self):
        client = ClassroomSync("http://localhost:8080")
        for i in range(client._checkins.maxsize + 1):
            client.checkin({"session_id": 3, "student_id": str(i)})

        def request(path, payload=None):
            if path == "/api/camera/state":
                client._stop.set()
                return {"session": {"id": 3}, "attendance": []}
            return {"ok": True}

        client._request = request
        client._run()
        self.assertIn("Hàng đợi điểm danh đầy", client.snapshot()[1])

    def test_outbox_item_survives_client_restart_until_acknowledged(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "camera.db"
            db = AttendanceDB(db_path)
            first = ClassroomSync("http://localhost:8080", outbox_db=db)
            first.event({"session_id": 3, "event_id": "restart-event-0001", "event_type": "TURN"})
            self.assertEqual(len(db.list_camera_messages("event")), 1)

            restarted_db = AttendanceDB(db_path)
            restarted = ClassroomSync("http://localhost:8080", outbox_db=restarted_db)
            restarted._restore_outbox()
            replayed = restarted._events.queue[0]
            self.assertEqual(replayed["event_id"], "restart-event-0001")
            restarted._request = Mock(return_value={"ok": True})
            restarted._send_pending("_events", "_pending_event", "/api/camera/event")

            self.assertEqual(restarted._request.call_args.args[1], replayed)
            self.assertEqual(restarted_db.list_camera_messages("event"), [])


if __name__ == "__main__":
    unittest.main()
