"""Cross-class API isolation tests without importing the DB-owning server."""
import ast
from pathlib import Path
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from fastapi import HTTPException


class ClassMembershipApiTests(unittest.TestCase):
    def setUp(self):
        tree = ast.parse(Path("server.py").read_text(encoding="utf-8"))
        names = {
            "checkin_preflight", "verify_checkin", "create_manual_request",
            "push_camera_checkin", "push_camera_event",
        }
        functions = [node for node in tree.body
                     if isinstance(node, ast.FunctionDef) and node.name in names]
        for function in functions:
            function.decorator_list = []
        self.db = Mock()
        self.db.get_student.return_value = {
            "student_id": "B001", "full_name": "Student B", "class_name": "CLASS_B",
            "profile_status": "active",
        }
        self.ns = {
            "HTTPException": HTTPException,
            "state_lock": threading.RLock(),
            "active_session": {"id": 7, "class_name": "CLASS_A"},
            "db": self.db,
            "time": time,
            "verify_mobile_request": lambda _sid, _token: True,
            "PreflightRequest": object,
            "VerifyCheckinRequest": object,
            "ManualRequestPayload": object,
            "CameraCheckinPayload": object,
            "CameraEventPayload": object,
        }
        exec(compile(ast.Module(body=functions, type_ignores=[]), "class_membership_api", "exec"), self.ns)

    def test_mobile_preflight_rejects_student_from_another_class(self):
        result = self.ns["checkin_preflight"](
            SimpleNamespace(student_id="B001", session_id=7, token="qr-token")
        )
        self.assertEqual(result["code"], "WRONG_CLASS")
        self.db.has_checked_in.assert_not_called()

    def test_mobile_face_verification_rejects_student_from_another_class(self):
        result = self.ns["verify_checkin"](
            SimpleNamespace(student_id="B001", session_id=7, token="qr-token", frames=[])
        )
        self.assertEqual(result["code"], "WRONG_CLASS")

    def test_mobile_manual_request_rejects_student_from_another_class(self):
        with self.assertRaises(HTTPException) as error:
            self.ns["create_manual_request"](
                SimpleNamespace(student_id="B001", session_id=7,
                                token="qr-token", reason="review")
            )
        self.assertEqual(error.exception.status_code, 403)
        self.db.create_manual_request.assert_not_called()

    def test_camera_checkin_rejects_student_from_another_class(self):
        result = self.ns["push_camera_checkin"](
            SimpleNamespace(student_id="B001", session_id=7, similarity=.9)
        )
        self.assertEqual(result["code"], "WRONG_CLASS")
        self.db.mark_attendance.assert_not_called()

    def test_camera_event_rejects_student_from_another_class(self):
        with self.assertRaises(HTTPException) as error:
            self.ns["push_camera_event"](
                SimpleNamespace(session_id=7, student_id="B001", track_id=1,
                                event_type="TURN", duration_sec=1.0, event_id="event-12345678")
            )
        self.assertEqual(error.exception.status_code, 409)
        self.db.log_behavior_event.assert_not_called()


if __name__ == "__main__":
    unittest.main()
