"""Small security contract tests without importing the DB-owning server module."""
import ast
import hashlib
import hmac
from pathlib import Path
import secrets
import threading
import time
import unittest
from types import SimpleNamespace
from typing import Optional

from fastapi import HTTPException
import base64


class ServerAuthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tree = ast.parse(Path("server.py").read_text(encoding="utf-8"))
        names = {"_make_qr_token", "_verify_qr_token", "_authenticate_staff",
                 "_encode_staff_session", "_decode_staff_session", "require_staff",
                 "require_camera", "verify_mobile_request"}
        functions = [node for node in tree.body
                     if isinstance(node, ast.FunctionDef) and node.name in names]
        namespace = {
            "hashlib": hashlib, "hmac": hmac, "base64": base64, "time": time,
            "secrets": secrets, "threading": threading,
            "HTTPException": HTTPException, "Optional": Optional,
            "HTTPBasicCredentials": type("HTTPBasicCredentials", (), {}),
            "HTTPAuthorizationCredentials": type("HTTPAuthorizationCredentials", (), {}),
            "Depends": lambda _security: None, "staff_auth": object(),
            "camera_auth": object(), "ADMIN_TOKEN": "admin-test-token",
            "TEACHER_PASSWORD": "teacher-test-password",
            "SESSION_SIGNING_SECRET": b"test-session-secret", "STAFF_SESSION_SECONDS": 600,
            "STAFF_COOKIE_NAME": "smart_room_staff", "Request": type("Request", (), {}),
            "CAMERA_TOKEN": "camera-test-token", "QR_SECRET": b"qr-test-secret",
            "QR_ROTATE_SECONDS": 300, "QR_TOKEN_HEX_LENGTH": 32,
            "state_lock": threading.RLock(),
            "active_session": {"id": 7},
        }
        module = ast.Module(body=functions, type_ignores=[])
        exec(compile(module, "server_auth_contract", "exec"), namespace)
        cls.auth = namespace
        cls.tree = tree

    def test_qr_is_required_and_tied_to_current_session(self):
        current_slot = int(time.time() // 300)
        token = self.auth["_make_qr_token"](7, current_slot)
        self.assertEqual(len(token), 32)
        self.assertRegex(token, r"^[0-9a-f]{32}$")
        self.assertFalse(self.auth["_verify_qr_token"](7, None))
        self.assertTrue(self.auth["verify_mobile_request"](7, token))
        self.assertFalse(self.auth["verify_mobile_request"](8, token))
        self.assertFalse(self.auth["verify_mobile_request"](7, "invalid"))
        self.auth["active_session"]["is_open"] = False
        self.assertFalse(self.auth["verify_mobile_request"](7, token))

    def test_minted_qr_token_satisfies_all_phone_payload_schemas(self):
        token_length = next(
            node.value.value for node in self.tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "QR_TOKEN_HEX_LENGTH"
                    for target in node.targets)
            and isinstance(node.value, ast.Constant)
        )
        request_models = {"PreflightRequest", "VerifyCheckinRequest", "EnrollRequest", "ManualRequestPayload"}
        minimums = {}
        for node in self.tree.body:
            if not isinstance(node, ast.ClassDef) or node.name not in request_models:
                continue
            for field in node.body:
                if not isinstance(field, ast.AnnAssign) or not isinstance(field.target, ast.Name):
                    continue
                if field.target.id != "token":
                    continue
                if not isinstance(field.value, ast.Call):
                    minimums[node.name] = 0
                    continue
                minimum = next((kw.value.value for kw in field.value.keywords
                                if kw.arg == "min_length" and isinstance(kw.value, ast.Constant)), 0)
                minimums[node.name] = minimum
        self.assertEqual(set(minimums), request_models)
        self.assertGreaterEqual(token_length, max(minimums.values()))

    def test_staff_and_camera_credentials_are_checked(self):
        staff = SimpleNamespace(username="teacher", password="teacher-test-password")
        camera = SimpleNamespace(scheme="Bearer", credentials="camera-test-token")
        self.assertEqual(self.auth["require_staff"](SimpleNamespace(cookies={}), staff)["role"], "teacher")
        self.auth["require_camera"](camera)
        with self.assertRaises(HTTPException):
            self.auth["require_staff"](SimpleNamespace(cookies={}), SimpleNamespace(username="student", password="teacher-test-password"))
        with self.assertRaises(HTTPException):
            self.auth["require_staff"](SimpleNamespace(cookies={}), SimpleNamespace(username="admin", password="admin-test-password"))
        with self.assertRaises(HTTPException):
            self.auth["require_camera"](SimpleNamespace(scheme="Bearer", credentials="wrong"))

    def test_signed_cookie_for_unconfigured_user_is_rejected(self):
        payload = base64.urlsafe_b64encode(f"outsider|{int(time.time()) + 60}".encode()).rstrip(b"=").decode()
        signature = hmac.new(b"test-session-secret", payload.encode(), hashlib.sha256).hexdigest()
        self.assertIsNone(self.auth["_decode_staff_session"](f"{payload}.{signature}"))

    def test_registration_allows_duplicate_names_and_teacher_has_no_admin_role(self):
        functions = {node.name: node for node in self.tree.body if isinstance(node, ast.FunctionDef)}
        for name in ("create_student", "update_student", "enroll_student"):
            with self.subTest(function=name):
                calls = [node for node in ast.walk(functions[name]) if isinstance(node, ast.Call)]
                self.assertFalse(any(isinstance(node.func, ast.Attribute) and node.func.attr == "find_student_by_name"
                                     for node in calls))
        self.assertNotIn("require_admin", functions)
        self.assertFalse(any(isinstance(node, ast.Constant) and node.value == "admin"
                             for node in ast.walk(functions["_authenticate_staff"])))

    def test_admin_routes_have_staff_dependency_and_camera_routes_have_bearer_dependency(self):
        expected = {
            ("get", "/api/faces/{student_id}.jpg"): "require_staff",
            ("post", "/api/config/public-url"): "require_staff", ("get", "/api/qr"): "require_staff",
            ("post", "/api/session/open"): "require_staff", ("post", "/api/session/close"): "require_staff",
            ("get", "/api/dashboard"): "require_staff",
            ("post", "/api/students/{student_id}/approve"): "require_staff",
            ("put", "/api/students/{student_id}"): "require_staff",
            ("post", "/api/students"): "require_staff",
            ("get", "/api/export"): "require_staff",
            ("get", "/api/export/summary.json"): "require_staff",
            ("delete", "/api/students/{student_id}"): "require_staff",
            ("post", "/api/manual-request/{request_id}/resolve"): "require_staff",
            ("post", "/api/camera/observation"): "require_camera",
            ("post", "/api/camera/event"): "require_camera",
            ("post", "/api/camera/checkin"): "require_camera",
        }
        seen = {}
        for function in self.tree.body:
            if not isinstance(function, ast.FunctionDef):
                continue
            for decorator in function.decorator_list:
                if not isinstance(decorator, ast.Call) or not decorator.args:
                    continue
                route = decorator.args[0]
                if not isinstance(route, ast.Constant) or not isinstance(route.value, str):
                    continue
                dependencies = next((kw.value for kw in decorator.keywords
                                     if kw.arg == "dependencies"), None)
                if dependencies is None:
                    continue
                dep_names = {name.id for name in ast.walk(dependencies)
                             if isinstance(name, ast.Name)}
                method = decorator.func.attr
                seen[(method, route.value)] = next(iter(dep_names & {"require_staff", "require_camera"}), "")
        for route_key, dependency in expected.items():
            with self.subTest(method=route_key[0], path=route_key[1]):
                self.assertEqual(seen.get(route_key), dependency)


if __name__ == "__main__":
    unittest.main()
