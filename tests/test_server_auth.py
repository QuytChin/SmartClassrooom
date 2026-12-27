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


class ServerAuthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tree = ast.parse(Path("server.py").read_text(encoding="utf-8"))
        names = {"_make_qr_token", "_verify_qr_token", "require_staff",
                 "require_camera", "verify_mobile_request"}
        functions = [node for node in tree.body
                     if isinstance(node, ast.FunctionDef) and node.name in names]
        namespace = {
            "hashlib": hashlib, "hmac": hmac, "time": time,
            "secrets": secrets, "threading": threading,
            "HTTPException": HTTPException, "Optional": Optional,
            "HTTPBasicCredentials": type("HTTPBasicCredentials", (), {}),
            "HTTPAuthorizationCredentials": type("HTTPAuthorizationCredentials", (), {}),
            "Depends": lambda _security: None, "staff_auth": object(),
            "camera_auth": object(), "ADMIN_TOKEN": "admin-test-token",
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
        staff = SimpleNamespace(username="teacher", password="admin-test-token")
        camera = SimpleNamespace(scheme="Bearer", credentials="camera-test-token")
        self.auth["require_staff"](staff)
        self.auth["require_camera"](camera)
        with self.assertRaises(HTTPException):
            self.auth["require_staff"](SimpleNamespace(username="student", password="admin-test-token"))
        with self.assertRaises(HTTPException):
            self.auth["require_camera"](SimpleNamespace(scheme="Bearer", credentials="wrong"))

    def test_admin_routes_have_staff_dependency_and_camera_routes_have_bearer_dependency(self):
        expected = {
            "/": "require_staff", "/dashboard": "require_staff",
            "/api/faces/{student_id}.jpg": "require_staff",
            "/api/config/public-url": "require_staff", "/api/qr": "require_staff",
            "/api/classes": "require_staff",
            "/api/classes/{class_id}/members": "require_staff",
            "/api/classes/{class_id}/members/{student_id}": "require_staff",
            "/api/classes/{class_id}/import-csv": "require_staff",
            "/api/classes/{class_id}/report": "require_staff",
            "/api/classes/{class_id}/export": "require_staff",
            "/api/sessions": "require_staff",
            "/api/session/select": "require_staff",
            "/api/session/mode": "require_staff",
            "/api/session/open": "require_staff", "/api/session/close": "require_staff",
            "/api/session/{session_id}/excuse": "require_staff",
            "/api/dashboard": "require_staff",
            "/api/students/{student_id}/approve": "require_staff",
            "/api/students/{student_id}": "require_staff",
            "/api/export": "require_staff",
            "/api/export/summary.json": "require_staff",
            "/api/manual-request/{request_id}/resolve": "require_staff",
            "/api/camera/state": "require_camera",
            "/api/camera/observation": "require_camera",
            "/api/camera/event": "require_camera",
            "/api/camera/checkin": "require_camera",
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
                seen[route.value] = next(iter(dep_names & {"require_staff", "require_camera"}), "")
        for path, dependency in expected.items():
            with self.subTest(path=path):
                self.assertEqual(seen.get(path), dependency)


if __name__ == "__main__":
    unittest.main()
