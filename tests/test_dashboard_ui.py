"""Dashboard browser-flow contracts for backend failures."""
from pathlib import Path
import re
import unittest


class DashboardUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        html = Path("web/dashboard.html").read_text(encoding="utf-8")
        scripts = re.findall(r"<script>(.*?)</script>", html, flags=re.S)
        if len(scripts) != 1:
            raise AssertionError(f"Expected one inline dashboard script, found {len(scripts)}")
        cls.html = html
        cls.script = scripts[0]

    def test_dashboard_surfaces_backend_and_authentication_failures(self):
        self.assertIn('id="dashboardStatus" role="status" aria-live="polite"', self.html)
        self.assertIn('if (!response.ok) throw new Error(`Dashboard request failed (${response.status})`);', self.script)
        self.assertIn("setDashboardStatus(\"Mất kết nối máy chủ hoặc phiên đăng nhập hết hạn. Dữ liệu đang hiển thị có thể đã cũ.\");", self.script)

    def test_dashboard_clears_error_after_a_successful_refresh(self):
        clear_status = self.script.index('setDashboardStatus("");')
        catch_status = self.script.index("setDashboardStatus(\"Mất kết nối máy chủ")
        self.assertLess(clear_status, catch_status)

    def test_dashboard_refresh_has_a_timeout_and_does_not_overlap(self):
        self.assertIn("if (dashboardRefreshInProgress) return;", self.script)
        self.assertIn("setTimeout(() => requestController.abort(), 8000)", self.script)
        self.assertIn("signal: requestController.signal", self.script)
        self.assertIn("dashboardRefreshInProgress = false;", self.script)

    def test_dashboard_actions_show_success_and_api_errors_as_text(self):
        self.assertIn('id="dashboardActionStatus" role="status" aria-live="polite"', self.html)
        self.assertIn("status.textContent = message;", self.script)
        self.assertIn("if (!response.ok || payload?.ok === false)", self.script)
        self.assertIn("setActionStatus(`${failureMessage}${detail}`, \"error\");", self.script)
        for name in (
            "savePublicUrl", "approveStudent", "editStudent", "deleteStudent",
            "resolveManual", "openNewSession", "closeSession",
        ):
            start = self.script.index(f"async function {name}(")
            end = self.script.find("\n    async function ", start + 1)
            if end < 0:
                end = len(self.script)
            with self.subTest(action=name):
                self.assertIn("performDashboardAction(", self.script[start:end])


if __name__ == "__main__":
    unittest.main()
