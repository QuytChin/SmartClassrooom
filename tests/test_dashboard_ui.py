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
        for name in ("savePublicUrl", "approveStudent", "downloadExport", "deleteStudent", "resolveManual"):
            start = self.script.index(f"function {name}(")
            end = self.script.find("\n    async function ", start + 1)
            sync_end = self.script.find("\n    function ", start + 1)
            if sync_end > 0 and (end < 0 or sync_end < end): end = sync_end
            if end < 0:
                end = len(self.script)
            with self.subTest(action=name):
                self.assertTrue(any(term in self.script[start:end] for term in ("performDashboardAction(", "fetch(", "showConfirm(")))

    def test_student_edit_and_session_flows_use_in_page_dialogs(self):
        self.assertIn('<dialog id="studentDialog"', self.html)
        self.assertIn('<dialog id="sessionDialog"', self.html)
        self.assertIn('id="studentStatusInput"', self.html)
        self.assertIn('id="studentForm"', self.html)
        self.assertIn('id="confirmDialog"', self.html)
        self.assertNotIn("prompt(", self.script)
        self.assertIn('"/api/students"', self.script)
        self.assertNotIn('+ Thêm sinh viên</button>', self.html)
        self.assertNotIn('admin-only', self.html)

    def test_qr_rotation_countdown_and_session_csv_are_visible(self):
        self.assertIn('id="qrCountdown"', self.html)
        self.assertIn("function updateQrCountdown()", self.script)
        self.assertIn("setInterval(updateQrCountdown, 1000);", self.script)
        self.assertIn("/api/export','diem-danh.csv", self.html)

    def test_overview_fills_the_right_column_with_summary_cards(self):
        self.assertIn('class="dashboard-right-bottom"', self.html)
        self.assertIn('grid-template-columns:minmax(280px,340px) minmax(0,1fr)', self.html)
        self.assertIn('class="card settings-card" id="settings"', self.html)
        self.assertIn('.settings-card { display:none; }', self.html)
        self.assertIn('.app-shell[data-page="settings"] .settings-card { display:block; }', self.html)
        self.assertIn('.app-shell[data-page="settings"] .kpis,.app-shell[data-page="settings"] .side-column,.app-shell[data-page="settings"] .dashboard-right-bottom', self.html)
        self.assertIn('class="student-table"', self.html)
        self.assertIn('.student-table { table-layout:fixed; }', self.html)
        self.assertIn('<td><div class="student-actions">', self.script)


if __name__ == "__main__":
    unittest.main()
