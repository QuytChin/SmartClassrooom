"""Static browser-flow contracts for stale and closed check-in sessions."""
from pathlib import Path
import re
import unittest


class CheckinUiSessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        html = Path("web/checkin.html").read_text(encoding="utf-8")
        scripts = re.findall(r"<script>(.*?)</script>", html, flags=re.S)
        if len(scripts) != 1:
            raise AssertionError(f"Expected one inline check-in script, found {len(scripts)}")
        cls.script = scripts[0]

    def test_session_is_verified_before_camera_permission_is_requested(self):
        gate = self.script.index("if (!(await refreshSessionStatus(true))) {")
        camera_request = self.script.index("navigator.mediaDevices.getUserMedia")
        self.assertLess(gate, camera_request)

    def test_backend_status_poll_recovers_from_initial_network_failure(self):
        timer = self.script.index("if (sessionStatusTimer === null) sessionStatusTimer = setInterval(refreshSessionStatus, 5000);")
        initial_check = self.script.index("if (!(await refreshSessionStatus(true))) {")
        self.assertLess(timer, initial_check)
        self.assertIn("cameraInitializationStarted = false;\n        return;", self.script)
        self.assertIn("void runDiagnosticsAndCamera();", self.script)

    def test_closed_or_changed_session_stops_camera_stream(self):
        status_refresh = self.script[self.script.index("async function refreshSessionStatus"):]
        self.assertIn("health.session_open && health.session_id === sessionId", status_refresh)
        self.assertIn("stopCamera();", status_refresh)
        self.assertIn("cameraStream.getTracks().forEach((track) => track.stop())", self.script)
        self.assertIn("setInterval(refreshSessionStatus, 5000)", self.script)

    def test_network_loss_stops_camera_and_allows_reinitialization(self):
        network_error = self.script[self.script.index("} catch (error) {", self.script.index("async function refreshSessionStatus")):]
        self.assertIn("if (cameraStream)", network_error)
        self.assertIn("stopCamera();\n          cameraInitializationStarted = false;", network_error)
        self.assertIn("!previouslyValid && sessionValid && !cameraInitializationStarted", self.script)

    def test_checkin_and_manual_request_require_a_current_session(self):
        self.assertIn("if (!cameraReady || !sessionValid) return;", self.script)
        self.assertIn("if (!sessionValid) {", self.script[self.script.index("async function requestManualApproval"):])

    def test_current_prompt_and_wait_indicator(self):
        html = Path("web/checkin.html").read_text(encoding="utf-8")
        self.assertNotIn('id="enrollStepper"', html)
        self.assertNotIn('id="authGuide"', html)
        self.assertIn('steps[step]', self.script)
        self.assertIn('if (accepted) return;', self.script)
        prompts = ["Chớp mắt một lần", "Quay nhẹ đầu", "Nhìn thẳng trở lại",
                   'loader.classList.remove("hidden")', 'fetch("/api/checkin/verify"',
                   'loader.classList.add("hidden")']
        positions = [self.script.index(value) for value in prompts]
        self.assertEqual(positions, sorted(positions))


if __name__ == "__main__":
    unittest.main()
