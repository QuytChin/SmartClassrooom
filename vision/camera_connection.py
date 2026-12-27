"""Small policies for keeping a classroom webcam connection stable."""


class CameraReadMonitor:
    """Ignore brief frame drops and signal only a sustained camera failure."""

    def __init__(self, failure_limit: int = 3):
        if failure_limit < 1:
            raise ValueError("failure_limit must be at least 1")
        self.failure_limit = failure_limit
        self.consecutive_failures = 0

    def observe(self, read_ok: bool) -> bool:
        if read_ok:
            self.consecutive_failures = 0
            return True
        self.consecutive_failures += 1
        return self.consecutive_failures < self.failure_limit

    def reset(self) -> None:
        self.consecutive_failures = 0


def reconnect_due(now: float, last_attempt: float, interval: float) -> bool:
    """Return whether a monotonic reconnect interval has elapsed."""
    return now - last_attempt >= interval


def should_attempt_reconnect(
    camera_open: bool,
    retry_enabled: bool,
    user_inspecting_static_image: bool,
    now: float,
    last_attempt: float,
    interval: float,
) -> bool:
    """Retry missing camera only when auto-retry is enabled and no static scan is pinned."""
    if camera_open or not retry_enabled or user_inspecting_static_image:
        return False
    return reconnect_due(now, last_attempt, interval)
