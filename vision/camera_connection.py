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
