"""Background transport for the classroom camera; the server owns attendance."""

import copy
import json
import queue
import threading
import time
import uuid
import urllib.error
import urllib.request


def _describe_http_error(error):
    """Summarize server validation errors without echoing submitted field values."""
    code = getattr(error, "code", None)
    try:
        response = json.loads(error.read(8192).decode("utf-8"))
        detail = response.get("detail") if isinstance(response, dict) else None
        if isinstance(detail, list):
            items = []
            for item in detail[:8]:
                if not isinstance(item, dict):
                    continue
                location = ".".join(str(part) for part in item.get("loc", []))
                message = str(item.get("msg", "invalid value"))[:120]
                items.append(f"{location}: {message}" if location else message)
            if items:
                return f"HTTP {code}: " + "; ".join(items)
        if isinstance(detail, str):
            return f"HTTP {code}: {detail[:200]}"
    except (AttributeError, UnicodeDecodeError, json.JSONDecodeError, OSError):
        pass
    return f"HTTP {code}" if code is not None else str(error)


class ClassroomSync:
    def __init__(self, server_url, token="", outbox_db=None):
        self.server_url = server_url.rstrip("/")
        self.token = token
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._events = queue.Queue(maxsize=64)
        self._checkins = queue.Queue(maxsize=64)
        self._pending_event = None
        self._pending_checkin = None
        self._pending_retry_at = {"_pending_event": 0.0, "_pending_checkin": 0.0}
        self._pending_retry_attempts = {"_pending_event": 0, "_pending_checkin": 0}
        self._observation = None
        self._state = None
        self._error = ""
        self._thread = None
        self._outbox_db = outbox_db

    def _restore_outbox(self):
        if self._outbox_db is None:
            return
        for kind, queue_name in (("event", "_events"), ("checkin", "_checkins")):
            work_queue = getattr(self, queue_name)
            for payload in self._outbox_db.list_camera_messages(kind, work_queue.maxsize):
                work_queue.put_nowait(payload)

    def _request(self, path, payload=None):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(
            self.server_url + path, data=data,
            headers=headers,
            method="GET" if payload is None else "POST",
        )
        with urllib.request.urlopen(req, timeout=1.5) as response:
            return json.load(response)

    def connect(self):
        # Fail before opening the camera rather than creating another session.
        state = self._request("/api/camera/state")
        int(state["session"]["id"])
        self._restore_outbox()
        with self._lock:
            self._state = state
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return state

    def snapshot(self):
        with self._lock:
            return copy.deepcopy(self._state), self._error

    def observe(self, payload):
        # Keep only the most recent observation during a slow connection.
        with self._lock:
            self._observation = copy.deepcopy(payload)

    def event(self, payload):
        payload = copy.deepcopy(payload)
        payload.setdefault("event_id", uuid.uuid4().hex)
        try:
            if self._outbox_db is not None and not self._outbox_db.enqueue_camera_message(
                "event", payload, self._events.maxsize
            ):
                return
            self._events.put_nowait(payload)
        except OverflowError:
            with self._lock:
                self._error = "Hàng đợi sự kiện đầy, một sự kiện chưa được gửi"
        except queue.Full:
            with self._lock:
                self._error = "Hàng đợi sự kiện đầy, một sự kiện chưa được gửi"
        except Exception as error:
            with self._lock:
                self._error = f"Không lưu được sự kiện vào hàng đợi: {error}"

    def checkin(self, payload):
        try:
            payload = copy.deepcopy(payload)
            if self._outbox_db is not None and not self._outbox_db.enqueue_camera_message(
                "checkin", payload, self._checkins.maxsize
            ):
                return
            self._checkins.put_nowait(payload)
        except OverflowError:
            with self._lock:
                self._error = "Hàng đợi điểm danh đầy, một yêu cầu chưa được gửi"
        except queue.Full:
            with self._lock:
                self._error = "Hàng đợi điểm danh đầy, một yêu cầu chưa được gửi"
        except Exception as error:
            with self._lock:
                self._error = f"Không lưu được điểm danh vào hàng đợi: {error}"

    def _send_pending(self, queue_name, pending_name, path):
        pending = getattr(self, pending_name)
        work_queue = getattr(self, queue_name)
        if pending is None:
            try:
                pending = work_queue.get_nowait()
            except queue.Empty:
                return
            setattr(self, pending_name, pending)
        if time.monotonic() < self._pending_retry_at[pending_name]:
            return
        try:
            self._request(path, pending)
        except urllib.error.HTTPError as error:
            # A stale session, bad payload, or denied request will not recover
            # by retrying. Network failures and server errors keep the same
            # item pending; event_id and the attendance uniqueness key make
            # retries safe after an ambiguous timeout.
            if 400 <= error.code < 500 and error.code != 429:
                work_queue.task_done()
                self._ack_outbox(pending_name, pending)
                setattr(self, pending_name, None)
                self._pending_retry_at[pending_name] = 0.0
                self._pending_retry_attempts[pending_name] = 0
                if error.code != 409:  # Expected when a session changed while the item was queued.
                    with self._lock:
                        self._error = f"Máy chủ từ chối {path}: HTTP {error.code}"
                return
            self._defer_pending(pending_name)
            raise
        except Exception:
            self._defer_pending(pending_name)
            raise
        work_queue.task_done()
        self._ack_outbox(pending_name, pending)
        setattr(self, pending_name, None)
        self._pending_retry_at[pending_name] = 0.0
        self._pending_retry_attempts[pending_name] = 0

    def _ack_outbox(self, pending_name, payload):
        if self._outbox_db is None:
            return
        kind = "event" if pending_name == "_pending_event" else "checkin"
        try:
            self._outbox_db.delete_camera_message(kind, payload)
        except Exception as error:
            with self._lock:
                self._error = f"Lỗi xóa mục đã gửi: {error}"

    def _defer_pending(self, pending_name):
        attempts = self._pending_retry_attempts[pending_name] + 1
        self._pending_retry_attempts[pending_name] = attempts
        delay = min(0.25 * (2 ** min(attempts - 1, 5)), 5.0)
        self._pending_retry_at[pending_name] = time.monotonic() + delay

    def _run(self):
        next_poll = 0.0
        while not self._stop.is_set():
            try:
                if time.monotonic() >= next_poll:
                    next_poll = time.monotonic() + 2.0
                    state = self._request("/api/camera/state")
                    with self._lock:
                        self._state = state
                        if self._error.startswith("Lỗi đồng bộ camera:"):
                            self._error = ""
                with self._lock:
                    observation = self._observation
                    self._observation = None
                if observation is not None:
                    self._request("/api/camera/observation", observation)
                self._send_pending("_events", "_pending_event", "/api/camera/event")
                self._send_pending("_checkins", "_pending_checkin", "/api/camera/checkin")
            except Exception as error:
                message = (
                    _describe_http_error(error)
                    if isinstance(error, urllib.error.HTTPError) else str(error)
                )
                with self._lock:
                    self._error = f"Lỗi đồng bộ camera: {message}"
                print(f"[CAMERA SYNC] {message}")
            self._stop.wait(0.1)

    def close(self):
        # Best effort delivery before shutdown; remaining messages are durable
        # and will be replayed with the SAME event IDs on the next connection.
        if self._thread is not None:
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline and (self._events.unfinished_tasks or self._checkins.unfinished_tasks):
                if self._stop.wait(.05):
                    break
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
