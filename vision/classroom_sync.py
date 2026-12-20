"""Background transport for the classroom camera; the server owns attendance."""

import copy
import json
import queue
import threading
import time
import urllib.request


class ClassroomSync:
    def __init__(self, server_url, token=""):
        self.server_url = server_url.rstrip("/")
        self.token = token
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._events = queue.Queue(maxsize=64)
        self._checkins = queue.Queue(maxsize=64)
        self._observation = None
        self._state = None
        self._error = ""
        self._thread = None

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
        state = self._request("/api/dashboard")
        int(state["session"]["id"])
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
        try:
            self._events.put_nowait(copy.deepcopy(payload))
        except queue.Full:
            with self._lock:
                self._error = "Hang doi su kien day; mot su kien chua duoc gui"

    def checkin(self, payload):
        try:
            self._checkins.put_nowait(copy.deepcopy(payload))
        except queue.Full:
            pass

    def _run(self):
        next_poll = 0.0
        while not self._stop.is_set():
            try:
                if time.monotonic() >= next_poll:
                    next_poll = time.monotonic() + 2.0
                    state = self._request("/api/dashboard")
                    with self._lock:
                        self._state = state
                        self._error = ""
                with self._lock:
                    observation = self._observation
                    self._observation = None
                if observation is not None:
                    self._request("/api/camera/observation", observation)
                try:
                    event = self._events.get_nowait()
                except queue.Empty:
                    event = None
                if event is not None:
                    # No blind retry: without durable event IDs an uncertain
                    # response must not result in duplicate behavior records.
                    self._request("/api/camera/event", event)
                try:
                    ci = self._checkins.get_nowait()
                except queue.Empty:
                    ci = None
                if ci is not None:
                    self._request("/api/camera/checkin", ci)
            except Exception as error:
                with self._lock:
                    self._error = f"Loi dong bo camera: {error}"
                print(f"[CAMERA SYNC] {error}")
            self._stop.wait(0.1)

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
