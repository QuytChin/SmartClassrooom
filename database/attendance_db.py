"""Quản lý cơ sở dữ liệu SQLite cho sinh viên, vector khuôn mặt và điểm danh chống trùng lặp."""

import csv
import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

from config import DB_PATH, OUTPUTS_DIR
from database.roster import RosterOperations, migrate_roster, prepare_database


class AttendanceDB(RosterOperations):
    """Cơ sở dữ liệu SQLite cục bộ lưu sinh viên, embedding 128D và lịch sử điểm danh."""

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        prepare_database(self.db_path)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS students (
                    student_id TEXT PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    class_name TEXT DEFAULT '',
                    profile_status TEXT DEFAULT 'active',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS face_embeddings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    sharpness REAL DEFAULT 0.0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    class_name TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    max_people INTEGER DEFAULT 0,
                    avg_people REAL DEFAULT 0.0
                );

                CREATE TABLE IF NOT EXISTS attendance_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    student_id TEXT NOT NULL,
                    checked_in_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    similarity REAL NOT NULL,
                    source TEXT DEFAULT 'mobile_1to1',
                    note TEXT DEFAULT '',
                    inattentive_events INTEGER DEFAULT 0,
                    inattentive_seconds REAL DEFAULT 0.0,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE,
                    FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE,
                    UNIQUE(session_id, student_id)
                );

                CREATE TABLE IF NOT EXISTS behavior_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT,
                    session_id INTEGER NOT NULL,
                    student_id TEXT,
                    track_id INTEGER DEFAULT 0,
                    event_type TEXT NOT NULL,
                    duration_sec REAL DEFAULT 0.0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS manual_requests (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    student_id TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    status TEXT DEFAULT 'pending',
                    created_at TEXT NOT NULL,
                    resolved_at TEXT,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE,
                    FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS camera_outbox (
                    outbox_key TEXT PRIMARY KEY,
                    kind TEXT NOT NULL CHECK(kind IN ('event', 'checkin')),
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_camera_outbox_kind_id
                    ON camera_outbox(kind, created_at, outbox_key);
                """
            )
            # Di chuyển schema an toàn cho DB cũ nếu thiếu cột source/note/profile_status
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(attendance_records)").fetchall()}
            if "source" not in cols:
                conn.execute("ALTER TABLE attendance_records ADD COLUMN source TEXT DEFAULT 'camera'")
            if "note" not in cols:
                conn.execute("ALTER TABLE attendance_records ADD COLUMN note TEXT DEFAULT ''")
            event_cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(behavior_events)").fetchall()
            }
            if "event_id" not in event_cols:
                conn.execute("ALTER TABLE behavior_events ADD COLUMN event_id TEXT")
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_behavior_events_event_id "
                "ON behavior_events(event_id) WHERE event_id IS NOT NULL"
            )
            scols = {r["name"] for r in conn.execute("PRAGMA table_info(students)").fetchall()}
            if "profile_status" not in scols:
                conn.execute("ALTER TABLE students ADD COLUMN profile_status TEXT DEFAULT 'active'")
            conn.execute('BEGIN IMMEDIATE')
            migrate_roster(conn)

    @staticmethod
    def _camera_outbox_key(kind: str, payload: dict) -> str:
        if kind == "event":
            event_id = str(payload.get("event_id") or "").strip()
            if not event_id:
                raise ValueError("Camera event requires event_id for durable retry")
            return f"event:{event_id}"
        if kind == "checkin":
            session_id = int(payload["session_id"])
            student_id = str(payload["student_id"]).strip()
            return f"checkin:{session_id}:{student_id}"
        raise ValueError("Unsupported camera outbox message kind")

    def enqueue_camera_message(self, kind: str, payload: dict, limit: int = 64) -> bool:
        """Persist one camera message; return False when its idempotency key exists."""
        key = self._camera_outbox_key(kind, payload)
        packed = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        now = datetime.now().isoformat(timespec="microseconds")
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT 1 FROM camera_outbox WHERE outbox_key=?", (key,)
            ).fetchone()
            if existing:
                return False
            count = conn.execute(
                "SELECT COUNT(*) FROM camera_outbox WHERE kind=?", (kind,)
            ).fetchone()[0]
            if count >= limit:
                raise OverflowError(f"Camera {kind} outbox is full")
            conn.execute(
                "INSERT INTO camera_outbox(outbox_key, kind, payload_json, created_at) "
                "VALUES (?, ?, ?, ?)", (key, kind, packed, now)
            )
        return True

    def list_camera_messages(self, kind: str, limit: int = 64) -> List[dict]:
        if kind not in {"event", "checkin"}:
            raise ValueError("Unsupported camera outbox message kind")
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM camera_outbox WHERE kind=? "
                "ORDER BY created_at, outbox_key LIMIT ?", (kind, limit)
            ).fetchall()
        return [json.loads(row["payload_json"]) for row in rows]

    def delete_camera_message(self, kind: str, payload: dict) -> bool:
        key = self._camera_outbox_key(kind, payload)
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM camera_outbox WHERE outbox_key=? AND kind=?", (key, kind)
            )
            return cursor.rowcount > 0

    def upsert_student(
        self,
        student_id: str,
        full_name: str,
        class_name: str = "",
        profile_status: str = "active",
    ) -> None:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO students (student_id, full_name, class_name, profile_status, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(student_id) DO UPDATE SET
                    full_name = excluded.full_name,
                    class_name = excluded.class_name,
                    profile_status = excluded.profile_status
                """,
                (student_id.strip(), full_name.strip(), class_name.strip(), profile_status, now),
            )
            if class_name.strip():
                conn.execute('INSERT OR IGNORE INTO classes(name) VALUES(?)', (class_name.strip(),))
                cid = conn.execute('SELECT id FROM classes WHERE name=?', (class_name.strip(),)).fetchone()[0]
                conn.execute('INSERT OR IGNORE INTO class_members(class_id,student_id) VALUES(?,?)', (cid,student_id.strip()))

    def set_profile_status(self, student_id: str, profile_status: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE students SET profile_status = ? WHERE student_id = ?",
                (profile_status, student_id.strip()),
            )
            return cur.rowcount > 0

    def update_student_name(self, student_id: str, full_name: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE students SET full_name = ? WHERE student_id = ?",
                (full_name.strip(), student_id.strip()),
            )
            return cur.rowcount > 0

    def update_student_profile(
        self, student_id: str, new_student_id: str, full_name: str,
        profile_status: Optional[str] = None,
    ) -> bool:
        """Update identity fields and keep all records linked to the student."""
        old_id, new_id = student_id.strip(), new_student_id.strip()
        with self._connect() as conn:
            current = conn.execute("SELECT * FROM students WHERE student_id = ?", (old_id,)).fetchone()
            if current is None:
                return False
            if new_id != old_id and conn.execute(
                "SELECT 1 FROM students WHERE student_id = ?", (new_id,)
            ).fetchone() is not None:
                raise ValueError("MSSV mới đã thuộc về một hồ sơ khác.")
            if new_id != old_id:
                status = profile_status or current["profile_status"]
                conn.execute(
                    "INSERT INTO students (student_id, full_name, class_name, profile_status, created_at) VALUES (?, ?, ?, ?, ?)",
                    (new_id, full_name.strip(), current["class_name"], status, current["created_at"]),
                )
                for table in ("face_embeddings", "attendance_records", "manual_requests", "behavior_events", "class_members", "session_members", "deletion_jobs"):
                    conn.execute(f"UPDATE {table} SET student_id = ? WHERE student_id = ?", (new_id, old_id))
                conn.execute("DELETE FROM students WHERE student_id = ?", (old_id,))
            else:
                status = profile_status or current["profile_status"]
                conn.execute("UPDATE students SET full_name = ?, profile_status = ? WHERE student_id = ?",
                             (full_name.strip(), status, old_id))
            # Pending camera outbox entries may be replayed after an offline interval.
            for row in conn.execute("SELECT outbox_key, payload_json FROM camera_outbox WHERE kind = 'checkin'").fetchall():
                try:
                    payload = json.loads(row["payload_json"])
                except (TypeError, json.JSONDecodeError):
                    continue
                if str(payload.get("student_id", "")).strip() == old_id:
                    payload["student_id"] = new_id
                    conn.execute("UPDATE camera_outbox SET payload_json = ? WHERE outbox_key = ?",
                                 (json.dumps(payload, ensure_ascii=False), row["outbox_key"]))
            return True

    def get_student_embedding_count(self, student_id: str) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS count FROM face_embeddings WHERE student_id = ?",
                (student_id.strip(),),
            ).fetchone()
            return int(row["count"])

    def delete_student(self, student_id: str) -> bool:
        """Remove biometrics/membership; retain a tombstone and historical records."""
        with self._connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            cur = conn.execute("UPDATE students SET profile_status='deleted' WHERE student_id=?", (student_id.strip(),))
            conn.execute('DELETE FROM face_embeddings WHERE student_id=?', (student_id.strip(),))
            conn.execute('DELETE FROM class_members WHERE student_id=?', (student_id.strip(),))
            return cur.rowcount > 0

    def get_gallery_signature(self, class_name: Optional[str] = None, session_id=None) -> Tuple[int, int, str]:
        """Return a class-scoped active gallery signature for camera refresh checks."""
        with self._connect() as conn:
            query = """
                SELECT s.student_id, COUNT(e.id) AS embedding_count
                FROM students s
                LEFT JOIN face_embeddings e ON e.student_id = s.student_id
                WHERE s.profile_status = 'active'
            """
            args = ()
            if session_id is not None:
                query += ' AND EXISTS(SELECT 1 FROM session_members sm WHERE sm.student_id=s.student_id AND sm.session_id=?)'
                args = (session_id,)
            elif class_name is not None:
                query += " AND EXISTS(SELECT 1 FROM class_members cm JOIN classes c ON c.id=cm.class_id WHERE cm.student_id=s.student_id AND c.name=?)"
                args = (class_name.strip(),)
            query += " GROUP BY s.student_id ORDER BY s.student_id"
            rows = conn.execute(query, args).fetchall()
        digest = hashlib.sha256(
            "\0".join(f"{row['student_id']}:{row['embedding_count']}" for row in rows).encode("utf-8")
        ).hexdigest()
        return len(rows), sum(int(row["embedding_count"]) for row in rows), digest

    def add_embedding(self, student_id: str, embedding: np.ndarray, sharpness: float = 0.0) -> None:
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO face_embeddings (student_id, embedding, sharpness, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (student_id.strip(), vec.tobytes(), float(sharpness), now),
            )

    def load_gallery(
        self, only_active: bool = True, class_name: Optional[str] = None, session_id=None
    ) -> Dict[str, dict]:
        """Load approved face embeddings, optionally limited to one classroom."""
        gallery: Dict[str, dict] = {}
        query = """
            SELECT s.student_id, s.full_name, s.class_name, s.profile_status, e.embedding
            FROM students s
            JOIN face_embeddings e ON s.student_id = e.student_id
        """
        filters, args = [], []
        if only_active:
            filters.append("s.profile_status = 'active'")
        if session_id is not None:
            filters.append('EXISTS(SELECT 1 FROM session_members sm WHERE sm.student_id=s.student_id AND sm.session_id=?)')
            args.append(session_id)
        elif class_name is not None:
            filters.append("EXISTS(SELECT 1 FROM class_members cm JOIN classes c ON c.id=cm.class_id WHERE cm.student_id=s.student_id AND c.name=?)")
            args.append(class_name.strip())
        if filters:
            query += " WHERE " + " AND ".join(filters)
        with self._connect() as conn:
            rows = conn.execute(query, args).fetchall()
        for row in rows:
            sid = row["student_id"]
            vec = np.frombuffer(row["embedding"], dtype=np.float32).copy()
            entry = gallery.setdefault(
                sid,
                {
                    "student_id": sid,
                    "full_name": row["full_name"],
                    "class_name": row["class_name"],
                    "profile_status": row["profile_status"],
                    "embeddings": [],
                },
            )
            entry["embeddings"].append(vec)
        return gallery

    def list_students(self, class_name: Optional[str] = None) -> List[dict]:
        class_filter = "WHERE s.profile_status<>'deleted'"
        if class_name is not None:
            class_filter += " AND EXISTS(SELECT 1 FROM class_members cm JOIN classes c ON c.id=cm.class_id WHERE cm.student_id=s.student_id AND c.name=?)"
        args = (class_name.strip(),) if class_name is not None else ()
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT s.student_id, s.full_name, s.class_name, s.profile_status,
                       COUNT(e.id) AS sample_count, s.created_at
                FROM students s
                LEFT JOIN face_embeddings e ON s.student_id = e.student_id
                {class_filter}
                GROUP BY s.student_id
                ORDER BY CASE WHEN s.profile_status = 'pending' THEN 0 ELSE 1 END, s.student_id
                """, args
            ).fetchall()
        return [dict(r) for r in rows]

    def create_session(self, class_name: str, room: str = "") -> Tuple[int, datetime]:
        started_at = datetime.now()
        class_name = class_name.strip()
        if not class_name:
            raise ValueError('Tên lớp không được trống.')
        with self._connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            conn.execute('INSERT OR IGNORE INTO classes(name) VALUES(?)', (class_name,))
            cid = conn.execute('SELECT id FROM classes WHERE name=?', (class_name,)).fetchone()[0]
            cur = conn.execute(
                "INSERT INTO sessions (class_name, class_id, started_at, room, roster_origin) VALUES (?, ?, ?, ?, 'snapshot')",
                (class_name, cid, started_at.strftime("%Y-%m-%d %H:%M:%S"), room.strip()),
            )
            sid = int(cur.lastrowid)
            conn.execute('''INSERT INTO session_members(session_id,student_id,full_name)
                SELECT ?,s.student_id,s.full_name FROM class_members cm JOIN students s USING(student_id)
                WHERE cm.class_id=? AND s.profile_status<>'deleted' ''', (sid,cid))
            return sid, started_at

    def finish_session(self, session_id: int, max_people: int, avg_people: float) -> None:
        ended_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE sessions
                SET ended_at = ?, max_people = ?, avg_people = ?
                WHERE id = ? AND ended_at IS NULL
                """,
                (ended_at, int(max_people), round(float(avg_people), 2), int(session_id)),
            )

    def mark_attendance(
        self,
        session_id: int,
        student_id: str,
        similarity: float,
        status: str = "Co mat",
        source: str = "mobile_1to1",
        note: str = "",
    ) -> bool:
        """Ghi điểm danh với khóa UNIQUE(session_id, student_id). Trả về True nếu ghi mới."""
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            valid = conn.execute('''SELECT 1 FROM session_members sm JOIN sessions se ON se.id=sm.session_id
                JOIN students s ON s.student_id=sm.student_id
                WHERE sm.session_id=? AND sm.student_id=? AND se.ended_at IS NULL AND s.profile_status='active' ''',
                (session_id,student_id)).fetchone()
            if not valid:
                raise ValueError('Buổi đã đóng hoặc hồ sơ không được phép điểm danh trong buổi này.')
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO attendance_records
                    (session_id, student_id, checked_in_at, status, similarity, source, note)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (int(session_id), student_id, now, status, round(float(similarity), 4), source, note),
            )
            return cur.rowcount > 0

    def get_student(self, student_id: str) -> Optional[dict]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT student_id, full_name, class_name, profile_status, created_at FROM students WHERE student_id = ?",
                (student_id.strip(),),
            ).fetchone()
        return dict(row) if row else None

    def find_student_by_name(self, full_name: str) -> Optional[dict]:
        """Find an existing name ignoring case and repeated/leading whitespace."""
        wanted = " ".join(full_name.split()).casefold()
        if not wanted:
            return None
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT student_id, full_name FROM students ORDER BY created_at"
            ).fetchall()
        for row in rows:
            if " ".join(row["full_name"].split()).casefold() == wanted:
                return dict(row)
        return None

    def has_checked_in(self, session_id: int, student_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM attendance_records WHERE session_id = ? AND student_id = ?",
                (int(session_id), student_id.strip()),
            ).fetchone()
        return row is not None

    def get_latest_open_session(self) -> Optional[dict]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE ended_at IS NULL ORDER BY id DESC LIMIT 1"
            ).fetchone()
        return dict(row) if row else None

    def get_latest_session(self) -> Optional[dict]:
        """Return the most recent session, including its persisted open/closed state."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions ORDER BY id DESC LIMIT 1"
            ).fetchone()
        return dict(row) if row else None

    def get_session_summary(self, session_id: int) -> Optional[dict]:
        """Return aggregate session counts without exposing student-level records."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT s.id AS session_id, s.started_at, s.ended_at,
                       (SELECT COUNT(*) FROM attendance_records a WHERE a.session_id = s.id)
                           AS attendance_count,
                       (SELECT COUNT(*) FROM behavior_events b WHERE b.session_id = s.id)
                           AS behavior_event_count
                FROM sessions s
                WHERE s.id = ?
                """,
                (int(session_id),),
            ).fetchone()
        return dict(row) if row else None

    def log_behavior_event(
        self,
        session_id: int,
        event_type: str,
        duration_sec: float = 0.0,
        student_id: Optional[str] = None,
        track_id: int = 0,
        event_id: Optional[str] = None,
        started_at: Optional[float] = None,
        ended_at: Optional[float] = None,
        end_reason: str = '',
    ) -> bool:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO behavior_events
                    (event_id, session_id, student_id, track_id, event_type, duration_sec, created_at, started_at, ended_at, end_reason)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (event_id, int(session_id), student_id, int(track_id), event_type,
                 round(float(duration_sec), 3), now, started_at, ended_at, end_reason),
            )
            return cur.rowcount > 0

    def get_behavior_events(
        self, session_id: int, limit: int = 30, class_name: Optional[str] = None
    ) -> List[dict]:
        class_filter = " AND b.student_id IS NOT NULL"
        args = (int(session_id), int(limit))
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT b.id, b.student_id, COALESCE(s.full_name, 'Unknown') AS full_name,
                       b.track_id, b.event_type, b.duration_sec, b.created_at, b.started_at, b.ended_at, b.end_reason
                FROM behavior_events b
                LEFT JOIN students s ON b.student_id = s.student_id
                WHERE b.session_id = ?
                {class_filter}
                ORDER BY b.id DESC LIMIT ?
                """,
                args,
            ).fetchall()
        return [dict(r) for r in rows]

    def create_manual_request(self, session_id: int, student_id: str, reason: str) -> int:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            existing = conn.execute(
                """
                SELECT id FROM manual_requests
                WHERE session_id = ? AND student_id = ? AND status = 'pending'
                """,
                (int(session_id), student_id.strip()),
            ).fetchone()
            if existing:
                return int(existing["id"])
            cur = conn.execute(
                """
                INSERT INTO manual_requests (session_id, student_id, reason, status, created_at)
                VALUES (?, ?, ?, 'pending', ?)
                """,
                (int(session_id), student_id.strip(), reason.strip(), now),
            )
            return int(cur.lastrowid)

    def list_manual_requests(
        self, session_id: int, class_name: Optional[str] = None
    ) -> List[dict]:
        class_filter = ""
        args = (int(session_id),)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT m.id, m.student_id, s.full_name, m.reason, m.status, m.created_at
                FROM manual_requests m
                JOIN students s ON m.student_id = s.student_id
                WHERE m.session_id = ? AND m.status = 'pending'
                {class_filter}
                ORDER BY m.id ASC
                """,
                args,
            ).fetchall()
        return [dict(r) for r in rows]

    def resolve_manual_request(self, request_id: int, approve: bool, note: str = "Giảng viên duyệt thủ công") -> bool:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            row = conn.execute(
                """SELECT m.session_id,m.student_id FROM manual_requests m JOIN sessions se ON se.id=m.session_id
                JOIN session_members sm ON sm.session_id=m.session_id AND sm.student_id=m.student_id
                JOIN students s ON s.student_id=m.student_id
                WHERE m.id=? AND m.status='pending' AND se.ended_at IS NULL AND s.profile_status<>'deleted'""",
                (int(request_id),),
            ).fetchone()
            if not row:
                return False
            new_status = "approved" if approve else "rejected"
            conn.execute(
                "UPDATE manual_requests SET status = ?, resolved_at = ? WHERE id = ?",
                (new_status, now, int(request_id)),
            )
            if approve:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO attendance_records
                        (session_id, student_id, checked_in_at, status, similarity, source, note)
                    VALUES (?, ?, ?, 'Co mat (Thu cong)', 0.0, 'manual', ?)
                    """,
                    (int(row["session_id"]), row["student_id"], now, note),
                )
            return True

    def get_session_attendance(
        self, session_id: int, class_name: Optional[str] = None
    ) -> List[dict]:
        # Compatibility for camera consumers: only actual check-ins, aggregates
        # still come from the same event table as the full roster/CSV.
        return [r for r in self.get_session_roster(session_id) if r['checked_in_at'] is not None]

    def export_session_csv(
        self,
        session_id: int,
        class_name: str,
        output_dir: Path = OUTPUTS_DIR,
        *, localized: bool = False,
    ) -> Optional[Path]:
        """Xuất báo cáo điểm danh & mức độ tập trung của buổi học ra CSV (UTF-8-SIG cho Excel)."""
        try:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_class = "".join(c if c.isalnum() or c in "-_" else "_" for c in class_name)
            csv_path = output_dir / f"diem_danh_{safe_class}_s{session_id}_{stamp}.csv"

            records = self.get_session_roster(session_id)
            fields = [
                "mssv",
                "ho_ten",
                "thoi_gian_diem_danh",
                "trang_thai",
                "nguon_diem_danh",
                "ghi_chu",
                "do_tuong_dong",
                "so_lan_mat_tap_trung",
                "tong_giay_mat_tap_trung",
            ]
            with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                if localized:
                    writer.writerow(dict(zip(fields, [
                        "MSSV", "Họ và tên", "Thời gian điểm danh", "Trạng thái",
                        "Nguồn điểm danh", "Ghi chú", "Độ tương đồng",
                        "Số đợt quan sát hướng đầu", "Tổng giây quan sát hướng đầu",
                    ], strict=True)))
                else:
                    writer.writeheader()
                labels = {
                    "Co mat": "Có mặt", "Di muon": "Đi muộn", "Co mat (Thu cong)": "Có mặt (thủ công)",
                    "manual": "Thủ công", "classroom_cam": "Camera lớp", "mobile_1to1": "Điện thoại",
                    "GV duyet thu cong": "Giảng viên duyệt thủ công", "unknown": "Chưa rõ",
                    "Vang": "Vắng", "Co phep": "Có phép", "Chua diem danh": "Chưa điểm danh",
                } if localized else {}
                for r in records:
                    source = r.get("source") or "unknown"
                    note = r.get("note") or ""
                    writer.writerow(
                        {
                            "mssv": r["student_id"],
                            "ho_ten": r["full_name"],
                            "thoi_gian_diem_danh": r["checked_in_at"],
                            "trang_thai": labels.get(r["status"], r["status"]),
                            "nguon_diem_danh": labels.get(source, source),
                            "ghi_chu": labels.get(note, note),
                            "do_tuong_dong": f"{r['similarity']:.3f}",
                            "so_lan_mat_tap_trung": r["inattentive_events"],
                            "tong_giay_mat_tap_trung": round(r["inattentive_seconds"], 1),
                        }
                    )
            return csv_path
        except OSError as err:
            print(f"[DB] Không thể xuất file CSV: {err}")
            return None
