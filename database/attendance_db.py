"""Quản lý cơ sở dữ liệu SQLite cho lớp học, sinh viên nhiều lớp, vector khuôn mặt,
vòng đời buổi học (snapshot danh sách thành viên, vắng/có phép) và sự kiện quan sát hành vi.
"""

import csv
import hashlib
import io
import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

from config import DB_PATH, LATE_AFTER_MINUTES, OUTPUTS_DIR


class AttendanceDB:
    """Cơ sở dữ liệu SQLite cục bộ (WAL) lưu lớp, thành viên, embedding 128D và điểm danh theo buổi."""

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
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
                CREATE TABLE IF NOT EXISTS classes (
                    class_id TEXT PRIMARY KEY,
                    class_name TEXT NOT NULL,
                    room TEXT DEFAULT '',
                    late_after_min INTEGER DEFAULT 15,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS students (
                    student_id TEXT PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    class_name TEXT DEFAULT '',
                    profile_status TEXT DEFAULT 'active',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS class_members (
                    class_id TEXT NOT NULL,
                    student_id TEXT NOT NULL,
                    enrolled_at TEXT NOT NULL,
                    source TEXT DEFAULT 'manual',
                    PRIMARY KEY (class_id, student_id),
                    FOREIGN KEY (class_id) REFERENCES classes(class_id) ON DELETE CASCADE,
                    FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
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
                    avg_people REAL DEFAULT 0.0,
                    class_id TEXT DEFAULT '',
                    room TEXT DEFAULT '',
                    session_date TEXT DEFAULT '',
                    scheduled_start TEXT DEFAULT '',
                    scheduled_end TEXT DEFAULT '',
                    late_after_min INTEGER DEFAULT 15,
                    status TEXT DEFAULT 'open',
                    activity_mode TEXT DEFAULT 'lecture'
                );

                CREATE TABLE IF NOT EXISTS session_presence (
                    session_id INTEGER NOT NULL,
                    student_id TEXT NOT NULL,
                    first_seen_at TEXT NOT NULL,
                    last_seen_at TEXT NOT NULL,
                    presence_seconds REAL DEFAULT 0.0,
                    facing_seconds REAL DEFAULT 0.0,
                    head_down_seconds REAL DEFAULT 0.0,
                    off_task_seconds REAL DEFAULT 0.0,
                    unknown_pose_seconds REAL DEFAULT 0.0,
                    PRIMARY KEY (session_id, student_id),
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE,
                    FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS session_members (
                    session_id INTEGER NOT NULL,
                    student_id TEXT NOT NULL,
                    added_at TEXT NOT NULL,
                    absence_status TEXT DEFAULT '',
                    absence_note TEXT DEFAULT '',
                    updated_at TEXT DEFAULT '',
                    PRIMARY KEY (session_id, student_id),
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE,
                    FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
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
                CREATE INDEX IF NOT EXISTS idx_class_members_student
                    ON class_members(student_id);
                CREATE INDEX IF NOT EXISTS idx_behavior_session_student
                    ON behavior_events(session_id, student_id);
                """
            )
            self._migrate_schema(conn)

    @staticmethod
    def _migrate_schema(conn: sqlite3.Connection) -> None:
        """Di chuyển schema an toàn, có thể chạy lại nhiều lần (idempotent) trên DB cũ."""
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # 1. Bổ sung cột còn thiếu trên các bảng cũ
        att_cols = {r["name"] for r in conn.execute("PRAGMA table_info(attendance_records)").fetchall()}
        if "source" not in att_cols:
            conn.execute("ALTER TABLE attendance_records ADD COLUMN source TEXT DEFAULT 'camera'")
        if "note" not in att_cols:
            conn.execute("ALTER TABLE attendance_records ADD COLUMN note TEXT DEFAULT ''")

        event_cols = {r["name"] for r in conn.execute("PRAGMA table_info(behavior_events)").fetchall()}
        if "event_id" not in event_cols:
            conn.execute("ALTER TABLE behavior_events ADD COLUMN event_id TEXT")
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_behavior_events_event_id "
            "ON behavior_events(event_id) WHERE event_id IS NOT NULL"
        )

        stu_cols = {r["name"] for r in conn.execute("PRAGMA table_info(students)").fetchall()}
        if "profile_status" not in stu_cols:
            conn.execute("ALTER TABLE students ADD COLUMN profile_status TEXT DEFAULT 'active'")

        cm_cols = {r["name"] for r in conn.execute("PRAGMA table_info(class_members)").fetchall()}
        if "source" not in cm_cols:
            conn.execute("ALTER TABLE class_members ADD COLUMN source TEXT DEFAULT 'manual'")

        sess_cols = {r["name"] for r in conn.execute("PRAGMA table_info(sessions)").fetchall()}
        for col_def in (
            ("class_id", "TEXT DEFAULT ''"),
            ("room", "TEXT DEFAULT ''"),
            ("session_date", "TEXT DEFAULT ''"),
            ("scheduled_start", "TEXT DEFAULT ''"),
            ("scheduled_end", "TEXT DEFAULT ''"),
            ("late_after_min", "INTEGER DEFAULT 15"),
            ("status", "TEXT DEFAULT 'open'"),
            ("activity_mode", "TEXT DEFAULT 'lecture'"),
        ):
            if col_def[0] not in sess_cols:
                conn.execute(f"ALTER TABLE sessions ADD COLUMN {col_def[0]} {col_def[1]}")

        # 2. Hợp nhất bảng enrollments cũ (nếu tồn tại từ nhánh trước) sang class_members
        has_enrollments = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='enrollments'"
        ).fetchone()
        if has_enrollments:
            conn.execute(
                """
                INSERT OR IGNORE INTO classes (class_id, class_name, created_at)
                SELECT TRIM(class_id), TRIM(class_id), COALESCE(MIN(enrolled_at), ?)
                FROM enrollments
                WHERE TRIM(COALESCE(class_id, '')) != ''
                GROUP BY TRIM(class_id)
                """,
                (now_str,),
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO class_members (class_id, student_id, enrolled_at)
                SELECT TRIM(e.class_id), TRIM(e.student_id), COALESCE(NULLIF(TRIM(e.enrolled_at), ''), ?)
                FROM enrollments e
                JOIN students s ON s.student_id = TRIM(e.student_id)
                WHERE TRIM(COALESCE(e.class_id, '')) != ''
                """,
                (now_str,),
            )
            conn.execute("DROP TABLE enrollments")

        # 3. Ánh xạ students.class_name cũ sang classes + class_members
        conn.execute(
            """
            INSERT OR IGNORE INTO classes (class_id, class_name, created_at)
            SELECT DISTINCT TRIM(class_name), TRIM(class_name), COALESCE(created_at, ?)
            FROM students
            WHERE TRIM(COALESCE(class_name, '')) != ''
            """,
            (now_str,),
        )
        conn.execute(
            """
            INSERT OR IGNORE INTO class_members (class_id, student_id, enrolled_at)
            SELECT TRIM(class_name), student_id, COALESCE(NULLIF(TRIM(created_at), ''), ?)
            FROM students
            WHERE TRIM(COALESCE(class_name, '')) != ''
            """,
            (now_str,),
        )

        # 4. Chuẩn hóa sessions cũ (class_id, session_date, scheduled_start, status)
        conn.execute(
            """
            UPDATE sessions
            SET class_id = TRIM(class_name)
            WHERE TRIM(COALESCE(class_id, '')) = '' AND TRIM(COALESCE(class_name, '')) != ''
            """
        )
        conn.execute(
            """
            INSERT OR IGNORE INTO classes (class_id, class_name, created_at)
            SELECT DISTINCT TRIM(class_id), COALESCE(NULLIF(TRIM(class_name), ''), TRIM(class_id)),
                            COALESCE(NULLIF(TRIM(started_at), ''), ?)
            FROM sessions
            WHERE TRIM(COALESCE(class_id, '')) != ''
            """,
            (now_str,),
        )
        conn.execute(
            """
            UPDATE sessions
            SET session_date = SUBSTR(started_at, 1, 10)
            WHERE TRIM(COALESCE(session_date, '')) = '' AND LENGTH(COALESCE(started_at, '')) >= 10
            """
        )
        conn.execute(
            """
            UPDATE sessions
            SET scheduled_start = started_at
            WHERE TRIM(COALESCE(scheduled_start, '')) = '' AND TRIM(COALESCE(started_at, '')) != ''
            """
        )
        conn.execute(
            """
            UPDATE sessions
            SET late_after_min = ?
            WHERE late_after_min IS NULL OR late_after_min < 0
            """,
            (int(LATE_AFTER_MINUTES),),
        )
        conn.execute(
            """
            UPDATE sessions
            SET status = CASE
                WHEN ended_at IS NOT NULL AND TRIM(ended_at) != '' THEN 'closed'
                ELSE 'open'
            END
            WHERE status IS NULL
               OR (ended_at IS NOT NULL AND TRIM(ended_at) != '' AND status != 'closed')
               OR ((ended_at IS NULL OR TRIM(ended_at) = '') AND status != 'open')
            """
        )

        # 5. Backfill session_members an toàn, không bịa vắng cho sinh viên đăng ký sau ngày đóng buổi cũ
        conn.execute(
            """
            INSERT OR IGNORE INTO session_members (session_id, student_id, added_at)
            SELECT a.session_id, a.student_id, a.checked_in_at
            FROM attendance_records a
            JOIN sessions s ON s.id = a.session_id
            JOIN class_members cm ON cm.class_id = s.class_id AND cm.student_id = a.student_id
            """
        )
        conn.execute(
            """
            INSERT OR IGNORE INTO session_members (session_id, student_id, added_at)
            SELECT s.id, cm.student_id, cm.enrolled_at
            FROM sessions s
            JOIN class_members cm ON cm.class_id = s.class_id
            WHERE (s.ended_at IS NULL OR TRIM(s.ended_at) = '')
               OR cm.enrolled_at <= s.ended_at
            """
        )

    # ----- Camera Outbox -----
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
                "SELECT payload_json FROM camera_outbox WHERE outbox_key=?", (key,)
            ).fetchone()
            if existing:
                if kind == "event":
                    try:
                        old_payload = json.loads(existing["payload_json"])
                        if float(payload.get("duration_sec", 0.0)) > float(old_payload.get("duration_sec", 0.0)):
                            conn.execute(
                                "UPDATE camera_outbox SET payload_json=? WHERE outbox_key=?",
                                (packed, key),
                            )
                            return True
                    except (TypeError, ValueError, json.JSONDecodeError):
                        pass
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

    # ----- Quản lý Lớp & Thành viên nhiều lớp -----
    def ensure_class(
        self,
        class_id: str,
        class_name: Optional[str] = None,
        room: str = "",
        late_after_min: int = int(LATE_AFTER_MINUTES),
    ) -> dict:
        cid = class_id.strip()
        if not cid:
            raise ValueError("Mã lớp không được để trống.")
        cname = (class_name or cid).strip() or cid
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO classes (class_id, class_name, room, late_after_min, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(class_id) DO UPDATE SET
                    class_name = CASE WHEN excluded.class_name != excluded.class_id
                                      THEN excluded.class_name ELSE classes.class_name END,
                    room = CASE WHEN excluded.room != '' THEN excluded.room ELSE classes.room END,
                    late_after_min = excluded.late_after_min
                """,
                (cid, cname, room.strip(), max(0, int(late_after_min)), now),
            )
            row = conn.execute("SELECT * FROM classes WHERE class_id = ?", (cid,)).fetchone()
        return dict(row)

    def get_class(self, class_id: str) -> Optional[dict]:
        cid = class_id.strip()
        if not cid:
            return None
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM classes WHERE class_id = ?", (cid,)).fetchone()
        return dict(row) if row else None

    def list_classes(self) -> List[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.class_id, c.class_name, c.room, c.late_after_min, c.created_at,
                       COUNT(cm.student_id) AS member_count,
                       SUM(CASE WHEN s.profile_status = 'active' THEN 1 ELSE 0 END) AS active_member_count
                FROM classes c
                LEFT JOIN class_members cm ON cm.class_id = c.class_id
                LEFT JOIN students s ON s.student_id = cm.student_id
                GROUP BY c.class_id
                ORDER BY c.class_id ASC
                """
            ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["active_member_count"] = int(item["active_member_count"] or 0)
            item["member_count"] = int(item["member_count"] or 0)
            out.append(item)
        return out

    def add_class_member(self, class_id: str, student_id: str) -> bool:
        """Gắn sinh viên vào một lớp (và các buổi đang mở của lớp đó; không sửa buổi đã đóng)."""
        cid = class_id.strip()
        sid = student_id.strip()
        if not cid or not sid:
            return False
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            if conn.execute("SELECT 1 FROM students WHERE student_id = ?", (sid,)).fetchone() is None:
                return False
            conn.execute(
                "INSERT OR IGNORE INTO classes (class_id, class_name, created_at) VALUES (?, ?, ?)",
                (cid, cid, now),
            )
            cur = conn.execute(
                "INSERT OR IGNORE INTO class_members (class_id, student_id, enrolled_at) VALUES (?, ?, ?)",
                (cid, sid, now),
            )
            # Chỉ cập nhật danh sách thành viên cho các buổi ĐANG MỞ của lớp này
            conn.execute(
                """
                INSERT OR IGNORE INTO session_members (session_id, student_id, added_at)
                SELECT id, ?, ?
                FROM sessions
                WHERE class_id = ? AND (ended_at IS NULL OR TRIM(ended_at) = '')
                """,
                (sid, now, cid),
            )
            # Đồng bộ cột hiển thị legacy class_name nếu đang rỗng
            conn.execute(
                "UPDATE students SET class_name = ? WHERE student_id = ? AND TRIM(COALESCE(class_name, '')) = ''",
                (cid, sid),
            )
            return cur.rowcount > 0

    def remove_class_member(self, class_id: str, student_id: str) -> bool:
        """Gỡ sinh viên khỏi một lớp mà không xóa hồ sơ khuôn mặt dùng ở lớp khác."""
        cid = class_id.strip()
        sid = student_id.strip()
        if not cid or not sid:
            return False
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM class_members WHERE class_id = ? AND student_id = ?",
                (cid, sid),
            )
            if cur.rowcount == 0:
                return False
            # Gỡ khỏi buổi ĐANG MỞ nếu sinh viên chưa check-in buổi đó; giữ nguyên mọi buổi đã đóng
            conn.execute(
                """
                DELETE FROM session_members
                WHERE student_id = ?
                  AND session_id IN (
                      SELECT id FROM sessions
                      WHERE class_id = ? AND (ended_at IS NULL OR TRIM(ended_at) = '')
                  )
                  AND NOT EXISTS (
                      SELECT 1 FROM attendance_records a
                      WHERE a.session_id = session_members.session_id AND a.student_id = ?
                  )
                """,
                (sid, cid, sid),
            )
            remaining = conn.execute(
                "SELECT class_id FROM class_members WHERE student_id = ? ORDER BY enrolled_at ASC LIMIT 1",
                (sid,),
            ).fetchone()
            conn.execute(
                "UPDATE students SET class_name = ? WHERE student_id = ?",
                (remaining["class_id"] if remaining else "", sid),
            )
            return True

    def is_student_in_class(self, student_id: str, class_id: str) -> bool:
        sid = student_id.strip()
        cid = class_id.strip()
        if not sid or not cid:
            return False
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM class_members WHERE class_id = ? AND student_id = ?",
                (cid, sid),
            ).fetchone()
        return row is not None

    def is_student_in_session(self, session_id: int, student_id: str) -> bool:
        """Kiểm tra tư cách thành viên của sinh viên đối với đúng buổi học."""
        sid = student_id.strip()
        if not sid:
            return False
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            sess = conn.execute(
                "SELECT id, class_id, ended_at FROM sessions WHERE id = ?",
                (int(session_id),),
            ).fetchone()
            if sess is None:
                return False
            in_snapshot = conn.execute(
                "SELECT 1 FROM session_members WHERE session_id = ? AND student_id = ?",
                (int(session_id), sid),
            ).fetchone()
            if in_snapshot is not None:
                return True
            # Nếu buổi còn đang mở và sinh viên thuộc class_members, tự bổ sung vào snapshot buổi mở
            is_open = sess["ended_at"] is None or not str(sess["ended_at"]).strip()
            if is_open:
                in_class = conn.execute(
                    "SELECT 1 FROM class_members WHERE class_id = ? AND student_id = ?",
                    (sess["class_id"], sid),
                ).fetchone()
                if in_class is not None:
                    conn.execute(
                        "INSERT OR IGNORE INTO session_members (session_id, student_id, added_at) VALUES (?, ?, ?)",
                        (int(session_id), sid, now),
                    )
                    return True
            return False

    def list_student_classes(self, student_id: str) -> List[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT class_id FROM class_members WHERE student_id = ? ORDER BY class_id ASC",
                (student_id.strip(),),
            ).fetchall()
        return [r["class_id"] for r in rows]

    # ----- Quản lý Hồ sơ Sinh viên & Embedding -----
    def upsert_student(
        self,
        student_id: str,
        full_name: str,
        class_name: str = "",
        profile_status: str = "active",
        member_source: str = "manual",
    ) -> None:
        sid = student_id.strip()
        name = full_name.strip()
        cid = class_name.strip()
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO students (student_id, full_name, class_name, profile_status, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(student_id) DO UPDATE SET
                    full_name = excluded.full_name,
                    class_name = CASE WHEN excluded.class_name != '' THEN excluded.class_name ELSE students.class_name END,
                    profile_status = excluded.profile_status
                """,
                (sid, name, cid, profile_status, now),
            )
            if cid:
                conn.execute(
                    "INSERT OR IGNORE INTO classes (class_id, class_name, created_at) VALUES (?, ?, ?)",
                    (cid, cid, now),
                )
                conn.execute(
                    "INSERT OR IGNORE INTO class_members (class_id, student_id, enrolled_at, source) VALUES (?, ?, ?, ?)",
                    (cid, sid, now, member_source),
                )
                conn.execute(
                    """
                    INSERT OR IGNORE INTO session_members (session_id, student_id, added_at)
                    SELECT id, ?, ?
                    FROM sessions
                    WHERE class_id = ? AND (ended_at IS NULL OR TRIM(ended_at) = '')
                    """,
                    (sid, now, cid),
                )

    def import_class_roster_csv(
        self,
        class_id: str,
        csv_text: str,
        class_name: str = "",
        room: str = "",
    ) -> dict:
        """Import danh sách sinh viên theo lớp từ nội dung CSV/TSV (phòng đào tạo / Excel xuất ra)."""
        cid = class_id.strip()
        if not cid:
            raise ValueError("Mã lớp không được để trống.")
        raw_text = (csv_text or "").lstrip("\ufeff").strip()
        if not raw_text:
            raise ValueError("Nội dung danh sách CSV trống.")

        self.ensure_class(cid, class_name=class_name.strip() or cid, room=room.strip())

        lines = [ln for ln in raw_text.splitlines() if ln.strip()]
        sample_line = lines[0]
        delimiter = "\t" if "\t" in sample_line else (";" if sample_line.count(";") > sample_line.count(",") else ",")
        reader = list(csv.reader(io.StringIO("\n".join(lines)), delimiter=delimiter))
        if not reader:
            raise ValueError("Không đọc được dòng dữ liệu nào từ CSV.")

        id_aliases = {"mssv", "masv", "ma_sv", "masinhvien", "ma_sinh_vien", "student_id", "studentid", "id"}
        name_aliases = {"hoten", "ho_ten", "hovaten", "ho_va_ten", "full_name", "fullname", "name", "ten", "tensinhvien"}

        def _norm_header(cell: str) -> str:
            s = cell.strip().lower()
            s = s.translate(str.maketrans(
                "àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ",
                "aaaaaaaaaaaaaaaaadeeeeeeeeeeeiiiiiooooooooooooooooouuuuuuuuuuuyyyyy",
            ))
            return re.sub(r"[^a-z0-9_]", "", s)

        first_norm = [_norm_header(c) for c in reader[0]]
        id_col = next((i for i, h in enumerate(first_norm) if h in id_aliases), None)
        name_col = next((i for i, h in enumerate(first_norm) if h in name_aliases), None)
        start_idx = 0
        if id_col is not None and name_col is not None:
            start_idx = 1
        else:
            id_col, name_col = 0, 1
            if len(first_norm) >= 2 and (first_norm[0] in id_aliases or first_norm[1] in name_aliases):
                start_idx = 1

        safe_re = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
        created_new = 0
        linked_existing = 0
        already_in_class = 0
        skipped_invalid = 0
        errors: List[str] = []
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with self._connect() as conn:
            for row_num, row in enumerate(reader[start_idx:], start=start_idx + 1):
                if not row or all(not c.strip() for c in row):
                    continue
                if len(row) <= max(id_col, name_col):
                    skipped_invalid += 1
                    errors.append(f"Dòng {row_num}: thiếu cột MSSV hoặc Họ tên.")
                    continue
                sid = row[id_col].strip()
                fname = " ".join(row[name_col].strip().split())
                if not sid or not fname or not safe_re.fullmatch(sid):
                    skipped_invalid += 1
                    errors.append(f"Dòng {row_num}: MSSV '{sid}' hoặc họ tên không hợp lệ.")
                    continue

                existing_stu = conn.execute(
                    "SELECT student_id, profile_status FROM students WHERE student_id = ?",
                    (sid,),
                ).fetchone()
                if existing_stu is None:
                    conn.execute(
                        """
                        INSERT INTO students (student_id, full_name, class_name, profile_status, created_at)
                        VALUES (?, ?, ?, 'unregistered', ?)
                        """,
                        (sid, fname, cid, now),
                    )
                    created_new += 1
                    was_new = True
                else:
                    was_new = False

                in_cls = conn.execute(
                    "SELECT 1 FROM class_members WHERE class_id = ? AND student_id = ?",
                    (cid, sid),
                ).fetchone()
                if in_cls is not None:
                    conn.execute(
                        "UPDATE class_members SET source = 'import' WHERE class_id = ? AND student_id = ?",
                        (cid, sid),
                    )
                    already_in_class += 1
                else:
                    conn.execute(
                        "INSERT INTO class_members (class_id, student_id, enrolled_at, source) VALUES (?, ?, ?, 'import')",
                        (cid, sid, now),
                    )
                    if not was_new:
                        linked_existing += 1

                conn.execute(
                    """
                    INSERT OR IGNORE INTO session_members (session_id, student_id, added_at)
                    SELECT id, ?, ?
                    FROM sessions
                    WHERE class_id = ? AND (ended_at IS NULL OR TRIM(ended_at) = '')
                    """,
                    (sid, now, cid),
                )

        return {
            "class_id": cid,
            "imported_total": created_new + linked_existing + already_in_class,
            "created_new": created_new,
            "linked_existing": linked_existing,
            "already_in_class": already_in_class,
            "skipped_invalid": skipped_invalid,
            "errors": errors[:15],
        }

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

    def update_student_profile(self, student_id: str, new_student_id: str, full_name: str) -> bool:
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
                conn.execute(
                    "INSERT INTO students (student_id, full_name, class_name, profile_status, created_at) VALUES (?, ?, ?, ?, ?)",
                    (new_id, full_name.strip(), current["class_name"], current["profile_status"], current["created_at"]),
                )
                for table in (
                    "class_members",
                    "session_members",
                    "session_presence",
                    "face_embeddings",
                    "attendance_records",
                    "manual_requests",
                    "behavior_events",
                ):
                    conn.execute(f"UPDATE {table} SET student_id = ? WHERE student_id = ?", (new_id, old_id))
                conn.execute("DELETE FROM students WHERE student_id = ?", (old_id,))
            else:
                conn.execute(
                    "UPDATE students SET full_name = ? WHERE student_id = ?",
                    (full_name.strip(), old_id),
                )
            for row in conn.execute("SELECT outbox_key, payload_json FROM camera_outbox").fetchall():
                try:
                    payload = json.loads(row["payload_json"])
                except (TypeError, json.JSONDecodeError):
                    continue
                if str(payload.get("student_id", "")).strip() == old_id:
                    payload["student_id"] = new_id
                    new_key = row["outbox_key"]
                    if new_key.startswith("checkin:") and new_key.endswith(f":{old_id}"):
                        prefix = new_key[: -len(old_id)]
                        new_key = f"{prefix}{new_id}"
                    conn.execute(
                        "UPDATE camera_outbox SET outbox_key = ?, payload_json = ? WHERE outbox_key = ?",
                        (new_key, json.dumps(payload, ensure_ascii=False), row["outbox_key"]),
                    )
            return True

    def get_student_history_summary(self, student_id: str) -> dict:
        sid = student_id.strip()
        with self._connect() as conn:
            att_cnt = conn.execute(
                "SELECT COUNT(*) FROM attendance_records WHERE student_id = ?", (sid,)
            ).fetchone()[0]
            cls_rows = conn.execute(
                "SELECT class_id FROM class_members WHERE student_id = ? ORDER BY class_id", (sid,)
            ).fetchall()
        return {
            "attendance_count": int(att_cnt),
            "classes": [r["class_id"] for r in cls_rows],
        }

    def delete_student(self, student_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM students WHERE student_id = ?", (student_id.strip(),))
            return cur.rowcount > 0

    def get_gallery_signature(self, class_name: Optional[str] = None) -> Tuple[int, int, str]:
        """Return a class-scoped active gallery signature for camera refresh checks."""
        with self._connect() as conn:
            if class_name is not None:
                rows = conn.execute(
                    """
                    SELECT s.student_id, COUNT(e.id) AS embedding_count
                    FROM students s
                    JOIN class_members cm ON cm.student_id = s.student_id AND cm.class_id = ?
                    LEFT JOIN face_embeddings e ON e.student_id = s.student_id
                    WHERE s.profile_status = 'active'
                    GROUP BY s.student_id ORDER BY s.student_id
                    """,
                    (class_name.strip(),),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT s.student_id, COUNT(e.id) AS embedding_count
                    FROM students s
                    LEFT JOIN face_embeddings e ON e.student_id = s.student_id
                    WHERE s.profile_status = 'active'
                    GROUP BY s.student_id ORDER BY s.student_id
                    """
                ).fetchall()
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
        self, only_active: bool = True, class_name: Optional[str] = None
    ) -> Dict[str, dict]:
        """Load approved face embeddings, optionally limited to members of one class."""
        gallery: Dict[str, dict] = {}
        joins = "JOIN face_embeddings e ON s.student_id = e.student_id"
        filters, args = [], []
        if class_name is not None:
            joins += " JOIN class_members cm ON cm.student_id = s.student_id AND cm.class_id = ?"
            args.append(class_name.strip())
        if only_active:
            filters.append("s.profile_status = 'active'")
        where_sql = (" WHERE " + " AND ".join(filters)) if filters else ""
        query = f"""
            SELECT s.student_id, s.full_name, s.class_name, s.profile_status, e.embedding
            FROM students s
            {joins}
            {where_sql}
        """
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
                    "class_name": class_name.strip() if class_name is not None else row["class_name"],
                    "profile_status": row["profile_status"],
                    "embeddings": [],
                },
            )
            entry["embeddings"].append(vec)
        return gallery

    def list_students(self, class_name: Optional[str] = None) -> List[dict]:
        with self._connect() as conn:
            if class_name is not None:
                cid = class_name.strip()
                rows = conn.execute(
                    """
                    SELECT s.student_id, s.full_name, ? AS class_name, s.profile_status,
                           COUNT(e.id) AS sample_count, s.created_at
                    FROM students s
                    JOIN class_members cm ON cm.student_id = s.student_id AND cm.class_id = ?
                    LEFT JOIN face_embeddings e ON s.student_id = e.student_id
                    GROUP BY s.student_id
                    ORDER BY CASE WHEN s.profile_status = 'pending' THEN 0 ELSE 1 END, s.student_id
                    """,
                    (cid, cid),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT s.student_id, s.full_name, s.class_name, s.profile_status,
                           COUNT(e.id) AS sample_count, s.created_at
                    FROM students s
                    LEFT JOIN face_embeddings e ON s.student_id = e.student_id
                    GROUP BY s.student_id
                    ORDER BY CASE WHEN s.profile_status = 'pending' THEN 0 ELSE 1 END, s.student_id
                    """
                ).fetchall()
            membership_rows = conn.execute(
                "SELECT student_id, class_id FROM class_members ORDER BY class_id ASC"
            ).fetchall()
        classes_by_sid: Dict[str, List[str]] = {}
        for mr in membership_rows:
            classes_by_sid.setdefault(mr["student_id"], []).append(mr["class_id"])
        result = []
        for r in rows:
            item = dict(r)
            item["classes"] = classes_by_sid.get(item["student_id"], [])
            result.append(item)
        return result

    def get_student(self, student_id: str) -> Optional[dict]:
        sid = student_id.strip()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT s.student_id, s.full_name, s.class_name, s.profile_status, s.created_at,
                       (SELECT COUNT(*) FROM face_embeddings e WHERE e.student_id = s.student_id) AS sample_count
                FROM students s WHERE s.student_id = ?
                """,
                (sid,),
            ).fetchone()
            if not row:
                return None
            c_rows = conn.execute(
                "SELECT class_id FROM class_members WHERE student_id = ? ORDER BY class_id ASC",
                (sid,),
            ).fetchall()
        item = dict(row)
        item["sample_count"] = int(item.get("sample_count") or 0)
        item["classes"] = [r["class_id"] for r in c_rows]
        return item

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

    # ----- Quản lý Buổi học (Sessions), Snapshot Thành viên & Vắng / Có phép -----
    def create_session(
        self,
        class_name: str,
        room: str = "",
        scheduled_start: Optional[str] = None,
        scheduled_end: str = "",
        late_after_min: Optional[int] = None,
        class_id: Optional[str] = None,
    ) -> Tuple[int, datetime]:
        started_at = datetime.now()
        started_str = started_at.strftime("%Y-%m-%d %H:%M:%S")
        cid = (class_id or class_name).strip()
        if not cid:
            raise ValueError("Phải chọn lớp khi mở buổi học.")
        display_name = class_name.strip() or cid
        with self._connect() as conn:
            cls_row = conn.execute("SELECT * FROM classes WHERE class_id = ?", (cid,)).fetchone()
            if cls_row is None:
                eff_late = int(LATE_AFTER_MINUTES if late_after_min is None else late_after_min)
                conn.execute(
                    "INSERT INTO classes (class_id, class_name, room, late_after_min, created_at) VALUES (?, ?, ?, ?, ?)",
                    (cid, display_name, room.strip(), max(0, eff_late), started_str),
                )
                eff_room = room.strip()
                eff_name = display_name
            else:
                eff_room = room.strip() if room.strip() else (cls_row["room"] or "")
                eff_late = int(cls_row["late_after_min"] if late_after_min is None else late_after_min)
                eff_name = cls_row["class_name"] or display_name

            sched_start = (scheduled_start or "").strip() or started_str
            session_date = sched_start[:10] if len(sched_start) >= 10 else started_str[:10]
            cur = conn.execute(
                """
                INSERT INTO sessions
                    (class_id, class_name, room, session_date, scheduled_start, scheduled_end,
                     late_after_min, status, started_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'open', ?)
                """,
                (
                    cid,
                    eff_name,
                    eff_room,
                    session_date,
                    sched_start,
                    scheduled_end.strip(),
                    max(0, eff_late),
                    started_str,
                ),
            )
            session_id = int(cur.lastrowid)
            # Snapshot thành viên hiện tại của lớp vào buổi học này
            conn.execute(
                """
                INSERT OR IGNORE INTO session_members (session_id, student_id, added_at)
                SELECT ?, cm.student_id, ?
                FROM class_members cm
                WHERE cm.class_id = ?
                """,
                (session_id, started_str, cid),
            )
            return session_id, started_at

    def get_session(self, session_id: int) -> Optional[dict]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE id = ?", (int(session_id),)).fetchone()
        return dict(row) if row else None

    def list_sessions(self, limit: int = 20, class_id: Optional[str] = None) -> List[dict]:
        where_sql = "WHERE s.class_id = ?" if class_id else ""
        args = (class_id.strip(), int(limit)) if class_id else (int(limit),)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT s.*,
                       (SELECT COUNT(*) FROM attendance_records a WHERE a.session_id = s.id) AS checked_in_count,
                       (SELECT COUNT(*) FROM session_members sm
                        JOIN students st ON st.student_id = sm.student_id
                        WHERE sm.session_id = s.id AND st.profile_status = 'active') AS member_count
                FROM sessions s
                {where_sql}
                ORDER BY s.id DESC LIMIT ?
                """,
                args,
            ).fetchall()
        return [dict(r) for r in rows]

    def finish_session(self, session_id: int, max_people: int, avg_people: float) -> bool:
        """Đóng buổi học và khóa danh sách thành viên để chốt Vắng; gọi lại cùng buổi là idempotent."""
        ended_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            sess = conn.execute(
                "SELECT id, class_id, ended_at, status FROM sessions WHERE id = ?",
                (int(session_id),),
            ).fetchone()
            if sess is None:
                return False
            if sess["ended_at"] is not None and str(sess["ended_at"]).strip():
                if sess["status"] != "closed":
                    conn.execute("UPDATE sessions SET status = 'closed' WHERE id = ?", (int(session_id),))
                return False
            # Khóa snapshot thành viên lớp tại thời điểm đóng buổi (không tạo check-in giả!)
            conn.execute(
                """
                INSERT OR IGNORE INTO session_members (session_id, student_id, added_at)
                SELECT ?, cm.student_id, ?
                FROM class_members cm
                WHERE cm.class_id = ?
                """,
                (int(session_id), ended_at, sess["class_id"]),
            )
            conn.execute(
                """
                UPDATE sessions
                SET ended_at = ?, status = 'closed', max_people = ?, avg_people = ?
                WHERE id = ?
                """,
                (ended_at, int(max_people), round(float(avg_people), 2), int(session_id)),
            )
            return True

    def set_absence_excuse(
        self,
        session_id: int,
        student_id: str,
        excused: bool,
        note: str = "",
    ) -> bool:
        """Đánh dấu 'Có phép' (hoặc hủy về Vắng/Chưa điểm danh) cho thành viên chưa check-in."""
        sid = student_id.strip()
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        clean_note = note.strip()
        if excused and not clean_note:
            clean_note = "GV xac nhan nghi co phep"
        with self._connect() as conn:
            sess = conn.execute("SELECT id, class_id, ended_at FROM sessions WHERE id = ?", (int(session_id),)).fetchone()
            if sess is None:
                return False
            already = conn.execute(
                "SELECT 1 FROM attendance_records WHERE session_id = ? AND student_id = ?",
                (int(session_id), sid),
            ).fetchone()
            if already is not None:
                raise ValueError("Sinh viên đã điểm danh có mặt, không thể chuyển sang vắng có phép.")
            member = conn.execute(
                "SELECT 1 FROM session_members WHERE session_id = ? AND student_id = ?",
                (int(session_id), sid),
            ).fetchone()
            if member is None:
                # Nếu buổi còn đang mở và sinh viên thuộc lớp, bổ sung vào snapshot trước khi ghi phép
                is_open = sess["ended_at"] is None or not str(sess["ended_at"]).strip()
                in_class = conn.execute(
                    "SELECT 1 FROM class_members WHERE class_id = ? AND student_id = ?",
                    (sess["class_id"], sid),
                ).fetchone()
                if not (is_open and in_class):
                    return False
                conn.execute(
                    "INSERT INTO session_members (session_id, student_id, added_at) VALUES (?, ?, ?)",
                    (int(session_id), sid, now),
                )
            conn.execute(
                """
                UPDATE session_members
                SET absence_status = ?, absence_note = ?, updated_at = ?
                WHERE session_id = ? AND student_id = ?
                """,
                ("Co phep" if excused else "", clean_note if excused else "", now, int(session_id), sid),
            )
            return True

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
        sid = student_id.strip()
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO attendance_records
                    (session_id, student_id, checked_in_at, status, similarity, source, note)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (int(session_id), sid, now, status, round(float(similarity), 4), source, note),
            )
            if cur.rowcount > 0:
                # Nếu sinh viên thuộc lớp của buổi học thì đảm bảo có trong session_members và xóa cờ phép cũ
                conn.execute(
                    """
                    INSERT OR IGNORE INTO session_members (session_id, student_id, added_at)
                    SELECT s.id, ?, ?
                    FROM sessions s
                    JOIN class_members cm ON cm.class_id = s.class_id AND cm.student_id = ?
                    WHERE s.id = ?
                    """,
                    (sid, now, sid, int(session_id)),
                )
                conn.execute(
                    "UPDATE session_members SET absence_status = '', absence_note = '' WHERE session_id = ? AND student_id = ?",
                    (int(session_id), sid),
                )
                return True
            return False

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
                "SELECT * FROM sessions WHERE ended_at IS NULL OR TRIM(ended_at) = '' ORDER BY id DESC LIMIT 1"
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

    # ----- Sự kiện Quan sát Hành vi (Nguồn tổng hợp duy nhất theo Episode) -----
    def log_behavior_event(
        self,
        session_id: int,
        event_type: str,
        duration_sec: float = 0.0,
        student_id: Optional[str] = None,
        track_id: int = 0,
        event_id: Optional[str] = None,
    ) -> bool:
        """Ghi sự kiện episode idempotent theo event_id.

        Nếu cùng event_id được gửi lại (retry mạng), không tạo dòng trùng.
        Nếu episode kết thúc với duration_sec dài hơn mốc chạm ngưỡng ban đầu nhưng giữ cùng event_id,
        cập nhật duration_sec lên giá trị thực tế mà không cộng tăng số lần sự kiện.
        """
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        dur = round(max(0.0, float(duration_sec)), 1)
        clean_sid = student_id.strip() if student_id and student_id.strip() else None
        clean_eid = event_id.strip() if event_id and event_id.strip() else None
        with self._connect() as conn:
            if clean_eid is not None:
                existing = conn.execute(
                    "SELECT id, duration_sec FROM behavior_events WHERE event_id = ?",
                    (clean_eid,),
                ).fetchone()
                if existing is not None:
                    if dur > float(existing["duration_sec"] or 0.0):
                        conn.execute(
                            "UPDATE behavior_events SET duration_sec = ?, event_type = ? WHERE id = ?",
                            (dur, event_type, int(existing["id"])),
                        )
                    return False
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO behavior_events
                    (event_id, session_id, student_id, track_id, event_type, duration_sec, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (clean_eid, int(session_id), clean_sid, int(track_id), event_type, dur, now),
            )
            return cur.rowcount > 0

    def get_behavior_events(
        self,
        session_id: int,
        limit: int = 30,
        class_name: Optional[str] = None,
        include_unknown: bool = True,
    ) -> List[dict]:
        filters = ["b.session_id = ?"]
        args: list = [int(session_id)]
        if not include_unknown:
            filters.append("b.student_id IS NOT NULL")
        if class_name is not None:
            cid = class_name.strip()
            if include_unknown:
                filters.append(
                    "(b.student_id IS NULL OR EXISTS ("
                    "SELECT 1 FROM class_members cm WHERE cm.class_id = ? AND cm.student_id = b.student_id))"
                )
            else:
                filters.append(
                    "EXISTS (SELECT 1 FROM class_members cm WHERE cm.class_id = ? AND cm.student_id = b.student_id)"
                )
            args.append(cid)
        args.append(int(limit))
        where_sql = " AND ".join(filters)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT b.id, b.event_id, b.student_id, COALESCE(s.full_name, 'Chưa xác định') AS full_name,
                       b.track_id, b.event_type, b.duration_sec, b.created_at
                FROM behavior_events b
                LEFT JOIN students s ON b.student_id = s.student_id
                WHERE {where_sql}
                ORDER BY b.id DESC LIMIT ?
                """,
                tuple(args),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_behavior_summary_by_student(
        self,
        session_id: int,
        class_name: Optional[str] = None,
    ) -> List[dict]:
        """Tổng hợp quan sát hành vi theo từng sinh viên đã xác nhận (không gồm Unknown)."""
        class_filter = ""
        args: list = [int(session_id)]
        if class_name is not None:
            class_filter = (
                " AND EXISTS (SELECT 1 FROM class_members cm "
                "WHERE cm.class_id = ? AND cm.student_id = b.student_id)"
            )
            args.append(class_name.strip())
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT b.student_id,
                       COALESCE(s.full_name, b.student_id) AS full_name,
                       COUNT(b.id) AS episode_count,
                       ROUND(COALESCE(SUM(b.duration_sec), 0.0), 1) AS total_duration_sec,
                       MAX(b.created_at) AS last_event_at,
                       (SELECT b2.event_type FROM behavior_events b2
                        WHERE b2.session_id = b.session_id AND b2.student_id = b.student_id
                        ORDER BY b2.id DESC LIMIT 1) AS last_event_type
                FROM behavior_events b
                JOIN students s ON s.student_id = b.student_id
                WHERE b.session_id = ? AND b.student_id IS NOT NULL
                {class_filter}
                GROUP BY b.student_id
                ORDER BY total_duration_sec DESC, episode_count DESC, b.student_id ASC
                """,
                tuple(args),
            ).fetchall()
        return [dict(r) for r in rows]

    # ----- Yêu cầu duyệt điểm danh thủ công -----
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
        class_join = ""
        args: list = [int(session_id)]
        if class_name is not None:
            class_join = "JOIN class_members cm ON cm.student_id = s.student_id AND cm.class_id = ?"
            args.insert(0, class_name.strip())
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT m.id, m.student_id, s.full_name, m.reason, m.status, m.created_at
                FROM manual_requests m
                JOIN students s ON m.student_id = s.student_id
                {class_join}
                WHERE m.session_id = ? AND m.status = 'pending'
                ORDER BY m.id ASC
                """,
                tuple(args),
            ).fetchall()
        return [dict(r) for r in rows]

    def resolve_manual_request(self, request_id: int, approve: bool, note: str = "GV duyet thu cong") -> bool:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT session_id, student_id FROM manual_requests WHERE id = ? AND status = 'pending'",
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
                conn.execute(
                    "UPDATE session_members SET absence_status = '', absence_note = '' WHERE session_id = ? AND student_id = ?",
                    (int(row["session_id"]), row["student_id"]),
                )
            return True

    def record_inattentive(
        self,
        session_id: int,
        student_id: str,
        add_event: bool = False,
        add_seconds: float = 0.0,
    ) -> None:
        """Giữ tương thích API cũ; nguồn sự thật duy nhất hiện tổng hợp trực tiếp từ behavior_events."""
        if add_event or add_seconds > 0:
            self.log_behavior_event(
                session_id=session_id,
                event_type="QUAN SAT HUONG DAU",
                duration_sec=add_seconds,
                student_id=student_id,
            )

    def get_session_attendance(
        self, session_id: int, class_name: Optional[str] = None
    ) -> List[dict]:
        """Trả về danh sách sinh viên ĐÃ CHECK-IN thật sự (không bao gồm người vắng)."""
        class_join = ""
        args: list = [int(session_id)]
        if class_name is not None:
            class_join = "JOIN class_members cm ON cm.student_id = s.student_id AND cm.class_id = ?"
            args = [class_name.strip(), int(session_id)]
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT a.student_id, s.full_name, a.checked_in_at, a.status,
                       a.similarity,
                       COALESCE(b.cnt, 0) AS inattentive_events,
                       ROUND(COALESCE(b.sec, 0.0), 1) AS inattentive_seconds,
                       COALESCE(b.cnt, 0) AS behavior_events_count,
                       ROUND(COALESCE(b.sec, 0.0), 1) AS behavior_seconds,
                       a.source, a.note
                FROM attendance_records a
                JOIN students s ON a.student_id = s.student_id
                {class_join}
                LEFT JOIN (
                    SELECT student_id, COUNT(id) AS cnt, SUM(duration_sec) AS sec
                    FROM behavior_events
                    WHERE session_id = ? AND student_id IS NOT NULL
                    GROUP BY student_id
                ) b ON b.student_id = a.student_id
                WHERE a.session_id = ?
                ORDER BY a.checked_in_at ASC
                """,
                tuple([*args[:-1], int(session_id), int(session_id)]),
            ).fetchall()
        return [dict(r) for r in rows]

    def set_session_activity_mode(self, session_id: int, activity_mode: str) -> bool:
        mode = activity_mode.strip().lower()
        if mode not in {"lecture", "seatwork", "discussion"}:
            raise ValueError("Chế độ tiết học phải thuộc: lecture, seatwork, discussion.")
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE sessions SET activity_mode = ? WHERE id = ?",
                (mode, int(session_id)),
            )
            return cur.rowcount > 0

    def accumulate_session_presence(self, session_id: int, deltas: List[dict]) -> int:
        """Tích lũy thời gian có mặt trên camera, hướng bảng, cúi ghi bài và thời gian làm việc riêng."""
        if not deltas:
            return 0
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        updated = 0
        with self._connect() as conn:
            for item in deltas:
                sid = str(item.get("student_id") or "").strip()
                if not sid:
                    continue
                pres = max(0.0, min(15.0, float(item.get("presence_sec") or 0.0)))
                facing = max(0.0, min(15.0, float(item.get("facing_sec") or 0.0)))
                down = max(0.0, min(15.0, float(item.get("head_down_sec") or 0.0)))
                off = max(0.0, min(15.0, float(item.get("off_task_sec") or 0.0)))
                unk = max(0.0, min(15.0, float(item.get("unknown_sec") or 0.0)))
                if pres <= 0.0 and facing <= 0.0 and down <= 0.0 and off <= 0.0:
                    continue
                if conn.execute("SELECT 1 FROM students WHERE student_id = ?", (sid,)).fetchone() is None:
                    continue
                conn.execute(
                    """
                    INSERT INTO session_presence
                        (session_id, student_id, first_seen_at, last_seen_at,
                         presence_seconds, facing_seconds, head_down_seconds, off_task_seconds, unknown_pose_seconds)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(session_id, student_id) DO UPDATE SET
                        last_seen_at = excluded.last_seen_at,
                        presence_seconds = ROUND(session_presence.presence_seconds + excluded.presence_seconds, 2),
                        facing_seconds = ROUND(session_presence.facing_seconds + excluded.facing_seconds, 2),
                        head_down_seconds = ROUND(session_presence.head_down_seconds + excluded.head_down_seconds, 2),
                        off_task_seconds = ROUND(session_presence.off_task_seconds + excluded.off_task_seconds, 2),
                        unknown_pose_seconds = ROUND(session_presence.unknown_pose_seconds + excluded.unknown_pose_seconds, 2)
                    """,
                    (int(session_id), sid, now, now, round(pres, 2), round(facing, 2), round(down, 2), round(off, 2), round(unk, 2)),
                )
                updated += 1
        return updated

    def get_session_roster_attendance(self, session_id: int) -> List[dict]:
        """Trả về đầy đủ thành viên của buổi học kèm thời gian có mặt, làm riêng, tỷ lệ tập trung và cảnh báo kịch bản."""
        with self._connect() as conn:
            sess = conn.execute("SELECT * FROM sessions WHERE id = ?", (int(session_id),)).fetchone()
            if sess is None:
                return []
            is_open = sess["ended_at"] is None or not str(sess["ended_at"]).strip()
            class_id = sess["class_id"] or sess["class_name"]
            if is_open and class_id:
                now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                conn.execute(
                    """
                    INSERT OR IGNORE INTO session_members (session_id, student_id, added_at)
                    SELECT ?, cm.student_id, ?
                    FROM class_members cm
                    WHERE cm.class_id = ?
                    """,
                    (int(session_id), now_str, class_id),
                )

            has_any_camera_presence = (
                conn.execute(
                    "SELECT COUNT(*) FROM session_presence WHERE session_id = ? AND presence_seconds > 0",
                    (int(session_id),),
                ).fetchone()[0]
                > 0
            )

            rows = conn.execute(
                """
                SELECT st.student_id,
                       st.full_name,
                       st.profile_status,
                       COALESCE(cm.source, 'manual') AS member_source,
                       sm.absence_status,
                       sm.absence_note,
                       a.id AS att_id,
                       a.checked_in_at,
                       a.status AS att_status,
                       a.similarity,
                       a.source,
                       a.note AS att_note,
                       COALESCE(b.cnt, 0) AS behavior_events_count,
                       ROUND(COALESCE(b.sec, 0.0), 1) AS behavior_seconds,
                       COALESCE(sp.first_seen_at, '') AS first_seen_at,
                       COALESCE(sp.last_seen_at, '') AS last_seen_at,
                       ROUND(COALESCE(sp.presence_seconds, 0.0), 1) AS presence_seconds,
                       ROUND(COALESCE(sp.facing_seconds, 0.0), 1) AS facing_seconds,
                       ROUND(COALESCE(sp.head_down_seconds, 0.0), 1) AS head_down_seconds,
                       ROUND(COALESCE(sp.off_task_seconds, 0.0), 1) AS sp_off_task_seconds
                FROM session_members sm
                JOIN students st ON st.student_id = sm.student_id
                LEFT JOIN class_members cm
                       ON cm.class_id = ? AND cm.student_id = sm.student_id
                LEFT JOIN attendance_records a
                       ON a.session_id = sm.session_id AND a.student_id = sm.student_id
                LEFT JOIN (
                    SELECT student_id, COUNT(id) AS cnt, SUM(duration_sec) AS sec
                    FROM behavior_events
                    WHERE session_id = ? AND student_id IS NOT NULL
                    GROUP BY student_id
                ) b ON b.student_id = sm.student_id
                LEFT JOIN session_presence sp
                       ON sp.session_id = sm.session_id AND sp.student_id = sm.student_id
                WHERE sm.session_id = ?
                  AND (
                      st.profile_status IN ('active', 'unregistered')
                      OR COALESCE(cm.source, 'manual') IN ('import', 'manual')
                      OR a.id IS NOT NULL
                  )
                ORDER BY
                    CASE WHEN a.id IS NOT NULL THEN 0 ELSE 1 END,
                    COALESCE(a.checked_in_at, '9999'),
                    st.student_id ASC
                """,
                (class_id, int(session_id), int(session_id)),
            ).fetchall()

        now_dt = datetime.now()
        result = []
        for r in rows:
            checked_in = r["att_id"] is not None
            if checked_in:
                status = r["att_status"]
                checked_in_at = r["checked_in_at"] or ""
                similarity = float(r["similarity"] or 0.0)
                source = r["source"] or "mobile_1to1"
                note = r["att_note"] or ""
            else:
                checked_in_at = ""
                similarity = 0.0
                if r["absence_status"] == "Co phep":
                    status = "Co phep"
                    source = "excused"
                    note = r["absence_note"] or ""
                elif is_open:
                    status = "Chua diem danh"
                    source = ""
                    note = ""
                else:
                    status = "Vang"
                    source = ""
                    note = r["absence_note"] or ""

            presence_sec = float(r["presence_seconds"] or 0.0)
            facing_sec = float(r["facing_seconds"] or 0.0)
            head_down_sec = float(r["head_down_seconds"] or 0.0)
            beh_sec = float(r["behavior_seconds"] or 0.0)
            off_task_sec = round(max(float(r["sp_off_task_seconds"] or 0.0), beh_sec), 1)
            on_task_sec = round(facing_sec + head_down_sec, 1)
            observed_pose_total = on_task_sec + off_task_sec
            if observed_pose_total > 0:
                focus_ratio = round(100.0 * on_task_sec / observed_pose_total, 1)
            elif presence_sec > 0 and off_task_sec == 0:
                focus_ratio = 100.0
            else:
                focus_ratio = None

            scenario_flag = ""
            if checked_in and presence_sec <= 0.0 and has_any_camera_presence:
                try:
                    ci_dt = datetime.strptime(checked_in_at, "%Y-%m-%d %H:%M:%S")
                    if (not is_open) or (now_dt - ci_dt).total_seconds() >= 120:
                        scenario_flag = "CHECKIN_KHONG_HIEN_DIEN_CAM"
                except ValueError:
                    scenario_flag = "CHECKIN_KHONG_HIEN_DIEN_CAM"
            elif (not checked_in) and presence_sec >= 10.0:
                scenario_flag = "CO_TREN_CAM_CHUA_CHECKIN"

            result.append(
                {
                    "student_id": r["student_id"],
                    "full_name": r["full_name"],
                    "profile_status": r["profile_status"],
                    "checked_in": checked_in,
                    "checked_in_at": checked_in_at,
                    "status": status,
                    "similarity": similarity,
                    "source": source,
                    "note": note,
                    "first_seen_at": r["first_seen_at"],
                    "last_seen_at": r["last_seen_at"],
                    "presence_seconds": presence_sec,
                    "facing_seconds": facing_sec,
                    "head_down_seconds": head_down_sec,
                    "off_task_seconds": off_task_sec,
                    "focus_ratio_percent": focus_ratio,
                    "scenario_flag": scenario_flag,
                    "behavior_events_count": int(r["behavior_events_count"]),
                    "behavior_seconds": beh_sec,
                    "inattentive_events": int(r["behavior_events_count"]),
                    "inattentive_seconds": beh_sec,
                }
            )
        return result

    def export_session_csv(
        self,
        session_id: int,
        class_name: str,
        output_dir: Path = OUTPUTS_DIR,
    ) -> Optional[Path]:
        """Xuất báo cáo đầy đủ thành viên của buổi học (điểm danh + thời gian có mặt + làm riêng + tập trung)."""
        try:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_class = "".join(c if c.isalnum() or c in "-_" else "_" for c in class_name)
            csv_path = output_dir / f"diem_danh_{safe_class}_s{session_id}_{stamp}.csv"

            records = self.get_session_roster_attendance(session_id)
            if not records:
                records = self.get_session_attendance(session_id, class_name)
            fields = [
                "mssv",
                "ho_ten",
                "thoi_gian_diem_danh",
                "trang_thai",
                "nguon_diem_danh",
                "ghi_chu",
                "do_tuong_dong",
                "thoi_gian_co_mat_giay",
                "thoi_gian_huong_bang_giay",
                "thoi_gian_cui_ghi_bai_giay",
                "thoi_gian_lam_rieng_giay",
                "ty_le_tap_trung_tham_khao",
                "canh_bao_kich_ban",
                "so_lan_quan_sat_hanh_vi",
                "tong_giay_quan_sat_hanh_vi",
            ]
            with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                for r in records:
                    checked = bool(r.get("checked_in", bool(r.get("checked_in_at"))))
                    focus_pct = r.get("focus_ratio_percent")
                    writer.writerow(
                        {
                            "mssv": r["student_id"],
                            "ho_ten": r["full_name"],
                            "thoi_gian_diem_danh": r["checked_in_at"] if checked else "",
                            "trang_thai": r["status"],
                            "nguon_diem_danh": (r.get("source") or "") if (checked or r.get("source")) else "",
                            "ghi_chu": r.get("note") or "",
                            "do_tuong_dong": f"{r['similarity']:.3f}" if checked else "",
                            "thoi_gian_co_mat_giay": round(float(r.get("presence_seconds", 0.0)), 1),
                            "thoi_gian_huong_bang_giay": round(float(r.get("facing_seconds", 0.0)), 1),
                            "thoi_gian_cui_ghi_bai_giay": round(float(r.get("head_down_seconds", 0.0)), 1),
                            "thoi_gian_lam_rieng_giay": round(float(r.get("off_task_seconds", r.get("behavior_seconds", 0.0))), 1),
                            "ty_le_tap_trung_tham_khao": f"{focus_pct:.1f}%" if focus_pct is not None else "",
                            "canh_bao_kich_ban": r.get("scenario_flag") or "",
                            "so_lan_quan_sat_hanh_vi": int(r.get("behavior_events_count", r.get("inattentive_events", 0))),
                            "tong_giay_quan_sat_hanh_vi": round(float(r.get("behavior_seconds", r.get("inattentive_seconds", 0.0))), 1),
                        }
                    )
            return csv_path
        except OSError as err:
            print(f"[DB] Không thể xuất file CSV: {err}")
            return None

    def get_class_semester_report(self, class_id: str) -> dict:
        """Tổng hợp báo cáo chuyên cần, thời gian có mặt và mức độ tập trung của CẢ LỚP qua mọi buổi học."""
        cid = class_id.strip()
        with self._connect() as conn:
            cls = conn.execute("SELECT * FROM classes WHERE class_id = ?", (cid,)).fetchone()
            sessions = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM sessions WHERE class_id = ? ORDER BY id ASC",
                    (cid,),
                ).fetchall()
            ]
            students = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT s.student_id, s.full_name, s.profile_status, COALESCE(cm.source, 'manual') AS member_source
                    FROM class_members cm
                    JOIN students s ON s.student_id = cm.student_id
                    WHERE cm.class_id = ?
                      AND (s.profile_status IN ('active', 'unregistered') OR COALESCE(cm.source, 'manual') IN ('import', 'manual'))
                    ORDER BY s.student_id ASC
                    """,
                    (cid,),
                ).fetchall()
            ]

        per_session_rosters: Dict[int, Dict[str, dict]] = {}
        for sess in sessions:
            sid_num = int(sess["id"])
            per_session_rosters[sid_num] = {
                row["student_id"]: row for row in self.get_session_roster_attendance(sid_num)
            }

        known_ids = {s["student_id"] for s in students}
        for roster_map in per_session_rosters.values():
            for st_id, r_info in roster_map.items():
                if st_id not in known_ids:
                    known_ids.add(st_id)
                    students.append(
                        {
                            "student_id": st_id,
                            "full_name": r_info["full_name"],
                            "profile_status": r_info.get("profile_status", "active"),
                        }
                    )
        students.sort(key=lambda x: x["student_id"])

        report_rows: List[dict] = []
        for st in students:
            sid_val = st["student_id"]
            present_cnt = 0
            late_cnt = 0
            absent_cnt = 0
            excused_cnt = 0
            counted_sessions = 0
            total_presence_sec = 0.0
            total_on_task_sec = 0.0
            total_off_task_sec = 0.0
            total_episodes = 0
            session_statuses: Dict[int, str] = {}

            for sess in sessions:
                s_num = int(sess["id"])
                entry = per_session_rosters[s_num].get(sid_val)
                if entry is None:
                    session_statuses[s_num] = "--"
                    continue
                st_code = entry["status"]
                session_statuses[s_num] = st_code
                if st_code in {"Co mat", "Co mat (Thu cong)"}:
                    present_cnt += 1
                    counted_sessions += 1
                elif st_code == "Di muon":
                    late_cnt += 1
                    counted_sessions += 1
                elif st_code == "Vang":
                    absent_cnt += 1
                    counted_sessions += 1
                elif st_code == "Co phep":
                    excused_cnt += 1
                    counted_sessions += 1

                total_presence_sec += float(entry.get("presence_seconds", 0.0))
                total_on_task_sec += float(entry.get("facing_seconds", 0.0)) + float(entry.get("head_down_seconds", 0.0))
                total_off_task_sec += float(entry.get("off_task_seconds", 0.0))
                total_episodes += int(entry.get("behavior_events_count", 0))

            attended_total = present_cnt + late_cnt
            attendance_rate = (
                round(100.0 * (attended_total + excused_cnt) / counted_sessions, 1)
                if counted_sessions > 0
                else 0.0
            )
            pose_sum = total_on_task_sec + total_off_task_sec
            focus_rate = (
                round(100.0 * total_on_task_sec / pose_sum, 1)
                if pose_sum > 0
                else (100.0 if total_presence_sec > 0 and total_off_task_sec == 0 else None)
            )
            report_rows.append(
                {
                    "student_id": sid_val,
                    "full_name": st["full_name"],
                    "profile_status": st["profile_status"],
                    "total_sessions": counted_sessions,
                    "present_sessions": present_cnt,
                    "late_sessions": late_cnt,
                    "absent_sessions": absent_cnt,
                    "excused_sessions": excused_cnt,
                    "attendance_rate_percent": attendance_rate,
                    "total_presence_seconds": round(total_presence_sec, 1),
                    "total_off_task_seconds": round(total_off_task_sec, 1),
                    "total_behavior_episodes": total_episodes,
                    "focus_rate_percent": focus_rate,
                    "session_statuses": session_statuses,
                }
            )

        return {
            "class_id": cid,
            "class_name": cls["class_name"] if cls else cid,
            "sessions": sessions,
            "students": report_rows,
        }

    def export_class_report_csv(
        self,
        class_id: str,
        output_dir: Path = OUTPUTS_DIR,
    ) -> Optional[Path]:
        """Xuất báo cáo tổng hợp theo lớp xuyên suốt tất cả các buổi học ra CSV UTF-8-SIG."""
        try:
            report = self.get_class_semester_report(class_id)
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_class = "".join(c if c.isalnum() or c in "-_" else "_" for c in report["class_id"])
            csv_path = output_dir / f"bao_cao_lop_{safe_class}_{stamp}.csv"

            session_cols = []
            for sess in report["sessions"]:
                s_id = int(sess["id"])
                s_date = (sess.get("session_date") or (sess.get("started_at") or "")[:10]).replace("-", "")
                col_name = f"buoi_{s_id}_{s_date}" if s_date else f"buoi_{s_id}"
                session_cols.append((s_id, col_name))

            fields = [
                "mssv",
                "ho_ten",
                "trang_thai_ho_so",
                "tong_so_buoi",
                "so_buoi_co_mat",
                "so_buoi_di_muon",
                "so_buoi_vang",
                "so_buoi_co_phep",
                "ty_le_chuyen_can_phan_tram",
                "tong_thoi_gian_co_mat_phut",
                "tong_thoi_gian_lam_rieng_giay",
                "tong_so_dot_quan_sat",
                "ty_le_tap_trung_tham_khao",
                *[col for _, col in session_cols],
            ]

            with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                for row in report["students"]:
                    focus = row["focus_rate_percent"]
                    out = {
                        "mssv": row["student_id"],
                        "ho_ten": row["full_name"],
                        "trang_thai_ho_so": row["profile_status"],
                        "tong_so_buoi": row["total_sessions"],
                        "so_buoi_co_mat": row["present_sessions"],
                        "so_buoi_di_muon": row["late_sessions"],
                        "so_buoi_vang": row["absent_sessions"],
                        "so_buoi_co_phep": row["excused_sessions"],
                        "ty_le_chuyen_can_phan_tram": f"{row['attendance_rate_percent']:.1f}%",
                        "tong_thoi_gian_co_mat_phut": round(row["total_presence_seconds"] / 60.0, 2),
                        "tong_thoi_gian_lam_rieng_giay": row["total_off_task_seconds"],
                        "tong_so_dot_quan_sat": row["total_behavior_episodes"],
                        "ty_le_tap_trung_tham_khao": f"{focus:.1f}%" if focus is not None else "",
                    }
                    for s_id, col_name in session_cols:
                        out[col_name] = row["session_statuses"].get(s_id, "--")
                    writer.writerow(out)
            return csv_path
        except OSError as err:
            print(f"[DB] Không thể xuất báo cáo tổng hợp lớp: {err}")
            return None
