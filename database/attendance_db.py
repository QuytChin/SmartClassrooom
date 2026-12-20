"""Quản lý cơ sở dữ liệu SQLite cho sinh viên, vector khuôn mặt và điểm danh chống trùng lặp."""

import csv
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

from config import DB_PATH, OUTPUTS_DIR


class AttendanceDB:
    """Cơ sở dữ liệu SQLite cục bộ lưu sinh viên, embedding 128D và lịch sử điểm danh."""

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
                """
            )
            # Di chuyển schema an toàn cho DB cũ nếu thiếu cột source/note/profile_status
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(attendance_records)").fetchall()}
            if "source" not in cols:
                conn.execute("ALTER TABLE attendance_records ADD COLUMN source TEXT DEFAULT 'camera'")
            if "note" not in cols:
                conn.execute("ALTER TABLE attendance_records ADD COLUMN note TEXT DEFAULT ''")
            scols = {r["name"] for r in conn.execute("PRAGMA table_info(students)").fetchall()}
            if "profile_status" not in scols:
                conn.execute("ALTER TABLE students ADD COLUMN profile_status TEXT DEFAULT 'active'")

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

    def delete_student(self, student_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM students WHERE student_id = ?", (student_id.strip(),))
            return cur.rowcount > 0

    def get_gallery_signature(self) -> Tuple[int, int]:
        """Trả về (số sinh viên active, tổng số embedding) để camera lớp biết khi nào cần reload."""
        with self._connect() as conn:
            s_cnt = conn.execute(
                "SELECT COUNT(*) FROM students WHERE profile_status = 'active'"
            ).fetchone()[0]
            e_cnt = conn.execute(
                """
                SELECT COUNT(*) FROM face_embeddings e
                JOIN students s ON s.student_id = e.student_id
                WHERE s.profile_status = 'active'
                """
            ).fetchone()[0]
        return int(s_cnt), int(e_cnt)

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

    def load_gallery(self, only_active: bool = True) -> Dict[str, dict]:
        """Tải toàn bộ sinh viên (mặc định chỉ hồ sơ đã duyệt) và vector 128D vào RAM."""
        gallery: Dict[str, dict] = {}
        query = """
            SELECT s.student_id, s.full_name, s.class_name, s.profile_status, e.embedding
            FROM students s
            JOIN face_embeddings e ON s.student_id = e.student_id
        """
        if only_active:
            query += " WHERE s.profile_status = 'active'"
        with self._connect() as conn:
            rows = conn.execute(query).fetchall()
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

    def list_students(self) -> List[dict]:
        with self._connect() as conn:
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
        return [dict(r) for r in rows]

    def create_session(self, class_name: str) -> Tuple[int, datetime]:
        started_at = datetime.now()
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO sessions (class_name, started_at) VALUES (?, ?)",
                (class_name.strip(), started_at.strftime("%Y-%m-%d %H:%M:%S")),
            )
            return int(cur.lastrowid), started_at

    def finish_session(self, session_id: int, max_people: int, avg_people: float) -> None:
        ended_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE sessions
                SET ended_at = ?, max_people = ?, avg_people = ?
                WHERE id = ?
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

    def log_behavior_event(
        self,
        session_id: int,
        event_type: str,
        duration_sec: float = 0.0,
        student_id: Optional[str] = None,
        track_id: int = 0,
    ) -> None:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO behavior_events (session_id, student_id, track_id, event_type, duration_sec, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (int(session_id), student_id, int(track_id), event_type, round(float(duration_sec), 1), now),
            )

    def get_behavior_events(self, session_id: int, limit: int = 30) -> List[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT b.id, b.student_id, COALESCE(s.full_name, 'Unknown') AS full_name,
                       b.track_id, b.event_type, b.duration_sec, b.created_at
                FROM behavior_events b
                LEFT JOIN students s ON b.student_id = s.student_id
                WHERE b.session_id = ?
                ORDER BY b.id DESC LIMIT ?
                """,
                (int(session_id), int(limit)),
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

    def list_manual_requests(self, session_id: int) -> List[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT m.id, m.student_id, s.full_name, m.reason, m.status, m.created_at
                FROM manual_requests m
                JOIN students s ON m.student_id = s.student_id
                WHERE m.session_id = ? AND m.status = 'pending'
                ORDER BY m.id ASC
                """,
                (int(session_id),),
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
            return True

    def record_inattentive(
        self,
        session_id: int,
        student_id: str,
        add_event: bool = False,
        add_seconds: float = 0.0,
    ) -> None:
        """Cập nhật số lần và thời gian mất tập trung của sinh viên trong buổi học."""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE attendance_records
                SET inattentive_events = inattentive_events + ?,
                    inattentive_seconds = inattentive_seconds + ?
                WHERE session_id = ? AND student_id = ?
                """,
                (1 if add_event else 0, float(add_seconds), int(session_id), student_id),
            )

    def get_session_attendance(self, session_id: int) -> List[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT a.student_id, s.full_name, a.checked_in_at, a.status,
                       a.similarity, a.inattentive_events, a.inattentive_seconds
                FROM attendance_records a
                JOIN students s ON a.student_id = s.student_id
                WHERE a.session_id = ?
                ORDER BY a.checked_in_at ASC
                """,
                (int(session_id),),
            ).fetchall()
        return [dict(r) for r in rows]

    def export_session_csv(
        self,
        session_id: int,
        class_name: str,
        output_dir: Path = OUTPUTS_DIR,
    ) -> Optional[Path]:
        """Xuất báo cáo điểm danh & mức độ tập trung của buổi học ra CSV (UTF-8-SIG cho Excel)."""
        try:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_class = "".join(c if c.isalnum() or c in "-_" else "_" for c in class_name)
            csv_path = output_dir / f"diem_danh_{safe_class}_s{session_id}_{stamp}.csv"

            records = self.get_session_attendance(session_id)
            fields = [
                "mssv",
                "ho_ten",
                "thoi_gian_diem_danh",
                "trang_thai",
                "do_tuong_dong",
                "so_lan_mat_tap_trung",
                "tong_giay_mat_tap_trung",
            ]
            with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                for r in records:
                    writer.writerow(
                        {
                            "mssv": r["student_id"],
                            "ho_ten": r["full_name"],
                            "thoi_gian_diem_danh": r["checked_in_at"],
                            "trang_thai": r["status"],
                            "do_tuong_dong": f"{r['similarity']:.3f}",
                            "so_lan_mat_tap_trung": r["inattentive_events"],
                            "tong_giay_mat_tap_trung": round(r["inattentive_seconds"], 1),
                        }
                    )
            return csv_path
        except OSError as err:
            print(f"[DB] Không thể xuất file CSV: {err}")
            return None
