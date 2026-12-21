"""Versioned, additive roster migration and session membership operations."""
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path


def prepare_database(path):
    """Inspect before mutation and keep a consistent SQLite backup before migration."""
    path = Path(path)
    if not path.exists():
        return
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for table in ('classes', 'class_members', 'enrollments'):
            if table not in tables:
                continue
            cols = {r[1] for r in conn.execute(f'PRAGMA table_info({table})')}
            required = {'id'} if table == 'classes' else {'class_id', 'student_id'}
            if not required <= cols or (table == 'classes' and not {'name', 'class_name'} & cols):
                raise RuntimeError(f'Schema {table} không tương thích; chưa thay đổi dữ liệu. Cần ánh xạ thủ công.')
        if {'class_members', 'enrollments'} <= tables:
            raise RuntimeError('Có cả class_members và enrollments; cần đối chiếu trước migration.')
        if 'smart_room_migrations' in tables and conn.execute(
            'SELECT 1 FROM smart_room_migrations WHERE version=2'
        ).fetchone():
            return
        backup = path.with_name(path.name + '.before-roster-v2.bak')
        if not backup.exists():
            with closing(sqlite3.connect(backup)) as target:
                conn.backup(target)


def migrate_roster(conn):
    """Run inside the caller transaction; repeat without re-enrolling removed people."""
    conn.execute('CREATE TABLE IF NOT EXISTS smart_room_migrations(version INTEGER PRIMARY KEY, applied_at TEXT)')
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if 'enrollments' in tables and 'class_members' not in tables:
        conn.execute('ALTER TABLE enrollments RENAME TO class_members')
    conn.execute('CREATE TABLE IF NOT EXISTS classes(id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE)')
    cols = {r[1] for r in conn.execute('PRAGMA table_info(classes)')}
    if 'name' not in cols:
        conn.execute('ALTER TABLE classes RENAME COLUMN class_name TO name')
    conn.execute('CREATE UNIQUE INDEX IF NOT EXISTS idx_classes_name ON classes(name)')
    conn.execute('''CREATE TABLE IF NOT EXISTS class_members(
        class_id INTEGER NOT NULL REFERENCES classes(id),
        student_id TEXT NOT NULL REFERENCES students(student_id),
        PRIMARY KEY(class_id, student_id))''')
    conn.execute('CREATE UNIQUE INDEX IF NOT EXISTS idx_members_unique ON class_members(class_id,student_id)')
    cols = {r[1] for r in conn.execute('PRAGMA table_info(sessions)')}
    if 'class_id' not in cols:
        conn.execute('ALTER TABLE sessions ADD COLUMN class_id INTEGER REFERENCES classes(id)')
    if 'room' not in cols:
        conn.execute("ALTER TABLE sessions ADD COLUMN room TEXT NOT NULL DEFAULT ''")
    if 'roster_origin' not in cols:
        conn.execute("ALTER TABLE sessions ADD COLUMN roster_origin TEXT NOT NULL DEFAULT 'legacy_records_only'")
    conn.execute('''CREATE TABLE IF NOT EXISTS session_members(
        session_id INTEGER NOT NULL REFERENCES sessions(id),
        student_id TEXT NOT NULL REFERENCES students(student_id),
        full_name TEXT NOT NULL,
        attendance_override TEXT,
        note TEXT NOT NULL DEFAULT '',
        PRIMARY KEY(session_id,student_id))''')
    conn.execute('''CREATE TABLE IF NOT EXISTS deletion_jobs(
        student_id TEXT PRIMARY KEY, requested_at TEXT NOT NULL)''')
    event_cols = {r[1] for r in conn.execute('PRAGMA table_info(behavior_events)')}
    for name,kind in (('started_at','REAL'),('ended_at','REAL'),('end_reason','TEXT')):
        if name not in event_cols:
            conn.execute(f'ALTER TABLE behavior_events ADD COLUMN {name} {kind}')
    if conn.execute('SELECT 1 FROM smart_room_migrations WHERE version=2').fetchone():
        return
    conn.execute("INSERT OR IGNORE INTO classes(name) SELECT DISTINCT TRIM(class_name) FROM students WHERE TRIM(COALESCE(class_name,''))<>''")
    conn.execute("INSERT OR IGNORE INTO classes(name) SELECT DISTINCT TRIM(class_name) FROM sessions WHERE TRIM(COALESCE(class_name,''))<>''")
    conn.execute('''INSERT OR IGNORE INTO class_members(class_id,student_id)
        SELECT c.id,s.student_id FROM students s JOIN classes c ON c.name=TRIM(s.class_name)''')
    conn.execute('UPDATE sessions SET class_id=(SELECT id FROM classes WHERE name=TRIM(sessions.class_name)) WHERE class_id IS NULL')
    # Closed legacy sessions only have evidence for people actually recorded.
    conn.execute('''INSERT OR IGNORE INTO session_members(session_id,student_id,full_name)
        SELECT a.session_id,a.student_id,s.full_name FROM attendance_records a JOIN students s USING(student_id)''')
    # An open legacy session may use today's roster, explicitly labelled reconstructed.
    conn.execute('''INSERT OR IGNORE INTO session_members(session_id,student_id,full_name)
        SELECT se.id,s.student_id,s.full_name FROM sessions se
        JOIN class_members cm ON cm.class_id=se.class_id JOIN students s USING(student_id)
        WHERE se.ended_at IS NULL''')
    conn.execute("UPDATE sessions SET roster_origin='legacy_open_reconstructed' WHERE ended_at IS NULL")
    conn.execute("INSERT INTO smart_room_migrations VALUES(2,datetime('now'))")


class RosterOperations:
    def list_deletion_jobs(self):
        with self._connect() as conn:
            return [dict(r) for r in conn.execute('SELECT * FROM deletion_jobs ORDER BY requested_at')]

    def list_classes(self):
        with self._connect() as conn:
            return [dict(r) for r in conn.execute('''SELECT c.*,COUNT(cm.student_id) member_count
                FROM classes c LEFT JOIN class_members cm ON cm.class_id=c.id GROUP BY c.id ORDER BY c.name''')]

    def ensure_class(self, name):
        name = name.strip()
        if not name:
            raise ValueError('Tên lớp không được trống.')
        with self._connect() as conn:
            conn.execute('INSERT OR IGNORE INTO classes(name) VALUES(?)', (name,))
            return conn.execute('SELECT id FROM classes WHERE name=?', (name,)).fetchone()[0]

    def add_class_member(self, class_id, student_id, session_id=None):
        """Adding to an open session is explicit; past rosters are never rewritten."""
        with self._connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            student = conn.execute("SELECT * FROM students WHERE student_id=? AND profile_status<>'deleted'", (student_id,)).fetchone()
            if student is None:
                raise ValueError('Không tìm thấy hồ sơ sinh viên.')
            if not conn.execute('SELECT 1 FROM classes WHERE id=?', (class_id,)).fetchone():
                raise ValueError('Không tìm thấy lớp.')
            conn.execute('INSERT OR IGNORE INTO class_members(class_id,student_id) VALUES(?,?)', (class_id,student_id))
            if session_id is not None:
                se = conn.execute('SELECT * FROM sessions WHERE id=?', (session_id,)).fetchone()
                if not se or se['ended_at'] or se['class_id'] != class_id:
                    raise ValueError('Chỉ bổ sung thành viên cho đúng buổi đang mở.')
                conn.execute('INSERT OR IGNORE INTO session_members(session_id,student_id,full_name) VALUES(?,?,?)',
                             (session_id,student_id,student['full_name']))

    def remove_class_member(self, class_id, student_id):
        with self._connect() as conn:
            conn.execute('DELETE FROM class_members WHERE class_id=? AND student_id=?', (class_id,student_id))

    def is_session_member(self, session_id, student_id):
        with self._connect() as conn:
            return conn.execute('SELECT 1 FROM session_members WHERE session_id=? AND student_id=?', (session_id,student_id)).fetchone() is not None

    def list_sessions(self):
        with self._connect() as conn:
            return [dict(r) for r in conn.execute('SELECT * FROM sessions ORDER BY id DESC LIMIT 200')]

    def get_session(self, session_id):
        with self._connect() as conn:
            row = conn.execute('SELECT * FROM sessions WHERE id=?', (session_id,)).fetchone()
            return dict(row) if row else None

    def excuse_absence(self, session_id, student_id, excused, reason):
        if excused and not reason.strip():
            raise ValueError('Có phép phải kèm lý do.')
        with self._connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            se = conn.execute('SELECT ended_at FROM sessions WHERE id=?', (session_id,)).fetchone()
            if not se or not se['ended_at']:
                raise ValueError('Chỉ sửa vắng/có phép sau khi đóng buổi.')
            if conn.execute('SELECT 1 FROM attendance_records WHERE session_id=? AND student_id=?', (session_id,student_id)).fetchone():
                raise ValueError('Sinh viên đã check-in; không đổi thành vắng/có phép.')
            cur = conn.execute('UPDATE session_members SET attendance_override=?,note=? WHERE session_id=? AND student_id=?',
                               ('Co phep' if excused else None,reason.strip(),session_id,student_id))
            if not cur.rowcount:
                raise ValueError('Sinh viên không thuộc buổi học.')

    def get_session_roster(self, session_id):
        with self._connect() as conn:
            rows = conn.execute('''SELECT sm.student_id,sm.full_name,a.checked_in_at,
                CASE WHEN a.id IS NOT NULL THEN a.status WHEN sm.attendance_override='Co phep' THEN 'Co phep'
                     WHEN se.ended_at IS NULL THEN 'Chua diem danh' ELSE 'Vang' END status,
                COALESCE(a.similarity,0.0) similarity,COALESCE(a.source,'') source,
                CASE WHEN a.id IS NOT NULL THEN a.note ELSE sm.note END note,
                (SELECT COUNT(*) FROM behavior_events b WHERE b.session_id=sm.session_id AND b.student_id=sm.student_id AND b.ended_at IS NOT NULL) inattentive_events,
                COALESCE((SELECT SUM(b.duration_sec) FROM behavior_events b WHERE b.session_id=sm.session_id AND b.student_id=sm.student_id AND b.ended_at IS NOT NULL),0.0) inattentive_seconds
                FROM session_members sm JOIN sessions se ON se.id=sm.session_id
                LEFT JOIN attendance_records a ON a.session_id=sm.session_id AND a.student_id=sm.student_id
                WHERE sm.session_id=? ORDER BY sm.student_id''', (session_id,)).fetchall()
            return [dict(r) for r in rows]
