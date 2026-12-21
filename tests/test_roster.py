import csv
import sqlite3
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from database.attendance_db import AttendanceDB


class RosterTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/'test.db'
        self.db=AttendanceDB(self.path)
        self.db.upsert_student('S1','Sinh viên 1','A')
        self.db.upsert_student('S2','Sinh viên 2','A')

    def test_two_classes_independent_sessions_and_shared_embeddings(self):
        b=self.db.ensure_class('B')
        self.db.add_class_member(b,'S1')
        self.db.add_embedding('S1',np.ones(128))
        a,_=self.db.create_session('A'); bsession,_=self.db.create_session('B')
        self.assertTrue(self.db.mark_attendance(a,'S1',.8))
        self.assertFalse(self.db.has_checked_in(bsession,'S1'))
        self.assertTrue(self.db.mark_attendance(bsession,'S1',.8))
        self.assertEqual(set(self.db.load_gallery(class_name='B')),{'S1'})
        self.assertEqual(self.db.get_student_embedding_count('S1'),1)

    def test_open_missing_then_closed_absent_and_excused_without_fake_checkin(self):
        sid,_=self.db.create_session('A')
        self.assertEqual(self.db.get_session_roster(sid)[0]['status'],'Chua diem danh')
        self.db.finish_session(sid,0,0)
        self.db.excuse_absence(sid,'S1',True,'Khám bệnh')
        rows=self.db.get_session_roster(sid)
        self.assertEqual([r['status'] for r in rows],['Co phep','Vang'])
        self.assertTrue(all(r['checked_in_at'] is None for r in rows))
        self.assertFalse(self.db.has_checked_in(sid,'S1'))
        with self.db._connect() as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM attendance_records').fetchone()[0],0)

    def test_excuse_requires_reason_closed_session_and_no_checkin(self):
        sid,_=self.db.create_session('A')
        with self.assertRaises(ValueError): self.db.excuse_absence(sid,'S1',True,'Lý do')
        self.db.mark_attendance(sid,'S1',.8)
        self.db.finish_session(sid,0,0)
        with self.assertRaises(ValueError): self.db.excuse_absence(sid,'S2',True,' ')
        with self.assertRaises(ValueError): self.db.excuse_absence(sid,'S1',True,'Lý do')

    def test_roster_immutable_when_class_changes_and_on_restart(self):
        sid,_=self.db.create_session('A')
        cid=self.db.ensure_class('A')
        self.db.remove_class_member(cid,'S1')
        self.db.upsert_student('S3','Sinh viên 3','A')
        self.db=AttendanceDB(self.path)
        self.assertEqual({r['student_id'] for r in self.db.get_session_roster(sid)},{'S1','S2'})
        new,_=self.db.create_session('A')
        self.assertEqual({r['student_id'] for r in self.db.get_session_roster(new)},{'S2','S3'})

    def test_explicit_member_add_only_correct_open_session(self):
        sid,_=self.db.create_session('A')
        self.db.upsert_student('S3','Ba','B')
        self.db.add_class_member(self.db.ensure_class('A'),'S3',sid)
        self.assertTrue(self.db.is_session_member(sid,'S3'))
        with self.assertRaises(ValueError): self.db.add_class_member(self.db.ensure_class('B'),'S2',sid)
        self.db.finish_session(sid,0,0)
        with self.assertRaises(ValueError): self.db.add_class_member(self.db.ensure_class('A'),'S3',sid)

    def test_non_member_and_closed_session_cannot_check_in(self):
        sid,_=self.db.create_session('B')
        with self.assertRaises(ValueError): self.db.mark_attendance(sid,'S1',.8)
        sid,_=self.db.create_session('A'); self.db.finish_session(sid,0,0)
        with self.assertRaises(ValueError): self.db.mark_attendance(sid,'S1',.8)

    def test_concurrent_retry_is_unique(self):
        sid,_=self.db.create_session('A')
        with ThreadPoolExecutor(max_workers=6) as pool:
            inserted=list(pool.map(lambda _:self.db.mark_attendance(sid,'S1',.8),range(12)))
        self.assertEqual(sum(inserted),1)

    def test_close_idempotent_and_restart_preserves_start(self):
        sid,_=self.db.create_session('A')
        old=self.db.get_session(sid)['started_at']
        reopened=AttendanceDB(self.path)
        self.assertEqual(reopened.get_latest_open_session()['started_at'],old)
        reopened.finish_session(sid,2,1)
        first=reopened.get_session(sid)
        reopened.finish_session(sid,99,99)
        self.assertEqual(first,reopened.get_session(sid))

    def test_csv_full_roster_and_behavior_derived_once(self):
        sid,_=self.db.create_session('A'); self.db.mark_attendance(sid,'S1',.8)
        event=dict(session_id=sid,student_id='S1',event_type='CÚI ĐẦU',duration_sec=7,event_id='same-event',started_at=1,ended_at=8)
        self.assertTrue(self.db.log_behavior_event(**event))
        self.assertFalse(self.db.log_behavior_event(**event))
        self.db.finish_session(sid,0,0)
        path=self.db.export_session_csv(sid,'A',Path(self.temp.name))
        with path.open(encoding='utf-8-sig',newline='') as stream: rows=list(csv.DictReader(stream))
        self.assertEqual(len(rows),2)
        self.assertEqual(rows[0]['so_lan_mat_tap_trung'],'1')
        self.assertEqual(rows[0]['tong_giay_mat_tap_trung'],'7.0')
        self.assertEqual(rows[1]['trang_thai'],'Vang')
        self.assertEqual(rows[1]['thoi_gian_diem_danh'],'')

    def test_remove_one_class_preserves_other_class_and_history(self):
        cid=self.db.ensure_class('B'); self.db.add_class_member(cid,'S1')
        sid,_=self.db.create_session('B')
        self.db.remove_class_member(cid,'S1')
        self.assertIsNotNone(self.db.get_student('S1'))
        self.assertTrue(self.db.is_session_member(sid,'S1'))
        self.assertEqual(len(self.db.list_students('A')),2)

    def test_delete_retains_history_and_removes_biometrics(self):
        self.db.add_embedding('S1',np.ones(128))
        sid,_=self.db.create_session('A'); self.db.mark_attendance(sid,'S1',.8)
        self.db.delete_student('S1')
        self.assertTrue(self.db.has_checked_in(sid,'S1'))
        self.assertEqual(self.db.get_student_embedding_count('S1'),0)
        self.assertNotIn('S1',{r['student_id'] for r in self.db.list_students()})

    def test_rename_student_preserves_relations(self):
        sid,_=self.db.create_session('A'); self.db.mark_attendance(sid,'S1',.8)
        self.db.update_student_profile('S1','NEW','Tên mới')
        self.assertTrue(self.db.is_session_member(sid,'NEW'))
        self.assertTrue(self.db.has_checked_in(sid,'NEW'))

    def test_migration_copy_checker_keeps_source_bytes(self):
        from database.check_migration import check
        before=self.path.read_bytes()
        result=check(self.path)
        self.assertEqual(result['status'],'OK_COPY_ONLY')
        self.assertEqual(self.path.read_bytes(),before)


class MigrationTests(unittest.TestCase):
    def test_legacy_migrate_twice_backup_and_historical_limit(self):
        with TemporaryDirectory() as temp:
            path=Path(temp)/'legacy.db'
            conn=sqlite3.connect(path)
            conn.executescript("""
                CREATE TABLE students(student_id TEXT PRIMARY KEY,full_name TEXT NOT NULL,
                    class_name TEXT DEFAULT '',profile_status TEXT DEFAULT 'active',created_at TEXT NOT NULL);
                CREATE TABLE face_embeddings(id INTEGER PRIMARY KEY,student_id TEXT NOT NULL,
                    embedding BLOB NOT NULL,sharpness REAL DEFAULT 0,created_at TEXT NOT NULL,
                    FOREIGN KEY(student_id) REFERENCES students(student_id) ON DELETE CASCADE);
                CREATE TABLE sessions(id INTEGER PRIMARY KEY,class_name TEXT NOT NULL,started_at TEXT NOT NULL,
                    ended_at TEXT,max_people INTEGER DEFAULT 0,avg_people REAL DEFAULT 0);
                CREATE TABLE attendance_records(id INTEGER PRIMARY KEY,session_id INTEGER NOT NULL,
                    student_id TEXT NOT NULL,checked_in_at TEXT NOT NULL,status TEXT NOT NULL,
                    similarity REAL NOT NULL,source TEXT,note TEXT DEFAULT '',
                    inattentive_events INTEGER DEFAULT 0,inattentive_seconds REAL DEFAULT 0,
                    UNIQUE(session_id,student_id));
                INSERT INTO students VALUES('OLD','Người cũ','A','active','2026-01-01 08:00:00');
                INSERT INTO sessions VALUES(1,'A','2026-01-01 08:00:00','2026-01-01 09:00:00',1,1);
                INSERT INTO attendance_records VALUES(1,1,'OLD','2026-01-01 08:01:00','Co mat',0.8,'camera','',0,0);
            """)
            conn.execute("INSERT INTO face_embeddings VALUES(1,'OLD',?,30,'2026-01-01 08:00:00')",(np.ones(128,dtype=np.float32).tobytes(),))
            conn.commit(); conn.close(); sid=1
            db=AttendanceDB(path); db=AttendanceDB(path)
            self.assertEqual(db.get_student_embedding_count('OLD'),1)
            self.assertEqual(len(db.get_session_roster(sid)),1)
            self.assertEqual(db.get_session(sid)['roster_origin'],'legacy_records_only')
            self.assertTrue(path.with_name(path.name+'.before-roster-v2.bak').is_file())
            with db._connect() as conn: self.assertEqual(list(conn.execute('PRAGMA foreign_key_check')),[])

    def test_existing_classes_enrollments_reused(self):
        with TemporaryDirectory() as temp:
            path=Path(temp)/'other.db'
            db=AttendanceDB(path); db.upsert_student('S','Tên','A')
            with db._connect() as conn:
                conn.execute('DELETE FROM smart_room_migrations')
                conn.execute('ALTER TABLE class_members RENAME TO enrollments')
                conn.execute('ALTER TABLE classes RENAME COLUMN name TO class_name')
            db=AttendanceDB(path)
            self.assertEqual(len(db.list_students('A')),1)
            with db._connect() as conn:
                names={r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                self.assertNotIn('enrollments',names)

    def test_unknown_schema_refused_before_mutation(self):
        with TemporaryDirectory() as temp:
            path=Path(temp)/'unknown.db'
            conn=sqlite3.connect(path); conn.execute('CREATE TABLE classes(code TEXT)'); conn.commit(); conn.close()
            original=path.read_bytes()
            with self.assertRaises(RuntimeError): AttendanceDB(path)
            self.assertEqual(path.read_bytes(),original)
