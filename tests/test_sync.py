import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from database.attendance_db import AttendanceDB
from vision.classroom_sync import ClassroomSync


class SyncTests(unittest.TestCase):
    def test_durable_retry_and_restart_keep_the_same_event_id(self):
        with TemporaryDirectory() as temp:
            db=AttendanceDB(Path(temp)/'outbox.db')
            sync=ClassroomSync('http://unused',outbox_db=db)
            sync.event(dict(session_id=1,student_id='S',event_type='QUAY NGANG',duration_sec=5))
            original=db.list_camera_messages('event')[0]
            sync._request=Mock(side_effect=TimeoutError('ambiguous result'))
            with self.assertRaises(TimeoutError):
                sync._send_pending('_events','_pending_event','/api/camera/event')
            self.assertEqual(sync._pending_event['event_id'],original['event_id'])
            restarted=ClassroomSync('http://unused',outbox_db=db); restarted._restore_outbox()
            restarted._request=Mock(return_value={'ok':True})
            restarted._send_pending('_events','_pending_event','/api/camera/event')
            sent=restarted._request.call_args.args[1]
            self.assertEqual(sent['event_id'],original['event_id'])
            self.assertEqual(db.list_camera_messages('event'),[])
