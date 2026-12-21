"""ASGI requests in-process; no sockets, webcam, face data, model loading or httpx."""
import asyncio
import base64
import importlib.util
import json
import os
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from database.attendance_db import AttendanceDB


async def asgi_request(app,method,path,body=None,headers=()):
    data=json.dumps(body).encode() if body is not None else b''
    messages=[]
    delivered=False
    async def receive():
        nonlocal delivered
        if not delivered:
            delivered=True
            return {'type':'http.request','body':data,'more_body':False}
        await asyncio.Event().wait()
    async def send(message): messages.append(message)
    scope=dict(type='http',asgi={'version':'3.0','spec_version':'2.4'},http_version='1.1',
        method=method,scheme='http',path=path,raw_path=path.encode(),query_string=b'',root_path='',
        server=('testserver',80),client=('127.0.0.1',123),
        headers=[(b'host',b'testserver'),(b'content-type',b'application/json'),
                 (b'content-length',str(len(data)).encode()),*headers])
    await asyncio.wait_for(app(scope,receive,send),5)
    status=next(m['status'] for m in messages if m['type']=='http.response.start')
    raw=b''.join(m.get('body',b'') for m in messages if m['type']=='http.response.body')
    try: content=json.loads(raw)
    except (ValueError,UnicodeDecodeError): content=raw
    return status,content


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.db=AttendanceDB(Path(self.temp.name)/'api.db')
        spec=importlib.util.spec_from_file_location('smart_room_test_server',Path('server.py'))
        self.server=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=self.server
        self.addCleanup(lambda:sys.modules.pop(spec.name,None))
        with patch.dict(os.environ,{'SMART_ROOM_FACES_DIR':str(Path(self.temp.name)/'faces'),
                                   'SMART_ROOM_ADMIN_TOKEN':'test-admin','SMART_ROOM_CAMERA_TOKEN':'test-camera',
                                   'SMART_ROOM_TEACHER_PASSWORD':'test-password'}), \
             patch('database.attendance_db.AttendanceDB',return_value=self.db), \
             patch('vision.face_recognizer.FaceRecognitionEngine'),patch('vision.head_pose.HeadPoseEstimator'):
            spec.loader.exec_module(self.server)
        self.staff=[(b'authorization',b'Basic '+base64.b64encode(b'teacher:test-password'))]
        self.camera=[(b'authorization',b'Bearer test-camera')]
        self.sid=self.server.active_session['id']
        self.cid=self.server.active_session['class_id']

    def request(self,method,path,body=None,auth=None):
        return asyncio.run(asgi_request(self.server.app,method,path,body,auth or []))

    def add_student(self,name='S1'):
        self.db.upsert_student(name,'Tên '+name,self.server.active_session['class_name'])
        self.db.add_class_member(self.cid,name,self.sid)

    def test_mutations_and_exports_require_staff(self):
        for method,path,body in [('POST','/api/classes',{'name':'B'}),
            ('POST',f'/api/classes/{self.cid}/members',{'student_id':'S1'}),
            ('DELETE',f'/api/classes/{self.cid}/members/S1',None),
            ('PUT',f'/api/sessions/{self.sid}/absence/S1',{'excused':True,'reason':'ốm'}),
            ('GET',f'/api/sessions/{self.sid}/export',None),('DELETE','/api/students/S1',None),
            ('POST','/api/session/close',None)]:
            with self.subTest(path=path): self.assertEqual(self.request(method,path,body)[0],401)

    def test_camera_requires_camera_role_not_staff(self):
        self.assertEqual(self.request('GET','/api/camera/state')[0],401)
        self.assertEqual(self.request('GET','/api/camera/state',auth=self.staff)[0],401)
        self.assertEqual(self.request('GET','/api/camera/state',auth=self.camera)[0],200)

    def test_multiclass_api_and_current_roster_explicit_add(self):
        self.add_student()
        status,result=self.request('POST','/api/classes',{'name':'B'},self.staff)
        self.assertEqual(status,200); other=result['class_id']
        self.assertEqual(self.request('POST',f'/api/classes/{other}/members',{'student_id':'S1'},self.staff)[0],200)
        status,result=self.request('POST','/api/session/open',{'class_name':'B','room':'P101'},self.staff)
        self.assertEqual(status,200); new=result['session']['id']
        self.assertTrue(self.db.is_session_member(new,'S1')); self.assertTrue(self.db.is_session_member(self.sid,'S1'))
        self.assertEqual(self.db.get_session(new)['room'],'P101')

    def test_closed_or_old_qr_denied_and_close_idempotent(self):
        self.add_student(); token=self.server._make_qr_token(self.sid)
        body=dict(session_id=self.sid,token=token,student_id='S1')
        self.assertEqual(self.request('POST','/api/checkin/preflight',body)[0],200)
        self.request('POST','/api/session/close',auth=self.staff)
        self.assertFalse(self.request('POST','/api/checkin/preflight',body)[1]['ok'])
        self.assertTrue(self.request('POST','/api/session/close',auth=self.staff)[1]['already_closed'])
        self.request('POST','/api/session/open',{'class_name':'B'},self.staff)
        self.assertFalse(self.request('POST','/api/checkin/preflight',body)[1]['ok'])

    def test_lateness_uses_persisted_start_on_restart(self):
        from datetime import datetime
        self.add_student(); started=time.time()-17*60
        text=datetime.fromtimestamp(started).strftime('%Y-%m-%d %H:%M:%S')
        with self.db._connect() as conn: conn.execute('UPDATE sessions SET started_at=? WHERE id=?',(text,self.sid))
        restored=AttendanceDB(self.db.db_path).get_latest_open_session()
        self.server.active_session['started_ts']=self.server._session_started_ts(restored['started_at'])
        body=dict(session_id=self.sid,student_id='S1',similarity=.8)
        status,result=self.request('POST','/api/camera/checkin',body,self.camera)
        self.assertEqual(status,200); self.assertEqual(result['status'],'Di muon')
        self.assertTrue(self.request('POST','/api/camera/checkin',body,self.camera)[1]['already_checked_in'])

    def test_wrong_class_and_closed_camera_rejected(self):
        self.db.upsert_student('S','Tên','Other')
        body=dict(session_id=self.sid,student_id='S',similarity=.8)
        self.assertEqual(self.request('POST','/api/camera/checkin',body,self.camera)[1]['code'],'WRONG_CLASS')
        self.request('POST','/api/session/close',auth=self.staff)
        self.assertEqual(self.request('POST','/api/camera/checkin',body,self.camera)[0],409)
        self.assertFalse(self.request('GET','/api/camera/state',auth=self.camera)[1]['session']['is_open'])

    def test_absence_dashboard_and_csv_have_full_roster(self):
        self.add_student(); self.request('POST','/api/session/close',auth=self.staff)
        self.assertEqual(self.request('PUT',f'/api/sessions/{self.sid}/absence/S1',{'excused':True,'reason':'Khám bệnh'},self.staff)[0],200)
        dashboard=self.request('GET','/api/dashboard',auth=self.staff)[1]
        self.assertEqual(dashboard['attendance'][0]['status'],'Co phep')
        self.assertEqual(dashboard['checked_in_count'],0)
        with patch.object(self.db,'export_session_csv',wraps=lambda *args,**kw: AttendanceDB.export_session_csv(self.db,*args,output_dir=Path(self.temp.name),**kw)):
            status,csv=self.request('GET',f'/api/sessions/{self.sid}/export',auth=self.staff)
        self.assertEqual(status,200); self.assertIn('Có phép',csv.decode('utf-8-sig'))

    def event(self):
        from datetime import datetime
        self.add_student(); now=time.time()
        with self.db._connect() as conn:
            conn.execute('UPDATE sessions SET started_at=? WHERE id=?',(datetime.fromtimestamp(now-60).strftime('%Y-%m-%d %H:%M:%S'),self.sid))
        return dict(session_id=self.sid,student_id='S1',event_id='episode-test-1',track_id=1,
                    event_type='CÚI ĐẦU',duration_sec=5,started_at=now-10,ended_at=now-5,end_reason='returned')

    def test_event_retry_aggregates_once_even_when_finalized_after_close(self):
        event=self.event(); self.request('POST','/api/session/close',auth=self.staff)
        for _ in range(2): self.assertEqual(self.request('POST','/api/camera/event',event,self.camera)[0],200)
        row=self.db.get_session_roster(self.sid)[0]
        self.assertEqual(row['inattentive_events'],1); self.assertEqual(row['inattentive_seconds'],5)

    def test_invalid_episode_unknown_id_and_old_observation_rejected(self):
        event=self.event(); event['duration_sec']=999
        self.assertEqual(self.request('POST','/api/camera/event',event,self.camera)[0],409)
        event['duration_sec']=5; event['student_id']='Unknown'
        self.assertEqual(self.request('POST','/api/camera/event',event,self.camera)[0],409)
        self.request('POST','/api/session/open',{'class_name':'B'},self.staff)
        self.assertEqual(self.request('POST','/api/camera/observation',{'session_id':self.sid},self.camera)[0],409)

    def test_delete_failure_retry_preserves_db_until_files_removed(self):
        self.add_student(); root=self.server.FACES_PREVIEW_DIR
        (root/'S1.jpg').write_bytes(b'fake-image')
        with patch.object(self.server,'delete_profile_files',side_effect=PermissionError('locked')):
            self.assertEqual(self.request('DELETE','/api/students/S1',auth=self.staff)[0],409)
        self.assertEqual(self.db.get_student('S1')['profile_status'],'active')
        self.assertEqual(self.request('DELETE','/api/students/S1',auth=self.staff)[0],200)
        self.assertFalse((root/'S1.jpg').exists())
        self.assertEqual(self.db.get_student('S1')['profile_status'],'deleted')

    def test_manual_approval_of_closed_session_is_rejected(self):
        self.add_student(); rid=self.db.create_manual_request(self.sid,'S1','Camera lỗi')
        self.request('POST','/api/session/close',auth=self.staff)
        self.assertEqual(self.request('POST',f'/api/manual-request/{rid}/resolve',{'approve':True},self.staff)[0],404)
        self.assertFalse(self.db.has_checked_in(self.sid,'S1'))

    def test_blank_class_does_not_close_current_session(self):
        self.assertEqual(self.request('POST','/api/session/open',{'class_name':'   '},self.staff)[0],400)
        self.assertIsNone(self.db.get_session(self.sid)['ended_at'])

    def test_auto_face_checkin_with_mocked_vision_uses_session_membership(self):
        import cv2
        import numpy as np
        self.add_student(); self.db.add_embedding('S1',np.ones(128))
        image=np.full((480,480,3),128,np.uint8)
        encoded=base64.b64encode(cv2.imencode('.jpg',image)[1]).decode()
        self.server.face_engine.detect_faces.return_value=[dict(box=(10,10,200,200),raw=np.zeros(15))]
        self.server.face_engine.align_and_extract.return_value=(image,np.ones(128))
        self.server.face_engine.match_embedding.return_value=('S1','Tên S1',.8)
        self.server.pose_estimator.process.return_value=[dict(ear=.3,yaw=0)]
        body=dict(session_id=self.sid,token=self.server._make_qr_token(self.sid),student_id='',frames=[encoded]*6)
        with patch.object(self.server,'detect_phone_screen_bezel',return_value=(False,'')), \
             patch.object(self.server.preprocessor,'compute_sharpness',return_value=50), \
             patch.object(self.server,'verify_checkin_liveness',return_value=(True,dict(ear_delta=.1,head_turn_ok=True))):
            status,result=self.request('POST','/api/checkin/verify',body)
        self.assertEqual(status,200); self.assertTrue(result['ok'])
        self.assertTrue(self.db.has_checked_in(self.sid,'S1'))

    def test_rename_does_not_overwrite_orphan_local_image(self):
        self.add_student(); root=self.server.FACES_PREVIEW_DIR
        (root/'S1.jpg').write_bytes(b'old'); (root/'NEW.jpg').write_bytes(b'keep')
        status,_=self.request('PUT','/api/students/S1',dict(student_id='NEW',full_name='Tên mới'),self.staff)
        self.assertEqual(status,409)
        self.assertIsNotNone(self.db.get_student('S1'))
        self.assertEqual((root/'NEW.jpg').read_bytes(),b'keep')
