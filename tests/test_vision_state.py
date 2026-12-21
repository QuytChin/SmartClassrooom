import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock,patch

import numpy as np
from vision.tracker import IdentityResolver,PersonTracker,update_identity
from vision.episodes import EpisodeMonitor
from vision.camera_connection import CameraReadMonitor,reconnect_due
from vision.profile_files import delete_profile_files,profile_paths
from vision.head_pose import match_poses_one_to_one
import orientation


def track(tid,sid='S',box=None):
    ref=dict(id=tid,student_id=None,full_name='Unknown',last_seen=0,box=box or (tid*100,0,tid*100+60,60))
    for i in range(4): update_identity(ref,sid,sid,.8,4,i*.1,40)
    ref['identity_locked']=True
    return dict(id=tid,ref=ref,box=ref['box'],detected=True)


class IdentityTests(unittest.TestCase):
    def test_two_tracks_same_identity_are_both_unconfirmed(self):
        a,b=track(1),track(2); resolver=IdentityResolver()
        self.assertEqual(resolver.resolve([a,b],.4),{})
        self.assertTrue(a['ref']['identity_conflict']); self.assertTrue(b['ref']['identity_conflict'])

    def test_single_frame_high_score_cannot_steal_identity(self):
        a,b=track(1),track(2,'X'); b['ref'].update(student_id=None,identity_locked=False,identity_evidence=[])
        update_identity(b['ref'],'S','S',.99,4,.4,99)
        self.assertEqual(IdentityResolver().resolve([a,b],.4),{'S':1})

    def test_crossing_suppresses_then_recovers_after_quiet_interval(self):
        a,b=track(1),track(2,'X',box=(110,0,170,60)); r=IdentityResolver()
        self.assertEqual(r.resolve([a,b],.4),{})
        b['box']=(300,0,360,60)
        a['ref']['last_seen']=b['ref']['last_seen']=.5
        self.assertEqual(r.resolve([a,b],.5),{})
        a['ref']['last_seen']=b['ref']['last_seen']=1.2
        self.assertEqual(r.resolve([a,b],1.2),{'S':1,'X':2})

    def test_expired_track_cannot_own_name(self):
        old,new=track(1),track(2)
        new['ref']['last_seen']=2
        self.assertEqual(IdentityResolver().resolve([old,new],2),{'S':2})

    def test_name_survives_missing_matches_without_repeated_blink(self):
        a=track(1); a['ref']['last_seen']=1
        update_identity(a['ref'],None,'Unknown',0,4,1,40)
        self.assertEqual(IdentityResolver().resolve([a],1),{'S':1})

    def test_low_quality_evidence_does_not_confirm(self):
        a=track(1); a['ref'].update(student_id=None,identity_locked=False,identity_evidence=[])
        for i in range(5): update_identity(a['ref'],'S','S',.99,4,i*.1,0)
        self.assertIsNone(a['ref']['student_id'])

    def test_tracker_expiry_and_reset(self):
        tracker=PersonTracker(); tracker.update([dict(box=(0,0,30,30),score=.9)],0)
        self.assertEqual(tracker.update([],2),[])
        tracker.reset(); self.assertEqual(tracker.next_id,1)


class EpisodeTests(unittest.TestCase):
    def setUp(self):
        self.monitor=EpisodeMonitor(); self.tr=track(1); self.tr['ref']['identity_confirmed']=True

    def feed(self,t,yaw=40,pitch=0,missing=False):
        return self.monitor.update_matched([self.tr],{} if missing else {1:dict(yaw=yaw,pitch=pitch,ear=.1)},t)

    def sustained(self,start=0,seconds=6):
        for t in np.arange(start,start+seconds+.01,.1): self.feed(float(t))

    def test_long_direction_is_one_completed_episode_with_real_duration(self):
        self.sustained(seconds=10)
        self.assertEqual(self.monitor.drain(),[])
        for t in np.arange(10.1,11.1,.1): self.feed(float(t),yaw=0)
        events=self.monitor.drain(); self.assertEqual(len(events),1)
        self.assertAlmostEqual(events[0]['duration_sec'],10,places=2)
        self.assertEqual(self.monitor.drain(),[])

    def test_short_pose_gap_pauses_not_resets_or_counts_unknown(self):
        self.sustained(seconds=3)
        before=self.monitor.states[1]['duration']
        self.feed(3.1,missing=True); self.feed(3.2,missing=True); self.feed(3.3)
        self.assertAlmostEqual(self.monitor.states[1]['duration'],before)
        self.feed(3.4); self.assertAlmostEqual(self.monitor.states[1]['duration'],before+.1)

    def test_long_unknown_closes_at_last_observation(self):
        self.sustained(seconds=5); self.feed(6.1,missing=True)
        event=self.monitor.drain()[0]
        self.assertEqual(event['end_reason'],'pose_lost')
        self.assertAlmostEqual(event['duration_sec'],5)

    def test_conflict_discards_named_episode(self):
        self.sustained(); self.tr['ref']['identity_confirmed']=False
        self.feed(6.1); self.monitor.reset()
        self.assertEqual(self.monitor.drain(),[])

    def test_unknown_identity_never_creates_student_violation(self):
        self.tr['ref']['identity_confirmed']=False
        self.sustained(seconds=10); self.monitor.reset()
        self.assertEqual(self.monitor.drain(),[])

    def test_downward_is_descriptive_not_sleep_or_attention(self):
        self.assertEqual(self.monitor.classify_pose(0,-30),('distracted','CÚI ĐẦU'))
        for i in range(40): self.feed(i*.1,yaw=0)
        self.monitor.reset(); self.assertEqual(self.monitor.drain(),[])

    def test_angle_hysteresis_and_cooldown(self):
        self.sustained(seconds=5); self.feed(5.1,yaw=26)
        self.assertEqual(self.monitor.states[1]['reason'],'QUAY NGANG')
        for t in np.arange(5.2,6.3,.1): self.feed(float(t),yaw=0)
        self.assertEqual(len(self.monitor.drain()),1)
        self.feed(6.4); self.assertNotIn(1,self.monitor.states)

    def test_reset_and_track_loss_finalize_once(self):
        self.sustained(); self.monitor.reset(6.1,'session_changed'); self.monitor.reset(6.2)
        self.assertEqual(len(self.monitor.drain()),1)
        self.sustained(start=10); self.monitor.update_matched([],{},18)
        self.assertEqual(self.monitor.drain()[0]['end_reason'],'track_lost')

    def test_invalid_pose_is_unknown_not_bad_behavior(self):
        for value in (None,float('nan'),float('inf')):
            result,summary=self.monitor.update_matched([self.tr],{1:dict(yaw=value,pitch=0)},0)
            self.assertEqual(result[1]['status'],'unknown')
            self.assertEqual(summary['distracted'],0)


class CameraAndPoseTests(unittest.TestCase):
    def test_short_drops_and_reconnect_policy(self):
        m=CameraReadMonitor(3)
        self.assertEqual([m.observe(False) for _ in range(3)],[True,True,False])
        self.assertTrue(m.observe(True)); self.assertEqual(m.consecutive_failures,0)
        self.assertFalse(reconnect_due(1,0,2)); self.assertTrue(reconnect_due(2,0,2))

    def test_sample_uses_mock_capture_and_releases_without_codec_or_artifacts(self):
        capture=Mock(); capture.isOpened.return_value=True
        capture.read.side_effect=[(True,np.zeros((32,48,3),np.uint8)) for _ in range(11)]+[(False,None)]
        with patch('orientation.cv2.VideoCapture',return_value=capture):
            axes,size=orientation.sample('synthetic-video',lambda rgb:[((0,0,10,10),np.array([0,0,1]))])
        self.assertEqual(size,(48,32)); self.assertEqual(len(axes),3); capture.release.assert_called_once()

    def test_unopenable_capture_released_with_explicit_error(self):
        capture=Mock(); capture.isOpened.return_value=False
        with patch('orientation.cv2.VideoCapture',return_value=capture),self.assertRaises(ValueError):
            orientation.sample('missing',lambda rgb:[])
        capture.release.assert_called_once()

    def test_pose_one_to_one_and_unknown_labels(self):
        tracks=[dict(id=1,box=(0,0,30,30)),dict(id=2,box=(10,0,40,30))]
        self.assertEqual(len(match_poses_one_to_one(tracks,[dict(center=(20,15))])),1)
        predictions=orientation.classify_heads([((0,0,50,50),.8)],[],None)
        self.assertEqual(predictions[0]['pose_label'],'unknown')


class ProfileFileTests(unittest.TestCase):
    def test_delete_preview_and_pose_directory_retry(self):
        with TemporaryDirectory() as temp:
            preview,directory=profile_paths(temp,'S1'); directory.mkdir()
            preview.write_bytes(b'preview'); (directory/'pose_1.jpg').write_bytes(b'pose')
            delete_profile_files(temp,'S1'); delete_profile_files(temp,'S1')
            self.assertFalse(directory.exists()); self.assertFalse(preview.exists())

    def test_invalid_id_and_unexpected_local_artifact_preserved(self):
        with TemporaryDirectory() as temp:
            with self.assertRaises(ValueError): delete_profile_files(temp,'../')
            directory=Path(temp)/'S'; directory.mkdir(); artifact=directory/'personal.txt'; artifact.write_text('keep')
            with self.assertRaises(OSError): delete_profile_files(temp,'S')
            self.assertEqual(artifact.read_text(),'keep')
