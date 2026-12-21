"""Head-direction episodes. Pure state machine: no camera or model dependency."""
import math
import uuid

from config import (HEAD_TURN_THRESHOLD_DEGREES, HEAD_DOWN_THRESHOLD_DEGREES,
                    HEAD_UP_THRESHOLD_DEGREES, INATTENTIVE_AFTER_SECONDS,
                    WARNING_AFTER_SECONDS, TRACK_MAX_MISSING_SECONDS)


class EpisodeMonitor:
    def __init__(self):
        self.states = {}
        self.completed = []
        self.cooldown = {}

    @staticmethod
    def classify_pose(yaw, pitch):
        try:
            finite = all(math.isfinite(v) for v in (yaw,pitch))
        except (TypeError,ValueError):
            finite = False
        if not finite:
            return 'unknown', None
        if abs(yaw) > HEAD_TURN_THRESHOLD_DEGREES:
            return 'distracted', 'QUAY NGANG'
        if pitch < HEAD_DOWN_THRESHOLD_DEGREES:
            return 'distracted', 'CÚI ĐẦU'
        if pitch > HEAD_UP_THRESHOLD_DEGREES:
            return 'distracted', 'NGẨNG CAO'
        return 'facing', None

    def _finish(self, tid, end_reason, now, discard=False):
        st = self.states.pop(tid, None)
        if st and st['duration'] >= INATTENTIVE_AFTER_SECONDS and st['sid'] and not discard:
            self.completed.append({'event_id': uuid.uuid4().hex, 'student_id': st['sid'],
                'track_id': tid, 'event_type': st['reason'], 'duration_sec': round(st['duration'],3),
                'started_mono': st['start'], 'ended_mono': st['last_observed'], 'end_reason': end_reason})
        if st:
            self.cooldown[tid] = now + 2.0

    def reset(self, now=None, reason='reset'):
        for tid in list(self.states):
            self._finish(tid, reason, now if now is not None else self.states[tid]['last_seen'])
        self.cooldown.clear()

    def drain(self):
        events,self.completed = self.completed,[]
        return events

    def update_matched(self, tracks, matched, now):
        summary = dict(facing=0,distracted=0,unknown=0,alerts=0)
        result = {}
        visible = {t['id'] for t in tracks}
        for tid in list(self.states):
            if tid not in visible and now-self.states[tid]['last_seen'] > TRACK_MAX_MISSING_SECONDS:
                self._finish(tid,'track_lost',now)
        for tr in tracks:
            tid=tr['id']
            ref=tr.get('ref',tr)
            sid=ref.get('student_id') if ref.get('identity_confirmed') else None
            st=self.states.get(tid)
            # An identity conflict invalidates attribution; do not finalize under a name.
            if st and st['sid'] != sid:
                self._finish(tid,'identity_changed',now,discard=True)
                st=None
            pose=matched.get(tid) if tr.get('detected',True) else None
            if pose and self.classify_pose(pose.get('yaw'),pose.get('pitch'))[0]=='unknown':
                pose=None
            status,reason=self.classify_pose(pose['yaw'],pose['pitch']) if pose else ('unknown',None)
            if st:
                st['last_seen']=now
                # Angular hysteresis stops noise near the entry threshold.
                if pose and status=='facing':
                    held=(st['reason']=='QUAY NGANG' and abs(pose['yaw'])>HEAD_TURN_THRESHOLD_DEGREES-6
                          or st['reason']=='CÚI ĐẦU' and pose['pitch']<HEAD_DOWN_THRESHOLD_DEGREES+6
                          or st['reason']=='NGẨNG CAO' and pose['pitch']>HEAD_UP_THRESHOLD_DEGREES-6)
                    if held:
                        status,reason='distracted',st['reason']
                if status=='unknown':
                    st['previous_valid']=False
                    if now-st['last_observed']>1.0:
                        self._finish(tid,'pose_lost',now)
                        st=None
                elif status=='facing':
                    st['previous_valid']=False
                    if st['neutral_since'] is None:
                        st['neutral_since']=now
                    if now-st['neutral_since']>=.75:
                        self._finish(tid,'returned',now)
                        st=None
                elif reason != st['reason']:
                    self._finish(tid,'direction_changed',now)
                    st=None
                else:
                    dt=now-st['last_observed']
                    if st['previous_valid'] and 0 <= dt <= .5:
                        st['duration']+=dt
                    st.update(last_observed=now,previous_valid=True,neutral_since=None)
            if not st and sid and status=='distracted' and now>=self.cooldown.get(tid,0):
                st=dict(sid=sid,reason=reason,start=now,last_seen=now,last_observed=now,
                        duration=0.,previous_valid=True,neutral_since=None)
                self.states[tid]=st
            duration=st['duration'] if st and status=='distracted' else 0.
            level=('prolonged_direction' if duration>=INATTENTIVE_AFTER_SECONDS else
                   'warning' if duration>=WARNING_AFTER_SECONDS else None)
            summary[status]+=1
            summary['alerts']+=int(level is not None)
            result[tid]=dict(status=status,reason=reason,alert_level=level,
                alert_text=reason or ('KHÔNG ĐỦ DỮ LIỆU' if status=='unknown' else 'HƯỚNG CAMERA'),
                yaw=pose['yaw'] if pose else None,pitch=pose['pitch'] if pose else None,
                new_inattentive_event=False,observed_duration_sec=duration,delta_inattentive_sec=0.)
        self.cooldown={tid:t for tid,t in self.cooldown.items() if tid in visible or t>now}
        return result,summary
