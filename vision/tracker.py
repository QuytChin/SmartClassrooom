"""Module theo dõi đa khuôn mặt (PersonTracker) kèm lưu danh tính theo track
và lọc trung vị theo thời gian (TemporalCountFilter) chống nhấp nháy số đếm.
"""

from collections import deque
import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import (
    BOX_SMOOTHING_ALPHA,
    COUNT_GRACE_SECONDS,
    COUNT_MEDIAN_WINDOW,
    MIN_TRACK_HITS,
    TRACK_MAX_MISSING_SECONDS,
)


def update_identity(track, student_id, full_name, similarity, required_hits, now=None, quality=30.0):
    """Keep a verified identity through missing matches, revoke on repeated conflict."""
    now = time.monotonic() if now is None else now
    if not math.isfinite(similarity) or not math.isfinite(quality) or quality < 10:
        student_id = None
    evidence = track.setdefault('identity_evidence', deque(maxlen=24))
    if student_id is not None:
        evidence.append((student_id, now, similarity, quality))
        track['identity_seen_at'] = now
    if track.get("identity_locked"):
        if student_id is None or student_id == track["student_id"]:
            track["identity_conflicts"] = 0
            if student_id is not None:
                track["similarity"] = similarity
            return
        if track.get("conflict_id") == student_id:
            track["identity_conflicts"] = track.get("identity_conflicts", 0) + 1
        else:
            track["conflict_id"] = student_id
            track["identity_conflicts"] = 1
        if track["identity_conflicts"] < 3:
            return
        track.update(identity_locked=False, student_id=None, full_name="Unknown",
                     candidate_id=None, candidate_streak=0)
    if student_id is None:
        track["candidate_streak"] = 0
        return
    track["candidate_streak"] = track.get("candidate_streak", 0) + 1 if track.get("candidate_id") == student_id else 1
    track["candidate_id"] = student_id
    track["similarity"] = similarity
    if track["candidate_streak"] >= required_hits:
        track.update(student_id=student_id, full_name=full_name)


class IdentityResolver:
    """Conservative global ownership; ambiguous contenders never produce named events.

    A current owner cannot be displaced by a single high-similarity sample.
    Sustained competing evidence or overlapping faces suspends both identities.
    After separation there is a quiet interval before a name becomes official.
    """
    def __init__(self, quiet_seconds=0.75):
        self.quiet_seconds = quiet_seconds
        self.owners = {}
        self.blocked_until = {}

    def reset(self):
        self.owners.clear()
        self.blocked_until.clear()

    def resolve(self, tracks, now):
        active = {t['id']: t for t in tracks
                  if now - t.get('ref', t).get('last_seen', now) <= TRACK_MAX_MISSING_SECONDS}
        self.blocked_until = {k:v for k,v in self.blocked_until.items() if k in active}
        claims = {}
        for tid, t in active.items():
            ref = t.get('ref', t)
            ref['identity_confirmed'] = False
            ref['identity_conflict'] = False
            sid = ref.get('student_id')
            recent = [e for e in ref.get('identity_evidence', ()) if now-e[1] <= 15 and e[0] == sid]
            if sid and len(recent) >= 3 and ref.get('identity_locked'):
                claims.setdefault(sid, []).append(tid)
        blocked = set()
        for tids in claims.values():
            if len(tids) > 1:
                blocked.update(tids)
        items = list(active.items())
        for i, (tid, t) in enumerate(items):
            for other_id, other in items[i+1:]:
                a,b=t['box'],other['box']
                inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
                area=min(max(1,(a[2]-a[0])*(a[3]-a[1])),max(1,(b[2]-b[0])*(b[3]-b[1])))
                if inter/area > .30:
                    blocked.update((tid,other_id))
        for tid in blocked:
            self.blocked_until[tid] = now+self.quiet_seconds
        self.owners.clear()
        for sid,tids in claims.items():
            for tid in tids:
                ref=active[tid].get('ref',active[tid])
                conflict=tid in blocked or now < self.blocked_until.get(tid,0)
                ref['identity_conflict']=conflict
                if not conflict and len(tids)==1:
                    ref['identity_confirmed']=True
                    self.owners[sid]=tid
        return dict(self.owners)


class PersonTracker:
    """Theo dõi khuôn mặt qua nhiều frame bằng IoU + khoảng cách tâm + dự đoán vận tốc.

    Khắc phục SR-06: giữ track đã xác nhận trong cửa sổ grace ngắn khi miss 1-2 frame
    và gắn kết quả nhận diện (student_id, full_name) vào track để giảm tải CPU.
    """

    def __init__(self):
        self.tracks: Dict[int, dict] = {}
        self.next_id = 1

    def reset(self) -> None:
        self.tracks.clear()
        self.next_id = 1

    @staticmethod
    def _center(box: Tuple[float, float, float, float]) -> Tuple[float, float]:
        return (box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5

    @staticmethod
    def _predicted_box(track: dict, now: float) -> Tuple[float, float, float, float]:
        x1, y1, x2, y2 = track["box"]
        w, h = x2 - x1, y2 - y1
        elapsed = max(0.0, now - track["last_seen"])
        max_shift = max(w, h) * 1.5
        dx = max(-max_shift, min(max_shift, track["velocity"][0] * elapsed))
        dy = max(-max_shift, min(max_shift, track["velocity"][1] * elapsed))
        return x1 + dx, y1 + dy, x2 + dx, y2 + dy

    @staticmethod
    def _match_quality(first, second) -> Optional[float]:
        ix1 = max(first[0], second[0])
        iy1 = max(first[1], second[1])
        ix2 = min(first[2], second[2])
        iy2 = min(first[3], second[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        area1 = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
        area2 = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
        iou = inter / max(area1 + area2 - inter, 1.0)

        c1 = PersonTracker._center(first)
        c2 = PersonTracker._center(second)
        ref = max(
            ((first[2] - first[0]) ** 2 + (first[3] - first[1]) ** 2) ** 0.5,
            ((second[2] - second[0]) ** 2 + (second[3] - second[1]) ** 2) ** 0.5,
            1.0,
        )
        dist = (((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2) ** 0.5) / ref
        if iou < 0.05 and dist > 0.75:
            return None
        return iou + max(0.0, 0.75 - dist) * 0.3

    def _update_track(self, track: dict, det: dict, now: float) -> None:
        box = det["box"]
        elapsed = max(now - track["last_seen"], 0.001)
        old_c = self._center(track["box"])
        new_c = self._center(box)
        max_speed = max(box[2] - box[0], box[3] - box[1]) * 2.5
        vx = max(-max_speed, min(max_speed, (new_c[0] - old_c[0]) / elapsed))
        vy = max(-max_speed, min(max_speed, (new_c[1] - old_c[1]) / elapsed))
        track["velocity"] = (
            0.65 * track["velocity"][0] + 0.35 * vx,
            0.65 * track["velocity"][1] + 0.35 * vy,
        )
        track["box"] = tuple(
            (1.0 - BOX_SMOOTHING_ALPHA) * track["box"][i] + BOX_SMOOTHING_ALPHA * box[i]
            for i in range(4)
        )
        track["score"] = det["score"]
        track["raw"] = det.get("raw")
        track["last_seen"] = now
        track["hits"] += 1

    def update(self, detections: List[dict], now: float) -> List[dict]:
        candidates = []
        for tid, tr in self.tracks.items():
            if now - tr["last_seen"] > TRACK_MAX_MISSING_SECONDS:
                continue
            pred = self._predicted_box(tr, now)
            for d_idx, det in enumerate(detections):
                q = self._match_quality(pred, det["box"])
                if q is not None:
                    candidates.append((q, tid, d_idx))
        candidates.sort(reverse=True)

        assigned_tracks = set()
        assigned_dets = set()
        for _, tid, d_idx in candidates:
            if tid in assigned_tracks or d_idx in assigned_dets:
                continue
            self._update_track(self.tracks[tid], detections[d_idx], now)
            assigned_tracks.add(tid)
            assigned_dets.add(d_idx)

        for d_idx, det in enumerate(detections):
            if d_idx in assigned_dets:
                continue
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = {
                "id": tid,
                "box": tuple(float(v) for v in det["box"]),
                "score": det["score"],
                "raw": det.get("raw"),
                "last_seen": now,
                "hits": 1,
                "velocity": (0.0, 0.0),
                # Trạng thái nhận diện & điểm danh gắn vào track
                "student_id": None,
                "full_name": "Unknown",
                "similarity": 0.0,
                "candidate_id": None,
                "candidate_streak": 0,
                "mismatch_streak": 0,
                "last_recog_frame": -999,
            }
            assigned_tracks.add(tid)

        for tid in list(self.tracks.keys()):
            if tid not in assigned_tracks and now - self.tracks[tid]["last_seen"] > TRACK_MAX_MISSING_SECONDS:
                del self.tracks[tid]

        output = []
        for tid, tr in self.tracks.items():
            detected = tid in assigned_tracks
            missing_sec = 0.0 if detected else max(0.0, now - tr["last_seen"])
            confirmed = tr["hits"] >= MIN_TRACK_HITS and missing_sec <= COUNT_GRACE_SECONDS
            output.append(
                {
                    "id": tid,
                    "box": tr["box"] if detected else self._predicted_box(tr, now),
                    "score": tr["score"],
                    "raw": tr["raw"] if detected else None,
                    "detected": detected,
                    "confirmed": confirmed,
                    "hits": tr["hits"],
                    "student_id": tr["student_id"],
                    "full_name": tr["full_name"],
                    "similarity": tr["similarity"],
                    "ref": tr,  # tham chiếu trực tiếp để cập nhật kết quả nhận diện
                }
            )
        return output


class TemporalCountFilter:
    """Lọc trung vị trượt theo thời gian (không reset khi chỉ miss 1 frame)."""

    def __init__(self, maxlen: int = COUNT_MEDIAN_WINDOW):
        self.counts = deque(maxlen=maxlen)

    def update(self, count: int) -> int:
        self.counts.append(int(count))
        return int(np.median(self.counts))

    def reset(self) -> None:
        self.counts.clear()
