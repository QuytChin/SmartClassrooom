"""Module theo dõi đa khuôn mặt (PersonTracker), tích lũy bằng chứng danh tính,
phân giải xung đột toàn cục (1 danh tính chỉ thuộc tối đa 1 track tại một thời điểm)
và lọc trung vị theo thời gian (TemporalCountFilter).
"""

from collections import deque
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from config import (
    ATTENDANCE_CONFIRM_FRAMES,
    BOX_SMOOTHING_ALPHA,
    COUNT_GRACE_SECONDS,
    COUNT_MEDIAN_WINDOW,
    MIN_TRACK_HITS,
    TRACK_MAX_MISSING_SECONDS,
)


def update_identity(
    track: dict,
    student_id: Optional[str],
    full_name: str,
    similarity: float,
    required_hits: int,
    now: float = 0.0,
    sharpness: float = 35.0,
) -> None:
    """Keep a verified identity through missing matches, revoke on repeated conflict."""
    quality_factor = max(0.4, min(1.2, float(sharpness) / 45.0))
    if track.get("identity_locked"):
        if student_id is None or student_id == track.get("student_id"):
            track["identity_conflicts"] = 0
            track["conflict_id"] = None
            if student_id is not None:
                sim = float(similarity)
                track["similarity"] = sim
                track["confirmed_hits"] = int(track.get("confirmed_hits", required_hits)) + 1
                track["evidence_score"] = float(track.get("evidence_score", sim * required_hits)) + sim * quality_factor
                track["last_match_t"] = float(now)
                track["last_sharpness"] = float(sharpness)
            return
        if track.get("conflict_id") == student_id:
            track["identity_conflicts"] = int(track.get("identity_conflicts", 0)) + 1
        else:
            track["conflict_id"] = student_id
            track["identity_conflicts"] = 1
        if track["identity_conflicts"] < 3:
            return
        track.update(
            identity_locked=False,
            owner_established=False,
            identity_conflicted=False,
            identity_state="unidentified",
            student_id=None,
            full_name="Unknown",
            candidate_id=None,
            candidate_name="Unknown",
            candidate_streak=0,
            confirmed_hits=0,
            evidence_score=0.0,
        )

    if student_id is None:
        track["candidate_streak"] = 0
        if not track.get("student_id"):
            track["identity_state"] = "unidentified"
        return

    sim = float(similarity)
    if track.get("candidate_id") == student_id:
        track["candidate_streak"] = int(track.get("candidate_streak", 0)) + 1
        track["candidate_evidence"] = float(track.get("candidate_evidence", 0.0)) + sim * quality_factor
    else:
        track["candidate_id"] = student_id
        track["candidate_name"] = full_name
        track["candidate_streak"] = 1
        track["candidate_evidence"] = sim * quality_factor

    track["similarity"] = sim
    track["last_match_t"] = float(now)
    track["last_sharpness"] = float(sharpness)
    track["identity_state"] = "candidate"

    if track["candidate_streak"] >= required_hits:
        track.update(
            student_id=student_id,
            full_name=full_name,
            identity_locked=True,
            identity_conflicted=False,
            identity_state="confirmed",
            confirmed_hits=max(int(track.get("confirmed_hits", 0)), int(track["candidate_streak"])),
            evidence_score=max(float(track.get("evidence_score", 0.0)), float(track["candidate_evidence"])),
        )


def _track_ownership_score(tr: dict, now: float) -> float:
    """Tính điểm bằng chứng sở hữu danh tính kết hợp tích lũy, độ mới, chất lượng và lịch sử track."""
    ref = tr["ref"]
    hits = max(1, int(ref.get("confirmed_hits") or ref.get("candidate_streak") or 1))
    cumulative_term = min(1.0, hits / 8.0) * 0.35

    last_match_t = float(ref.get("last_match_t", now))
    age = max(0.0, float(now) - last_match_t)
    recency_term = max(0.0, 1.0 - age / 5.0) * 0.22 + (0.08 if tr.get("detected", True) else 0.0)

    sim = max(0.0, min(1.0, float(ref.get("similarity", 0.0))))
    sharp = max(0.0, min(1.0, float(ref.get("last_sharpness", 35.0)) / 80.0))
    quality_term = sim * 0.20 + sharp * 0.07

    track_history = min(1.0, int(tr.get("hits", ref.get("hits", 1))) / 15.0) * 0.08
    tenure_bonus = 0.08 if ref.get("owner_established", False) else 0.0
    return cumulative_term + recency_term + quality_term + track_history + tenure_bonus


def _clear_track_claim(ref: dict, conflicted: bool) -> None:
    ref.update(
        student_id=None,
        full_name="Unknown",
        identity_locked=False,
        owner_established=False,
        identity_conflicted=conflicted,
        identity_state="conflicted" if conflicted else "unidentified",
        candidate_id=None if not conflicted else ref.get("candidate_id"),
        candidate_streak=0,
        confirmed_hits=0,
        evidence_score=0.0,
    )


def arbitrate_track_identities(
    active_tracks: List[dict],
    valid_gallery_ids: Optional[Set[str]] = None,
    now: float = 0.0,
    min_margin: float = 0.14,
) -> None:
    """Phân giải danh tính toàn cục trên mọi active_tracks trước khi render/ghi sự kiện.

    Đảm bảo:
    - Hồ sơ bị thu hồi/xóa khỏi gallery không còn được bất kỳ track nào giữ tên.
    - Mỗi student_id chỉ thuộc tối đa MỘT track được xác nhận tại cùng thời điểm.
    - Nếu 2 track tranh chấp mà chênh lệch bằng chứng tích lũy không đủ rõ (< min_margin),
      cả hai chuyển về trạng thái xung đột (tạm dừng gán tên & sự kiện hành vi) thay vì nhảy tên qua lại.
    """
    claimants_by_sid: Dict[str, List[dict]] = {}

    for tr in active_tracks:
        ref = tr["ref"]
        sid = ref.get("student_id")
        if sid is not None and valid_gallery_ids is not None and sid not in valid_gallery_ids:
            _clear_track_claim(ref, conflicted=False)
            sid = None

        if sid is not None:
            claimants_by_sid.setdefault(sid, []).append(tr)
        else:
            ref["identity_conflicted"] = False
            if not ref.get("candidate_id"):
                ref["identity_state"] = "unidentified"
            else:
                ref["identity_state"] = "candidate"

    for sid, group in claimants_by_sid.items():
        if len(group) == 1:
            winner = group[0]["ref"]
            winner["identity_locked"] = True
            winner["owner_established"] = True
            winner["identity_conflicted"] = False
            winner["identity_state"] = "confirmed"
            continue

        scored = sorted(
            ((_track_ownership_score(tr, now), -int(tr["id"]), tr) for tr in group),
            reverse=True,
        )
        best_score, _, best_tr = scored[0]
        second_score, _, _ = scored[1]
        best_hits = int(best_tr["ref"].get("confirmed_hits") or best_tr["ref"].get("candidate_streak") or 0)

        if (best_score - second_score) >= min_margin and best_hits >= ATTENDANCE_CONFIRM_FRAMES:
            winner_ref = best_tr["ref"]
            winner_ref["identity_locked"] = True
            winner_ref["owner_established"] = True
            winner_ref["identity_conflicted"] = False
            winner_ref["identity_state"] = "confirmed"
            for _, _, loser_tr in scored[1:]:
                _clear_track_claim(loser_tr["ref"], conflicted=True)
        else:
            # Hai track khó phân biệt (ví dụ vừa giao cắt sát nhau): thu hồi tạm và chờ tách rõ
            for _, _, tr in scored:
                _clear_track_claim(tr["ref"], conflicted=True)

    # Đồng bộ snapshot trên từng phần tử active_tracks để tầng vẽ/dashboard/event đọc nhất quán
    for tr in active_tracks:
        ref = tr["ref"]
        tr["student_id"] = ref.get("student_id")
        tr["full_name"] = ref.get("full_name", "Unknown")
        tr["similarity"] = float(ref.get("similarity", 0.0))
        tr["identity_state"] = ref.get("identity_state", "unidentified")
        tr["identity_conflicted"] = bool(ref.get("identity_conflicted", False))


class PersonTracker:
    """Theo dõi khuôn mặt qua nhiều frame bằng IoU + khoảng cách tâm + dự đoán vận tốc."""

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
        # Xóa ngay các track đã quá hạn trước khi ghép mới để không giữ quyền sở hữu tên cũ
        for tid in list(self.tracks.keys()):
            if now - self.tracks[tid]["last_seen"] > TRACK_MAX_MISSING_SECONDS:
                del self.tracks[tid]

        candidates = []
        for tid, tr in self.tracks.items():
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
                "student_id": None,
                "full_name": "Unknown",
                "similarity": 0.0,
                "identity_locked": False,
                "owner_established": False,
                "identity_conflicted": False,
                "identity_state": "unidentified",
                "candidate_id": None,
                "candidate_name": "Unknown",
                "candidate_streak": 0,
                "candidate_evidence": 0.0,
                "confirmed_hits": 0,
                "evidence_score": 0.0,
                "last_match_t": 0.0,
                "last_sharpness": 0.0,
                "identity_conflicts": 0,
                "conflict_id": None,
                "last_recog_frame": -999,
            }
            assigned_tracks.add(tid)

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
                    "identity_state": tr.get("identity_state", "unidentified"),
                    "identity_conflicted": bool(tr.get("identity_conflicted", False)),
                    "ref": tr,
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
