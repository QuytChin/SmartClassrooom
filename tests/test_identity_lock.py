import unittest
from vision.tracker import update_identity, PersonTracker


class IdentityLockTests(unittest.TestCase):
    def test_locked_name_survives_unknown_and_single_conflict(self):
        track = dict(identity_locked=True, student_id="A", full_name="Alice", similarity=.9)
        update_identity(track, None, "Unknown", .1, 4)
        self.assertEqual(track["student_id"], "A")
        update_identity(track, "B", "Bob", .8, 4)
        self.assertEqual(track["student_id"], "A")
        self.assertTrue(track["identity_locked"])

    def test_repeated_same_other_person_revokes_lock(self):
        track = dict(identity_locked=True, student_id="A", full_name="Alice", similarity=.9)
        for _ in range(3):
            update_identity(track, "B", "Bob", .8, 4)
        self.assertFalse(track["identity_locked"])
        self.assertIsNone(track["student_id"])

    def test_new_track_does_not_inherit_lock(self):
        tracker = PersonTracker()
        det = {"box": (0, 0, 100, 100), "score": .9}
        tracker.update([det], 0)
        tracker.tracks[1].update(identity_locked=True, student_id="A")
        tracks = tracker.update([det], 5)
        self.assertIsNone(tracks[0]["student_id"])
        self.assertFalse(tracks[0]["ref"].get("identity_locked", False))
