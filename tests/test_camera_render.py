"""Exercise the actual overlay statements without loading cameras or models."""
import ast
import itertools
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock


class CameraRenderTests(unittest.TestCase):
    def test_overlay_always_has_color_and_hides_unverified_name(self):
        tree = ast.parse(Path("smart_room.py").read_text(encoding="utf-8"))
        loop = next(n for n in ast.walk(tree)
                    if isinstance(n, ast.For) and isinstance(n.target, ast.Name)
                    and n.target.id == "tr" and isinstance(n.iter, ast.Name)
                    and n.iter.id == "active_tracks")
        start = next(i for i, n in enumerate(loop.body)
                     if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Tuple))
        # Stop before the two draw_text calls; include cv2.rectangle and label logic.
        end = next(i for i in range(start, len(loop.body))
                   if isinstance(loop.body[i], ast.Expr)
                   and isinstance(loop.body[i].value, ast.Call)
                   and isinstance(loop.body[i].value.func, ast.Name)
                   and loop.body[i].value.func.id == "draw_text")
        code = compile(ast.Module(body=loop.body[start:end], type_ignores=[]), "overlay", "exec")
        for spoof, detected, trusted, sid, alert, status in itertools.product(
                (False, True), (False, True), (False, True), (None, "S1"),
                (None, "warning", "inattentive"), ("unknown", "facing", "distracted")):
            with self.subTest(spoof=spoof, detected=detected, trusted=trusted,
                              sid=sid, alert=alert, status=status):
                rectangle = Mock()
                ns = dict(tr={"id": 1, "box": (1, 2, 30, 40), "detected": detected, "raw": None},
                          att_info={"alert_level": alert, "status": status},
                          is_spoof=spoof, can_trust_id=trusted, sid_known=sid,
                          ref={"full_name": "PRIVATE_NAME", "similarity": .9},
                          live_info={}, checked_in_students={"S1": {}}, debug_mode=False,
                          cv2=SimpleNamespace(rectangle=rectangle), frame=object())
                exec(code, ns)
                rectangle.assert_called_once()
                self.assertEqual(len(ns["box_color"]), 3)
                if not trusted:
                    self.assertNotIn("PRIVATE_NAME", ns["line1"])
                    self.assertNotIn("[OK]", ns["line1"])


if __name__ == "__main__":
    unittest.main()
