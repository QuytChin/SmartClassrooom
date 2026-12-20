import unittest
import numpy as np
from vision.preview import compose_preview


class PreviewTests(unittest.TestCase):
    def test_unannotated_pixels_keep_source_details(self):
        source = np.arange(24 * 24 * 3, dtype=np.uint8).reshape(24, 24, 3)
        base = np.zeros((12, 12, 3), np.uint8)
        np.testing.assert_array_equal(compose_preview(source, base, base), source)

    def test_overlay_keeps_geometry_without_overwriting_rest(self):
        source = np.full((24, 24, 3), 70, np.uint8)
        base = np.zeros((12, 12, 3), np.uint8)
        marked = base.copy()
        marked[2:4, 2:4] = 255
        output = compose_preview(source, base, marked)
        self.assertEqual(output.shape, source.shape)
        self.assertTrue(np.all(output[0:4] == 70))
        self.assertTrue(np.any(output[4:8, 4:8] != 70))


if __name__ == "__main__":
    unittest.main()
