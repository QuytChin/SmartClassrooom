import unittest

from demo_lop_hoc import map_mouse_to_frame


class DemoMouseMappingTests(unittest.TestCase):
    def test_window_relative_click_maps_to_frame_independent_of_screen_origin(self):
        # HighGUI mouse events are relative to the displayed image area. A window
        # placed away from the desktop origin must still hit its bottom-right button.
        self.assertEqual(
            map_mouse_to_frame(900, 650, 1000, 700, 1280, 720),
            (1152, 668),
        )

    def test_invalid_window_size_is_ignored(self):
        self.assertIsNone(map_mouse_to_frame(10, 10, 0, 700, 1280, 720))

    def test_coordinates_are_clamped_to_frame(self):
        self.assertEqual(map_mouse_to_frame(1000, 700, 1000, 700, 1280, 720), (1279, 719))


if __name__ == "__main__":
    unittest.main()
