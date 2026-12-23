import unittest

import cv2
import numpy as np

from analysis.contact_motion import GLOBAL_FEATURES, PLAYER_FEATURES, extract_motion


def _inputs(n):
    gray = np.zeros((n, 144, 256), np.uint8)
    boxes = np.zeros((n, 3, 5), np.float32)
    boxes[:, 0] = [285, 225, 345, 375, .9]
    boxes[:, 1] = [670, 225, 730, 375, .9]
    tracks = np.tile([0, 1, -1], (n, 1))
    return gray, boxes, tracks


class ContactMotionTests(unittest.TestCase):
    def test_static_and_missing_tracks(self):
        for n in (0, 1, 2, 15):
            with self.subTest(ticks=n):
                gray, boxes, tracks = _inputs(n)
                gray[:] = 200
                for batch in (gray, boxes, tracks):
                    batch.flags.writeable = False
                scene, players = extract_motion(gray, boxes, tracks)
                self.assertEqual(scene.shape, (n, len(GLOBAL_FEATURES)))
                self.assertEqual(players.shape, (n, 3, len(PLAYER_FEATURES)))
                for data in (scene, players):
                    self.assertTrue(np.isfinite(data).all())
                    self.assertTrue(data.flags.c_contiguous)
                    self.assertEqual(data.dtype, np.float32)
                np.testing.assert_array_equal(players[:, 2], 0)
                np.testing.assert_array_equal(scene[:, GLOBAL_FEATURES.index("pool_present")], 2)
                for feature in ("dx_+1", "foot_rise", "after_upper", "incoming_near", "path_pair"):
                    np.testing.assert_array_equal(players[..., PLAYER_FEATURES.index(feature)], 0)

    def test_occluded_ball_turn_at_chunk_boundary(self):
        gray, boxes, tracks = _inputs(102)
        # A ball arrives from above-left then moves up-right after disappearing
        # behind the first player for the tick at which contact would occur.
        for dt in range(-5, 6):
            if dt:
                cv2.circle(gray[96 + dt], (84 + dt * 10, 68 - abs(dt) * 8), 2, 255, -1)
        scene, players = extract_motion(gray, boxes, tracks)
        p = dict(zip(PLAYER_FEATURES, players[96, 0]))
        self.assertEqual(p["observed_near"], 0)
        self.assertGreater(p["incoming_vy"], 0)
        self.assertLess(p["outgoing_vy"], 0)
        self.assertGreater(p["path_pair"], 0)
        self.assertGreater(p["turn"], 0)
        self.assertEqual(scene[:, GLOBAL_FEATURES.index("pool_turn")].argmax(), 96)
        self.assertEqual(players[96, 1, PLAYER_FEATURES.index("turn")], 0)

    def test_track_order_jump_and_gap(self):
        gray, boxes, tracks = _inputs(9)
        boxes[3:6, 0, [1, 3]] -= 30
        boxes[4, :2] = boxes[4, :2][::-1]
        tracks[4, :2] = [1, 0]
        tracks[2, 1] = -1
        _, players = extract_motion(gray, boxes, tracks)
        for name in ("head_rise", "foot_rise"):
            self.assertGreater(players[4, 0, PLAYER_FEATURES.index(name)], 0)
            self.assertAlmostEqual(players[4, 1, PLAYER_FEATURES.index(name)], 0)
        self.assertEqual(players[3, 1, PLAYER_FEATURES.index("valid_-1")], 0)
        self.assertEqual(players[3, 0, PLAYER_FEATURES.index("dx_+1")], 0)

    def test_clipping_and_invalid_slots(self):
        gray, boxes, tracks = _inputs(7)
        boxes[:, 0, :4] = [0, 0, 20, 150]
        boxes[2, 1, 2] = np.nan
        gray[2, :12, :10] = 200
        scene, players = extract_motion(gray, boxes, tracks)
        self.assertTrue(np.isfinite(scene).all() and np.isfinite(players).all())
        np.testing.assert_array_equal(players[2, 1], 0)
        self.assertGreater(players[2, 0, PLAYER_FEATURES.index("before_upper")], 0)
        self.assertEqual(players[2, 0, PLAYER_FEATURES.index("before_left")], 0)
        tracks[0, 0] = 3
        with self.assertRaises(ValueError):
            extract_motion(gray, boxes, tracks)


if __name__ == "__main__":
    unittest.main()
