import unittest

import cv2
import numpy as np

from analysis.contact_flight import FLIGHT_FEATURES, flight_features


def _arc(h=144, w=256, impact=10, turn=True):
    frames = np.zeros((impact+11, h, w), np.uint8)
    boxes = np.tile(np.float32([[415, 198, 480, 320, 1], [460, 198, 530, 320, 1],
                                [0, 0, 0, 0, 0]]), (len(frames), 1, 1))
    pose = np.zeros((*boxes.shape[:2], 17, 3), np.float32)
    pose[:, 0, 9] = (480, 190, 1)
    pose[:, 1, 10] = (525, 262, 1)
    for i in range(-8, 9):
        if i:  # No ball visible at the impact frame.
            y = 190 - (36 * abs(i) if turn else 0) + 2*i*i
            location = round((480+i*40)*w/960), round(y*w/960)
            cv2.circle(frames[impact+i], location, round(7*w/960), 200, -1)
    return frames, boxes, pose


class TestContactFlight(unittest.TestCase):
    def test_occluded_impact_and_competing_players(self):
        for h, w in ((144, 256), (270, 480)):
            frames, boxes, pose = _arc(h, w)
            out = flight_features(frames, boxes, pose)
            self.assertEqual(out.shape, (21, 3, len(FLIGHT_FEATURES)))
            self.assertEqual(out.dtype, np.float32)
            self.assertTrue(np.isfinite(out).all())
            self.assertFalse(out[:, 2].any())
            features = dict(zip(FLIGHT_FEATURES, out[10].T))
            self.assertGreater(features['turn_support'][0], .7)
            self.assertGreater(features['turn_support'][0], features['turn_support'][1])
            self.assertGreater(features['in_vy'][0], 0)
            self.assertLess(features['out_vy'][0], 0)
            self.assertEqual(features['blob_support'][0], 0)
            self.assertGreater(features['wrist_pair'][0], .7)
            swapped = flight_features(frames, boxes[:, ::-1], pose[:, ::-1])
            np.testing.assert_allclose(swapped[:, ::-1], out, atol=1e-6)

    def test_smooth_flight_has_no_strong_turn(self):
        frames, boxes, _ = _arc(turn=False)
        out = flight_features(frames, boxes)
        self.assertLess(out[10, :, FLIGHT_FEATURES.index('turn_support')].max(), .2)

    def test_temporal_chunk_boundary_and_missing_pose(self):
        short = _arc()
        long = _arc(impact=256)
        long[2][:, :, 9:11] = np.nan
        long[1][:, 2] = np.nan
        np.testing.assert_allclose(flight_features(*long)[256], flight_features(*short[:2])[10])

    def test_missing_and_invalid_inputs(self):
        frames, boxes, pose = _arc()
        for n in (0, 1, 2, 3, 7):
            self.assertFalse(flight_features(frames[:n]*0, boxes[:n]).any())
        self.assertEqual(flight_features(frames, boxes[:, :0]).shape[1], 0)
        with self.assertRaises(ValueError):
            flight_features(frames[:-1], boxes)
        with self.assertRaises(ValueError):
            flight_features(frames, boxes, pose[:, :, :10])
        with self.assertRaises(ValueError):
            flight_features(frames.astype('f'), boxes)
