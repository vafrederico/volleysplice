import unittest

import cv2 as cv
import numpy as np

from analysis.contact_trajectory import TRAJECTORY_FEATURES, trajectory_features


def arc(impact=11, pan=False):
    n = impact + 12
    boxes = np.tile(np.float32([[410, 180, 490, 360, 1], [605, 200, 685, 355, 1]]), (n, 1, 1))
    frames = np.zeros((n, 144, 256), np.uint8)
    texture = np.random.default_rng(2).integers(0, 120, (144, 256), dtype=np.uint8)
    for j in range(-11, 12):
        t = impact + j
        if pan:
            frames[t] = np.roll(texture, j, axis=1)
            boxes[t, :, (0, 2)] += j * 3.75
        if j:
            x = round((456 + j * 33) / 3.75) + (j if pan else 0)
            y = round((183 - 30 * abs(j) + 2 * j * j) / 3.75)
            cv.circle(frames[t], (x, y), 2, 224, -1)
    return frames, boxes


class TestContactTrajectory(unittest.TestCase):
    def test_training_feature_order_and_values(self):
        frames, boxes = arc()
        frames0, boxes0 = frames.copy(), boxes.copy()
        output = trajectory_features(frames, boxes)
        self.assertEqual(output.shape, (23, 2, 48))
        self.assertEqual(output.dtype, np.float32)
        self.assertEqual(len(set(TRAJECTORY_FEATURES)), 48)
        self.assertEqual(TRAJECTORY_FEATURES.index("sum"), 36)
        # Synthetic golden row from the training extractor, sampled at a
        # direction change when the ball is missing from the image.
        expected = [
            1.151979,
            0.921583,
            0,
            0.983045,
            0.061597,
            -0.101050,
            0.474130,
            0.449712,
            0.653483,
            1.25,
            1,
            0.068496,
            1.163523,
            0.930819,
            0,
            0.984087,
            -0.011529,
            -0.070448,
            0.476149,
            -0.449662,
            0.654915,
            1.25,
            1,
            -0.243614,
            1.143648,
            0.925812,
            0,
            0.984228,
            0.041282,
            -0.113038,
            0.002020,
            -0.899374,
            0.899376,
            1.235291,
            1,
            0.000042,
            3.459150,
            1.157737,
            3.230543,
            2.315502,
            1.151979,
            1.163523,
            0.993390,
            1.128999,
            1.041241,
            0.997117,
            2.315502,
            2.315502,
        ]
        np.testing.assert_allclose(output[11, 0], expected, atol=2e-5)
        np.testing.assert_array_equal(frames, frames0)
        np.testing.assert_array_equal(boxes, boxes0)

    def test_camera_pan_and_slot_order(self):
        frames, boxes = arc(pan=True)
        out = trajectory_features(frames, boxes)
        self.assertGreater(out[11, 0, TRAJECTORY_FEATURES.index("turn_support")], 0.6)
        self.assertGreater(out[11, 0, 36], out[11, 1, 36])
        flipped = trajectory_features(frames, boxes[:, ::-1])
        np.testing.assert_array_equal(flipped[:, ::-1], out)

    def test_chunk_seam(self):
        small = trajectory_features(*arc())
        for t in (159, 160):
            big = trajectory_features(*arc(impact=t))
            np.testing.assert_array_equal(big[t - 1 : t + 2], small[10:13])

    def test_missing_data(self):
        frames, boxes = arc()
        boxes[:, 1, :] = np.nan
        for n in (0, 1, 5, 7, 9, 23):
            out = trajectory_features(frames[:n], boxes[:n])
            self.assertTrue(np.isfinite(out).all())
            self.assertFalse(out[:, 1].any())
        self.assertEqual(trajectory_features(frames, boxes[:, :0]).shape, (23, 0, 48))
        with self.assertRaises(ValueError):
            trajectory_features(frames.astype("f"), boxes)
        with self.assertRaises(ValueError):
            trajectory_features(frames[:-1], boxes)
        with self.assertRaises(ValueError):
            trajectory_features(frames, boxes[:, :, :4])
