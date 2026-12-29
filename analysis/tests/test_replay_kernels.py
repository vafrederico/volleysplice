"""Run after building the optional extension to compare both implementations."""

import unittest
from unittest.mock import patch

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from analysis import contact_identity as identity, contact_roster as roster


@unittest.skipIf(identity._kernels is None, "Optional replay kernels are not built")
class ReplayKernelTests(unittest.TestCase):
    def test_area_weights_match_opencv_including_edges_and_extremes(self):
        rng = np.random.default_rng(50)
        shape = (540, 960, 3)
        ramp = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
        edges = np.zeros(shape, np.uint8)
        edges[[0, -1], :] = 255
        edges[:, [0, -1]] = 255
        frames = [ramp, edges, np.full(shape, 255, np.uint8)]
        frames.extend(rng.integers(256, size=shape, dtype=np.uint8) for _ in range(5))
        for width, height in ((512, 288), (256, 144)):
            actual = np.empty((height, width, 3), np.uint8)
            for frame in frames:
                expected = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                identity._kernels.resize_area(frame, actual)
                self.assertEqual(actual.tobytes(), expected.tobytes())
            for invalid in (edges[:-1], edges[:, ::-1], edges[:, :, :2].copy()):
                with self.assertRaises(ValueError):
                    identity._kernels.resize_area(invalid, actual)
            with self.assertRaises(ValueError):
                identity._kernels.resize_area(edges, actual[1:])

    def test_histograms_across_batches(self):
        rng = np.random.default_rng(41)
        crops = rng.integers(256, size=(511, 4, 32, 16, 3), dtype=np.uint8)
        crops[0, 0], crops[0, 1] = 0, 255
        valid = rng.random(crops.shape[:2]) > .2
        with patch.object(identity, "_kernels", None):
            expected = identity._appearance(crops, valid)
        actual = identity._appearance(crops, valid)
        self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_patch_order_with_trimmed_slots_and_overlapping_rows(self):
        rng = np.random.default_rng(43)
        crops = rng.integers(256, size=(303, 9, 32, 16, 3), dtype=np.uint8)
        valid = rng.random((303, 6)) > .25
        rows = np.array([5, 11, 16, 23])[:, None] + np.arange(7)
        weights = np.sqrt(np.array([.34, .26, .26, .14], np.float32))
        patches = crops[np.nonzero(valid)][:, rows, 3:13].reshape(-1, 70, 3)
        with patch.object(identity, "_kernels", None):
            raw = identity._histograms(patches).reshape(-1, 4, 32)
        expected = np.zeros((*valid.shape, 128), np.float32)
        expected[valid] = (raw * weights[None, :, None]).reshape(-1, 128)
        self.assertEqual(identity._appearance(crops, valid).tobytes(), expected.tobytes())

    def test_histogram_bounds_and_full_bins(self):
        pixels = np.zeros((3, 70, 3), np.uint8)
        pixels[1] = 255
        pixels[2, ::2] = 255
        hsv = cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
        with patch.object(identity, "_kernels", None):
            expected = identity._histograms(pixels)
        actual = identity._kernels.histograms(hsv, gray)
        self.assertEqual(actual.tobytes(), expected.tobytes())
        for h, g in ((hsv[:, :-1], gray), (hsv[:, :, :2], gray), (hsv, gray[:-1]), (hsv, gray[:, :-1])):
            with self.assertRaises(ValueError):
                identity._kernels.histograms(h, g)

    def test_assignment_scores_and_smoothing_across_missing_slots_and_side_changes(self):
        rng = np.random.default_rng(36)
        for slots, players in ((1, 2), (9, 4), (11, 8), (20, 12)):
            n = 87
            boxes = rng.random((n, slots, 5), dtype=np.float32)
            boxes[..., :2] *= 300
            boxes[..., 2:4] = boxes[..., :2] + boxes[..., 2:4] * 200 + 1
            near = np.zeros((n, players), bool)
            near[:, :players//2] = True
            near[41:] = ~near[41:]
            cost = rng.random((n, slots, players), dtype=np.float32)
            cost[25:31] = 3
            cost[50:54] = .25
            links = tuple(rng.integers(slots, size=(n, slots), dtype=np.int32) for _ in range(2))
            links += tuple(rng.random((n, slots), dtype=np.float32) for _ in range(2))
            with patch.object(roster, "_kernels", None):
                expected = roster._smooth(cost, links)
            self.assertEqual(roster._smooth(cost, links).tobytes(), expected.tobytes())

            def solve(module, kernels):
                matrices = []

                def inspect(matrix):
                    matrices.append(matrix.tobytes())
                    return linear_sum_assignment(matrix)

                with (patch.object(identity, "_kernels", kernels),
                      patch.object(module, "linear_sum_assignment", inspect)):
                    ids = identity._assign(cost, boxes, links, near)
                return matrices, ids

            baseline, before = solve(identity, None)
            scores, after = solve(identity._kernels, identity._kernels)
            self.assertEqual(len(scores), 2 * n)
            for x, y in zip(baseline, scores, strict=True):
                self.assertEqual(x, y)
            np.testing.assert_array_equal(before, after)
