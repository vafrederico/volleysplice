import unittest

import numpy as np

from analysis.serving_side_ball_peaks import NAMES, features_from_peaks, ticks


def arc(depth=.06, anchor=50, mirror=False):
    """Synthetic smooth flight on a ranked detector stream at 10 Hz."""
    stream = {i: np.zeros((12, 3), np.float32) for i in range(anchor - 15, anchor + 26)}
    for t in range(-7, 8):
        x = 580 - 14 * t / (1 + depth * t)
        y = 170 + 2 * t * t / (1 + depth * t)
        stream[anchor + 6 + t][0] = (960 - x if mirror else x, y, .68)
    return stream


class BallPeaksTest(unittest.TestCase):
    def test_projective_direction_and_mirror_symmetry(self):
        peaks = arc() | arc(depth=-.06, anchor=150)
        rows = features_from_peaks([15, 5, 5], peaks)
        self.assertEqual(rows.shape, (3, len(NAMES)))
        self.assertEqual(len(set(NAMES)), 91)
        self.assertEqual(rows.dtype, np.float32)
        self.assertEqual(NAMES[0], "missing")
        self.assertTrue(np.isfinite(rows).all())
        np.testing.assert_array_equal(rows[:, 0], 0)
        np.testing.assert_array_equal(rows[1], rows[2])
        for name in ("flightDepth", "flightTrend"):
            self.assertLess(rows[0, NAMES.index(name)], -.3)
            self.assertGreater(rows[1, NAMES.index(name)], .3)
        reflected = features_from_peaks([5], arc(mirror=True))
        np.testing.assert_allclose(reflected[0], rows[1], atol=1e-5)

    def test_tracking_rejects_a_spurious_peak_and_survives_occlusion(self):
        peaks = arc()
        peaks[51][1] = peaks[51][0]
        peaks[51][0] = [60, 490, .99]
        peaks[54][:] = 0
        row = features_from_peaks([5], peaks)[0]
        self.assertEqual(row[0], 0)
        self.assertGreater(row[NAMES.index("flightDepth")], .3)
        self.assertAlmostEqual(row[NAMES.index("launch_coverage")], .8)

    def test_missing_input_separates_segments(self):
        peaks = arc()
        del peaks[56]
        expected = features_from_peaks([5], {i: v for i, v in peaks.items() if i < 56})
        np.testing.assert_array_equal(features_from_peaks([5], peaks), expected)
        self.assertEqual(expected[0, 0], 0)
        self.assertEqual(expected[0, NAMES.index("flight_coverage")], 0)
        del peaks[50]
        missing = np.eye(1, len(NAMES))
        np.testing.assert_array_equal(features_from_peaks([5], peaks), missing)
        np.testing.assert_array_equal(features_from_peaks([5], {}), missing)

    def test_triplets_clip_to_interval_including_missing_boundary_center(self):
        peaks = arc()
        del peaks[50]
        # [5, 6.2) includes source ticks 50..61. Only outputs 51..60 are legal.
        clipped = features_from_peaks([5], peaks, bounds=[(5, 6.2)])
        self.assertEqual(clipped[0, 0], 0)
        self.assertEqual(clipped[0, NAMES.index("toss_coverage")], 0)
        self.assertEqual(clipped[0, NAMES.index("arrival_coverage")], 0)
        for tick in peaks:
            if not 51 <= tick <= 60:
                peaks[tick][:] = np.nan
        np.testing.assert_array_equal(
            features_from_peaks([5], peaks, bounds=[(5, 6.2)]), clipped
        )
        # No complete triplet fits in a two-tick interval.
        short = features_from_peaks([5], peaks, bounds=[(5, 5.2)])
        np.testing.assert_array_equal(short, np.eye(1, len(NAMES)))

    def test_timing_and_shape_validation(self):
        np.testing.assert_array_equal(ticks([0, 1.6, 1.6]), np.arange(43))
        np.testing.assert_array_equal(ticks([5.05]), np.arange(34, 77))
        self.assertEqual(features_from_peaks([], {}).shape, (0, len(NAMES)))
        for bad in ([-1], [np.nan], [np.inf], [[5]]):
            with self.assertRaises(ValueError):
                features_from_peaks(bad, {})
        for bounds in ([], [(5, 5)], [(0, 5)], [(6, 7)], [(0, np.nan)]):
            with self.assertRaises(ValueError):
                features_from_peaks([5], {}, bounds=bounds)
        for bad in (np.zeros((3, 12)), np.full((12, 3), np.nan), np.full((12, 3), 2)):
            with self.assertRaises(ValueError):
                features_from_peaks([5], {50: bad})

    def test_window_limits_tracking_and_includes_triplet_context(self):
        peaks = arc()
        subset = {t: p for t, p in peaks.items() if 45 <= t <= 65}
        np.testing.assert_array_equal(ticks([5], window=(-5, 15)), np.arange(44, 67))
        masked = features_from_peaks([5], subset)
        for t in peaks.keys() - subset.keys():
            peaks[t][:] = np.nan  # Out-of-window evidence must never be read.
        np.testing.assert_array_equal(features_from_peaks([5], peaks, window=(-5, 15)), masked)

    def test_shift_preserves_clock_and_does_not_move_segment_bounds(self):
        peaks = arc(anchor=55)
        np.testing.assert_array_equal(
            features_from_peaks([5], peaks, window=(-10, 30), offset=5),
            features_from_peaks([5.5], peaks))
        np.testing.assert_array_equal(
            features_from_peaks([5], peaks, [(4., 6.)], window=(-10, 30), offset=5),
            features_from_peaks([5.5], peaks, [(4., 6.)]))
        for window, offset in [((1, -1), 0), ((-2.5, 2), 0), ((-2, 2), 3), ((-2, 2), .5)]:
            with self.assertRaises(ValueError):
                features_from_peaks([5], peaks, window=window, offset=offset)


if __name__ == "__main__":
    unittest.main()
