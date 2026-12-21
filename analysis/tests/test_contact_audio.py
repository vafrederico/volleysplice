import unittest

import numpy as np

from analysis.contact_audio import FEATURE_NAMES, SAMPLE_RATE, contact_features


class ContactAudioTests(unittest.TestCase):
    def test_source_clock_and_chunk_boundaries(self):
        samples = np.zeros(SAMPLE_RATE * 14, dtype=np.float32)
        # One impulse on either side of a chunk boundary, plus the zero-time bin.
        for tick in (0, 127, 128):
            samples[tick * 1600 + 240] = 1
        features = contact_features(samples, 140)
        self.assertEqual(features.shape, (140, 36))
        self.assertEqual(features.dtype, np.float32)
        self.assertTrue(np.isfinite(features).all())
        for key in ("peak_flux", "peak_flux_contrast", "rise_db_1000_2000hz"):
            active = np.flatnonzero(features[:, FEATURE_NAMES.index(key)] > 0)
            np.testing.assert_array_equal(active, [0, 127, 128])
        offsets = features[[0, 127, 128], FEATURE_NAMES.index("peak_offset_s")]
        np.testing.assert_allclose(offsets, 0.015, atol=.0051)

    def test_band_order_and_silence(self):
        time = np.arange(SAMPLE_RATE * 3) / SAMPLE_RATE
        tone = np.sin(2 * np.pi * 1500 * time)
        f = contact_features(tone, 40)
        self.assertAlmostEqual(float(f[15, FEATURE_NAMES.index("mean_db_1000_2000hz")]), -3.01, places=2)
        self.assertLess(f[15, FEATURE_NAMES.index("mean_db_4000_8000hz")], -65.)
        self.assertLess(abs(f[15, FEATURE_NAMES.index("contrast_db_1000_2000hz")]), .01)
        self.assertEqual(f[-1, FEATURE_NAMES.index("peak_flux")], 0)
        self.assertTrue(np.isfinite(f).all())

    def test_input_contract(self):
        self.assertEqual(contact_features([], 0).shape, (0, len(FEATURE_NAMES)))
        for data, ticks in [([np.nan], 1), (np.empty((1, 2)), 1), ([], -1)]:
            with self.assertRaises(ValueError):
                contact_features(data, ticks)


if __name__ == "__main__":
    unittest.main()
