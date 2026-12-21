import unittest
from unittest.mock import patch

import numpy as np
import torch

from analysis.contact_people import PersonDetector, _batch, _people


class ContactPeopleTests(unittest.TestCase):
    def test_public_batch_preserves_bgr_and_maps_boxes_back(self):
        frames = np.full((2, 224, 320, 3), [5, 10, 15], dtype=np.uint8)
        with patch("analysis.contact_people.YoloXNanoDetector") as loader:
            detector = PersonDetector("test-assets", device="cpu")
        loader.assert_called_once()

        def predict(x):
            self.assertEqual(tuple(x.shape), (2, 3, 448, 800))
            self.assertEqual(x[0, :, 0, 0].tolist(), [5, 10, 15])
            self.assertEqual(x[0, :, 10, 640].tolist(), [114, 114, 114])
            return torch.tensor([
                [[300, 200, 240, 160, .8, .5, .1], [300, 200, 240, 160, .7, .5, .1]],
                [[300, 200, 240, 160, 1, .7, .8], [800, 10, 12, 8, 1, .9, .1]],
            ])

        detector.model = predict
        self.assertEqual(detector.detect([]), [])
        first, second = detector.detect(frames)
        self.assertEqual(first.dtype, np.float32)
        np.testing.assert_allclose(first, [[90, 60, 210, 140, .4]])
        self.assertEqual(second.shape, (0, 5))

    def test_rejects_invalid_batches(self):
        image = np.zeros((48, 64, 3), np.uint8)
        for frames in ([image, image[:40]], [image.astype(np.float32)], [image[:, :, 0]], [image[:0]]):
            with self.assertRaises(ValueError):
                _batch(frames)

    def test_person_filter_clipping_and_score_cap(self):
        pred = torch.tensor([[[4 * i, 10, 2, 80, .95 - i * .01, 1] for i in range(32)]])
        result, = _people(pred, 160, 20, 1)
        self.assertEqual(result.shape, (24, 5))
        np.testing.assert_allclose(result[0], [0, 0, 1, 20, .95])
        self.assertTrue(np.all(np.diff(result[:, 4]) < 0))
        np.testing.assert_allclose(result[-1], [91, 0, 93, 20, .72])


if __name__ == "__main__":
    unittest.main()
