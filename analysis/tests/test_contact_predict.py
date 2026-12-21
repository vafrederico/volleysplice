import unittest
from unittest.mock import Mock, patch

import numpy as np

from analysis.contact_predict import _visual, predict_cached


class ContactPredictTests(unittest.TestCase):
    def test_sampling_and_partial_batch(self):
        cap = Mock()
        cap.grab.return_value = True
        cap.retrieve.side_effect = [(True, np.full((54, 96, 3), i, np.uint8)) for i in range(25)]
        detector = Mock()
        detector.detect.side_effect = lambda images: [
            np.array([[20, 15, 80, 120, .9]], np.float32) for _ in images
        ]
        boxes, crops, gray = _visual(cap, detector, 146, 6)
        self.assertEqual(detector.detect.call_count, 2)
        self.assertEqual(cap.grab.call_count, 146)
        np.testing.assert_array_equal(crops[:, 0, 0, 0, 0], np.arange(25))
        np.testing.assert_array_equal(gray[:, 0, 0], np.arange(25))
        np.testing.assert_array_equal(boxes[:, 1:], 0)

    def test_independent_contact_streams_and_ignored_ticks(self):
        n = 24
        boxes = np.zeros((n, 20, 5), np.float32)
        boxes[:, 0] = [200, 100, 255, 200, .98]
        boxes[:, 1] = [300, 100, 360, 200, .98]
        crops = np.zeros((n, 20, 32, 16, 3), np.uint8)
        crops[:, 0] = (30, 60, 120)
        crops[:, 1] = (100, 60, 20)
        gray = np.zeros((n, 144, 256), np.uint8)
        audio = np.zeros((n, 36), np.float32)
        roster = dict(players=["A", "B"], anchors=[[0, p, boxes[0, j, :4].tolist()]
                                                  for j, p in enumerate("AB")], ignored=[[0, 30]])
        prob = np.zeros((n, 2))
        prob[[1, 10]] = [.9, .8]
        actions = np.tile([0., 0., 0., 1., 0.], (n, 1))
        actors = np.tile(np.eye(2), (n, 1, 1))
        with patch("analysis.contact_predict._infer", return_value=(prob, actions, actors)):
            rows = predict_cached(None, dict(threshold=.7, block=.7), roster, 30,
                                  boxes, crops, gray, audio)
        self.assertEqual([(row["frame"], row["action"], row["actor"]) for row in rows],
                         [(30, "attack", "A"), (30, "block", "B")])
        self.assertEqual(rows[0]["center960"], [227.5, 150.0])
        self.assertEqual(rows[1]["center960"], [330.0, 150.0])
