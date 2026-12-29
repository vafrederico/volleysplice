import unittest

import numpy as np

from analysis.contact_roster import _track_links, match_roster


class ContactRosterTests(unittest.TestCase):
    def setUp(self):
        self.boxes = np.zeros((12, 4, 5), np.float32)
        self.crops = np.zeros((12, 4, 32, 16, 3), np.uint8)
        for t in range(12):
            # Cross paths with equal shirts but different shorts. Detector order
            # changes at every sample, and a third player has no roster entry.
            for p, x in enumerate((100 + t * 14, 260 - t * 14, 430)):
                j = (p + t) % 3
                self.boxes[t, j] = [x, 200, x + 45, 300, .9]
                self.crops[t, j, :17] = (20, 20, 200) if p < 2 else (20, 210, 20)
                self.crops[t, j, 17:] = (200, 20, 20) if p == 0 else (220, 220, 220)
        self.anchors = [(6, p, self.boxes[6, p, :4].tolist()) for p in (0, 1)]

    def test_crossing_reordered_slots_and_absent_reference(self):
        result = match_roster(self.boxes, self.crops, self.anchors, 3)
        np.testing.assert_array_equal(result[:, 0], np.arange(12) % 3)
        np.testing.assert_array_equal(result[:, 1], (np.arange(12) + 1) % 3)
        np.testing.assert_array_equal(result[:, 2], -1)

    def test_both_link_directions_across_partial_final_block(self):
        n = 516
        boxes = np.tile(np.float32([50, 100, 80, 200, .9]), (n, 3, 1))
        order = (np.arange(3)[None] - np.arange(n)[:, None]) % 3
        appearance = np.eye(3, dtype=np.float32)[order]
        valid = np.ones((n, 3), bool)
        valid[512] = False
        prev, following, past, future = _track_links(boxes, valid, appearance)
        good = np.flatnonzero(valid[1:, 0] & valid[:-1, 0])
        np.testing.assert_array_equal(following[good], np.tile([1, 2, 0], (len(good), 1)))
        np.testing.assert_array_equal(prev[good + 1], np.tile([2, 0, 1], (len(good), 1)))
        np.testing.assert_array_equal(future[good], np.float32(.91))
        np.testing.assert_array_equal(past[good + 1], np.float32(.91))
        np.testing.assert_array_equal(future[[511, 512, -1]], 0)
        np.testing.assert_array_equal(past[[0, 512, 513]], 0)

    def test_missing_detection_and_tiny_distant_spectator(self):
        self.boxes[3, 0] = 0
        self.boxes[3, 3] = [80, 60, 90, 80, .99]
        self.crops[3, 3] = self.crops[3, 0]
        result = match_roster(self.boxes, self.crops, self.anchors, 2)
        self.assertEqual(result[3, 0], -1)
        self.assertEqual(result[4, 0], 1)
        self.assertEqual(result[3, 1], 1)

    def test_identical_appearance_keeps_distinct_slots_and_uses_nearby_anchor(self):
        self.crops.fill(100)
        self.boxes[:, :2] = [[10, 100, 60, 200, .9], [300, 100, 350, 200, .9]]
        self.boxes[:, 2] = 0
        anchors = [(6, 1, [10, 100, 60, 200]), (6, 0, [300, 100, 350, 200])]
        self.boxes[6] = 0
        result = match_roster(self.boxes, self.crops, anchors, 2)
        np.testing.assert_array_equal(result[6], [-1, -1])
        np.testing.assert_array_equal(result[5], [1, 0])
        np.testing.assert_array_equal(result[0], [1, 0])
        for row in result:
            self.assertEqual(len(set(row[row >= 0])), (row >= 0).sum())

    def test_empty_and_invalid_reference(self):
        self.assertTrue((match_roster(self.boxes, self.crops, [], 4) == -1).all())
        self.assertEqual(match_roster(self.boxes[:0], self.crops[:0], [], 4).shape, (0, 4))
        for anchor in [(-1, 1, [0, 0, 2, 2]), (7, 8, [0, 0, 1, 1]), (2, 0, [4, 2, 3, 3])]:
            with self.assertRaises(ValueError):
                match_roster(self.boxes, self.crops, [anchor], 2)


if __name__ == "__main__":
    unittest.main()
