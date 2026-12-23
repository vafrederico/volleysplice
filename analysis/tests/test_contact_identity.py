import unittest

import numpy as np

from analysis.contact_identity import predict_tracks, recover_tracks, track_players


class ContactIdentityTests(unittest.TestCase):
    def setUp(self):
        n = 60
        self.boxes = np.zeros((n, 6, 5), np.float32)
        self.crops = np.zeros((n, 6, 32, 16, 3), np.uint8)
        self.near = (np.arange(n)[:, None] < 30) == (np.arange(4) < 2)
        self.expected = (np.arange(n)[:, None] + np.arange(4)) % 4
        # Teams share the same uniforms and exchange court sides. Players
        # cross within a team, and all detector slots reorder every frame.
        for t in range(n):
            for p, j in enumerate(self.expected[t]):
                h = 175 if self.near[t, p] else 90
                x = 110 + 9 * (t % 30) if p % 2 else 370 - 9 * (t % 30)
                self.boxes[t, j] = [x, 200, x + 50, 200 + h, .94]
                self.crops[t, j] = (15, 30, 40)
                self.crops[t, j, 15:24] = (170, 20, 50) if p % 2 else (20, 10, 210)
        self.boxes[:, 4] = (60, 180, 70, 202, .98)
        self.crops[:, 4] = self.crops[0, 0]
        self.anchors = [(t, p, self.boxes[t, j, :4].tolist())
                        for t in (5, 35) for p, j in enumerate(self.expected[t])]

    def track(self, **kwargs):
        return track_players(self.boxes, self.crops, self.anchors, 4, near=self.near, **kwargs)

    def test_side_changes_crossings_and_spectators(self):
        self.boxes[20, self.expected[20, 0]] = 0
        self.expected[20, 0] = -1
        result = self.track()
        self.assertEqual(result.dtype, np.int32)
        np.testing.assert_array_equal(result, self.expected)

    def test_embedding_resolves_similar_teammates(self):
        self.crops.fill(50)
        vec = np.zeros((*self.boxes.shape[:2], 4), np.float16)
        vec[np.arange(len(vec))[:, None], self.expected] = np.eye(4)
        result = self.track(embeddings=vec)
        np.testing.assert_array_equal(result, self.expected)

    def test_pose_and_short_detector_gaps(self):
        # A player jumps toward the net and briefly appears far from the camera.
        for t in range(8, 11):
            self.boxes[t, self.expected[t, 0], [1, 3]] -= 45
        # Adjacent frames can supply the gallery when the anchor itself is missing.
        self.boxes[5, self.expected[5, 1]] = 0
        self.expected[5, 1] = -1
        self.boxes[38:41, :, 4] = 0
        self.expected[38:41] = -1
        np.testing.assert_array_equal(self.track(), self.expected)

    def test_zero_embeddings_fall_back_to_crops(self):
        vectors = np.zeros((*self.boxes.shape[:2], 3), np.float32)
        np.testing.assert_array_equal(self.track(embeddings=vectors), self.track())
        self.boxes.fill(0)
        self.assertTrue((self.track() == -1).all())

    def test_formation_prior_after_track_break(self):
        # Same colors, distinct usual positions. A long gap removes motion cues.
        boxes = np.zeros((21, 2, 5), np.float32)
        boxes[[0, 1, 20]] = [[160, 220, 225, 365, .95], [740, 220, 805, 365, .95]]
        crops = np.full((21, 2, 32, 16, 3), 110, np.uint8)
        near = np.ones((21, 2), bool)
        anchors = [(t, p, boxes[t, 1-p, :4]) for t in (0, 1) for p in (0, 1)]
        args = (boxes, crops, anchors, 2)
        baseline = track_players(*args, near=near)
        np.testing.assert_array_equal(baseline, track_players(*args, near=near, formation_weight=0.))
        np.testing.assert_array_equal(baseline[-1], [0, 1])
        direct = track_players(*args, near=near, formation_weight=.20)
        ids, _ = predict_tracks(*args, near=near, formation_weight=.20)
        np.testing.assert_array_equal(direct, ids)
        np.testing.assert_array_equal(ids[-1], [1, 0])
        np.testing.assert_array_equal(ids[2:20], -1)

    def test_formation_prior_requires_two_references_on_a_side(self):
        # The fixture gives one reference per player on each opposite side.
        np.testing.assert_array_equal(self.track(formation_weight=.2), self.track())
        for weight in (-.1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                self.track(formation_weight=weight)

    def test_recovery_preserves_raw_slot_ids_and_rejects_unbounded_gaps(self):
        self.boxes[[0, 10, 11, 59]] = 0
        raw, tracks = predict_tracks(self.boxes, self.crops, self.anchors, 4,
                                     near=self.near, max_gap=2, pad=0)
        np.testing.assert_array_equal(raw, self.track())
        np.testing.assert_array_equal(raw[[10, 11]], -1)
        np.testing.assert_array_equal(tracks[[0, 59]], 0)
        np.testing.assert_allclose(tracks[10, :, :4], (2*tracks[9, :, :4]+tracks[12, :, :4])/3)
        np.testing.assert_allclose(tracks[10, :, 4], .47)
        self.assertEqual(tracks.dtype, np.float32)

    def test_recovery_guards_and_clipping(self):
        ids = np.zeros((12, 1), np.int32)
        ids[[1, 3, 5, 7, 9, 10]] = -1
        near = np.ones_like(ids, bool)
        near[2:] = False
        boxes = np.tile(np.array([0, 400, 60, 540, .8], np.float32), (12, 1, 1))
        boxes[4, 0, :4] = (850, 400, 910, 540)
        boxes[8, 0, :4] = (0, 485, 60, 540)
        original = boxes.copy()
        tracks = recover_tracks(boxes, ids, near=near, max_gap=1, pad=.1)
        # Opposite ends, large displacement, scale jump or too long.
        np.testing.assert_array_equal(tracks[ids < 0], 0)
        np.testing.assert_array_equal(tracks[0, 0, :4], [0, 386, 66, 540])
        np.testing.assert_array_equal(boxes, original)
        with self.assertRaises(ValueError):
            recover_tracks(boxes, ids, near=near, max_gap=-1)

    def test_missing_references_and_shape_validation(self):
        self.anchors = [a for a in self.anchors if a[1] != 3]
        self.assertTrue((self.track()[:, 3] == -1).all())
        self.anchors = []
        self.assertTrue((self.track() == -1).all())
        with self.assertRaises(ValueError):
            self.track(embeddings=np.zeros((3, 4, 5)))
        self.near = self.near[:, :2]
        with self.assertRaises(ValueError):
            self.track()
