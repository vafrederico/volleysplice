import unittest
import numpy as np

from analysis.contact_attribution import actor_scores, joint_features, motion_outputs, _normalize
from analysis.contact_decode import proposals, decode


class AttributionTests(unittest.TestCase):
    def test_player_features_do_not_depend_on_frame_origin(self):
        box = np.array([[[80, 60, 150, 200, 1]]], np.float32)
        pose = np.random.default_rng(24).uniform(0, 100, (1, 1, 17, 3)).astype(np.float32)
        y = joint_features(box, pose)
        self.assertEqual(y.shape, (1, 1, 62))
        np.testing.assert_allclose(
            y, joint_features(box + [17, 3, 17, 3, 0], pose + [17, 3, 0]), atol=1e-6
        )

    def test_masked_samples_do_not_change_scaling(self):
        v = np.array([[[2], [4]], [[1e3], [-1e3]]], np.float32)
        keep = np.array([[1, 1], [0, 0]], bool)
        np.testing.assert_array_equal(_normalize(v, keep).flatten(), [-1, 1, 0, 0])
        with self.assertRaises(ValueError):
            _normalize(v, ~np.ones_like(keep))

    def test_window_boundaries_padding_and_empty_contact_list(self):
        bars = []

        class Session:
            def run(self, _, batch):
                bars.append(batch)
                return [batch["prior"]]

        x = np.broadcast_to(np.arange(35)[:, None, None], (35, 4, 199))
        prior = np.broadcast_to(np.arange(35)[:, None, None], (35, 2, 4))
        self.assertEqual(actor_scores(Session(), x, prior, []).shape, (0, 4))
        out = actor_scores(Session(), x, prior, list(range(35)))
        np.testing.assert_array_equal(out, prior[:, 0])
        self.assertEqual(bars[0]["window"].shape, (32, 12, 17, 199))
        self.assertEqual(bars[1]["roster"].sum(), 12)
        np.testing.assert_array_equal(
            bars[0]["window"][0, 0, :, 0], np.maximum(np.arange(-8, 9), 0)
        )
        np.testing.assert_array_equal(
            bars[1]["window"][-1, 0, :, 0], np.minimum(np.arange(26, 43), 34)
        )
        self.assertFalse(bars[0]["window"][:, 4:].any())

    def test_motion_chunk_overlap_preserves_order(self):
        class Session:
            def run(self, _, batch):
                return [batch["scene"], batch["scene"], batch["local"].transpose(0, 1, 3, 2)]

        n = 4198
        seq = np.arange(n)[None].T
        x = np.broadcast_to(seq[:, None], (n, 3, 199))
        u, _, p = motion_outputs(Session(), seq, x)
        np.testing.assert_array_equal(u, seq)
        np.testing.assert_array_equal(p[:, 0, 2], seq[:, 0])

    def test_swing_and_block_survive_same_timestamp(self):
        heat = np.zeros((6, 2))
        heat[3] = 1
        action = np.eye(5)[[3] * 6]
        actor = np.broadcast_to(np.eye(2), (6, 2, 2))
        p = proposals((heat, action, actor), np.ones(6, bool), ["A", "B"], 60)
        events = decode(p, 0.65, 0.97)
        self.assertEqual(
            [(v["frame"], v["actor"], v["action"]) for v in events],
            [(18, "A", "attack"), (18, "B", "block")],
        )
