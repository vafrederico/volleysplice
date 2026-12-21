import unittest
from unittest.mock import Mock

import numpy as np

from analysis import contact_actions as actions
from analysis.contact_joint import predict_features


class ActionTests(unittest.TestCase):
    def setUp(self):
        self.players = list("ABCD")
        self.d = dict(
            a=np.full((64, 5), 0.2, "f"),
            u=np.full((64, 2), 0.5, "f"),
            p=np.full((64, 2, 4), 0.25, "f"),
            near=np.tile([True, True, False, False], (64, 1)),
            valid=np.ones(64, bool),
        )
        self.x = np.ones((64, 4, 199), "f")
        self.scene = np.ones((64, 88), "f")
        self.model = Mock()
        self.model.run.return_value = [np.array([[0, 0, .99, 0, .01]], "f")]

    def decode(self, *triples):
        rows = [dict(frame=t * 3, actor=actor, action=action) for t, actor, action in triples]
        return actions.refine(rows, self.d, self.players, 30, self.x, self.scene, self.model)

    def test_calibration_keeps_block_channel_and_raw_probabilities(self):
        self.d["a"][4] = [1, 0, 0, 0, 0]
        self.d["p"][4, 0] = [1, 0, 0, 0]
        self.d["a"][8] = [0, 1, 0, 0, 0]
        heat = actions.calibrate(self.d)
        self.assertGreater(heat[4, 0], .5)
        self.assertLess(heat[8, 0], .5)
        np.testing.assert_array_equal(self.d["u"], .5)
        np.testing.assert_array_equal(heat[:, 1], .5)

    def test_crossing_set_can_be_attack_or_free_ball(self):
        for flight, expected in [(12, "attack"), (13, "freeball")]:
            out = self.decode((4, "A", "set"), (4 + flight, "C", "pass"))
            self.assertEqual(out[0]["action"], expected)
        self.d["valid"][7] = False
        self.assertEqual(self.decode((4, "A", "set"), (16, "C", "pass"))[0]["action"], "set")
        self.model.run.assert_not_called()

    def test_sparse_net_does_not_see_other_side_of_gap(self):
        self.d["valid"][22] = False
        self.d["a"][20] = [0, 0, .65, .35, 0]
        out = self.decode((10, "A", "pass"), (20, "B", "attack"))
        self.assertEqual(out[-1]["action"], "set")
        windows = self.model.run.call_args.args[1]["windows"]
        self.assertEqual(windows.shape, (1, 19, 288))
        np.testing.assert_array_equal(windows[0, 11:], 0)

    def test_block_is_preserved_and_terminal_third_touch_is_corrected(self):
        self.d["a"][32] = [0, 0, .92, .01, .07]
        out = self.decode((1, "A", "pass"), (16, "B", "set"),
                          (32, "A", "attack"), (32, "D", "block"))
        result = actions.terminal_returns(out, self.d, self.players, 30)
        self.assertEqual([e["action"] for e in result], ["pass", "set", "freeball", "block"])
        self.assertEqual(self.decode((1, "C", "block"))[0]["actor"], "C")
        self.assertEqual(self.decode(), [])

    def test_refiners_must_be_paired_and_use_real_crops(self):
        kw = dict(team_path=None, context_path=None, players=self.players, fps=30,
                  scene=self.scene, x=self.x, near=self.d["near"], valid=self.d["valid"])
        with self.assertRaisesRegex(ValueError, "both"):
            predict_features(**kw, role_path="role")
        with self.assertRaisesRegex(ValueError, "crops"):
            predict_features(**kw, role_path="role", shot_path="shot")
