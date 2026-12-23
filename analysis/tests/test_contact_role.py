import unittest

import numpy as np

from analysis.contact_role import refine


class Session:
    """A pass specialist that favors the second player."""

    def __init__(self):
        self.windows = []

    def run(self, names, batch):
        if names != ["scores"]:
            raise ValueError(names)
        window = batch["window"]
        self.windows.append(window)
        out = np.zeros((len(window), window.shape[2], 6), np.float32)
        out[:, 1, 1] = 10
        return [out]


class ContactRoleTests(unittest.TestCase):
    def setUp(self):
        n = 132
        self.ids = np.tile(np.arange(4), (n, 1))
        self.crops = np.zeros((n, 4, 32, 16, 3), np.uint8)
        self.crops[:, ::2] = [30, 55, 210]
        self.crops[:, 1::2] = [180, 20, 5]
        self.x = np.ones((n, 4, 199), np.float32)
        self.d = dict(
            u=np.zeros((n, 2), np.float32),
            p=np.tile(np.array([0.45, 0.35, 0.15, 0.05], np.float32), (n, 2, 1)),
            a=np.tile(np.eye(5, dtype=np.float32)[3], (n, 1)),
            valid=np.ones(n, bool),
            near=np.tile([True, True, False, False], (n, 1)),
        )
        self.session = Session()

    def refine(self):
        return refine(self.d, self.ids, self.crops, self.x, self.session)

    def test_stable_jerseys_correct_a_sustained_swap_on_both_channels(self):
        self.ids[50:80, :2] = [1, 0]
        before = self.d["p"].copy()
        out = self.refine()
        np.testing.assert_allclose(out["p"][65], before[65][:, [1, 0, 2, 3]], atol=1e-7)
        np.testing.assert_allclose(out["p"][10], before[10], atol=1e-7)
        np.testing.assert_array_equal(self.d["p"], before)
        np.testing.assert_array_equal(self.ids[65], [1, 0, 2, 3])
        for name in ("a", "u", "valid", "near"):
            self.assertIs(out[name], self.d[name])

    def test_pass_vote_requires_both_players_and_preserves_team_totals(self):
        self.d["a"][:70] = np.eye(5)[1]
        self.d["near"][100:] = ~self.d["near"][100:]
        self.ids[30:60, 1] = -1
        out = self.refine()["p"]
        self.assertEqual(out[12, 0].argmax(), 1)
        self.assertEqual(out[45, 0].argmax(), 0)
        self.assertEqual(out[110, 0].argmax(), 0)
        np.testing.assert_allclose(out[:, 1], self.d["p"][:, 1])
        for team in (slice(0, 2), slice(2, 4)):
            np.testing.assert_allclose(
                out[:, :, team].sum(-1), self.d["p"][:, :, team].sum(-1), atol=1e-6
            )

    def test_recurrent_setter_gets_block_support_within_valid_interval(self):
        self.d["a"][:] = np.eye(5)[2]
        self.d["valid"][80] = False
        self.d["p"][:, 1] = 0.25
        for t in (10, 20, 30, 40):
            self.d["u"][t, 0] = 0.99
            self.d["p"][t, 0] = [0, 1, 0, 0]
        out = self.refine()["p"]
        self.assertGreater(out[60, 1, 1], out[60, 1, 0])
        np.testing.assert_allclose(out[100, 1], 0.25)

    def test_motion_windows_stop_at_exclusions_and_changes_of_ends(self):
        self.d["valid"][40:44] = False
        self.d["near"][80:] = ~self.d["near"][80:]
        self.x[40:44] = 99
        self.refine()
        self.assertEqual([len(w) for w in self.session.windows], [96, 32])
        windows = np.concatenate(self.session.windows)
        self.assertEqual(windows.shape, (128, 19, 4, 200))
        self.assertEqual(windows.dtype, np.float32)
        np.testing.assert_array_equal(windows[:, 9, :, :-1], 1)
        np.testing.assert_array_equal(windows[39, 10:, :, :-1], 0)
        np.testing.assert_array_equal(windows[40, :9, :, :-1], 0)
        np.testing.assert_array_equal(windows[75, 10:, :, :-1], 0)
        np.testing.assert_array_equal(windows[76, :9, :, :-1], 0)
        np.testing.assert_array_equal(windows[76, 9, :, -1], [-1, -1, 1, 1])

    def test_missing_and_invalid_inputs(self):
        self.d["valid"].fill(False)
        self.ids.fill(-1)
        np.testing.assert_allclose(self.refine()["p"], self.d["p"], atol=1e-7)
        self.assertEqual(self.session.windows, [])
        self.ids[0, 0] = self.crops.shape[1]
        with self.assertRaises(ValueError):
            self.refine()
        self.ids[0, 0] = -1
        self.d["near"][42, 0] = False
        with self.assertRaises(ValueError):
            self.refine()


if __name__ == "__main__":
    unittest.main()
