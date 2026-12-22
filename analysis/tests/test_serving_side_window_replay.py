from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from analysis import serving_side_window_replay as replay


class WindowReplayTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.auto = root / "starts"
        self.auto.mkdir()
        self.peaks = root / "test-ball.npz"
        self.rows = [dict(recordingIndex=key, sourceGroup=group, label=y)
                     for key, group, y in (("test", "held", 1), ("test", "held", 1),
                                           ("other", "held", 0), ("one", "train", 0),
                                           ("two", "train", 1), ("forbidden", "train", 0))]
        self.tasks = {"test": dict(group="held", rows=[(0, 5, 0, 10), (1, 7.1, 0, 10)])}
        self.player = np.arange(12).reshape(6, 2)
        self.ball = self.player + 20
        self.allowed = np.array([True] * 5 + [False])
        self.cuts = {"held": {"coverage": .9}}
        np.savez(self.auto / "test.npz", rows=[[1., 0., 10.], [4.9, 0., 10.], [7., 0., 10.]],
                 ticks=[], raw=[], total=4)

    def prepare(self, fit):
        fit.return_value.near.return_value = np.array([.5, .5, .99])
        with patch.object(replay, "features_from_players", return_value=np.arange(3)[:, None]):
            return replay.prepare_replay(self.rows, self.tasks, self.auto, self.player,
                                         self.allowed, self.cuts)

    @patch.object(replay, "fit")
    def test_standalone_scores_include_all_starts_before_any_player_overrides(self, fit):
        p = self.prepare(fit)
        np.savez(self.peaks, ticks=np.arange(1, 99), peaks=np.zeros((98, 12, 3)))
        fit.return_value.near.return_value = np.array([.9, .1, .5])
        with patch.object(replay, "features_from_peaks", return_value=np.arange(3.)[:, None]) as f:
            ((rec, near, _, _),) = replay.replay_joint_scores(
                p, self.ball, self.peaks.parent, window=(0, 20), offset=5)
        self.assertEqual(f.call_args.kwargs["offset"], 5)
        np.testing.assert_array_equal(rec.matched, [1, 2])
        self.assertEqual(rec.calls[2], 1)
        np.testing.assert_array_equal(replay.confidence_calls(near, .9), [1, 0, -1])

    @patch.object(replay, "fit")
    def test_ranks_include_unmatched_eligible_candidates_and_recovery_keeps_player_calls(self, fit):
        p = self.prepare(fit)
        ticks = np.arange(1, 99)
        np.savez(self.peaks, ticks=ticks, peaks=np.zeros((len(ticks), 12, 3)))
        near = fit.return_value.near
        near.side_effect = [np.array([.5, .99, .01]), np.array([.5, .5])]
        with patch.object(replay, "features_from_peaks", return_value=np.array([[0.], [1.], [2.]])) as f:
            result = replay.evaluate_replay(p, self.ball, self.cuts, self.peaks.parent,
                                            window=(-20, 20), offset=-5,
                                            reference={"full": np.array([1, -1, 0, 0, 0, 0])})
            self.assertEqual(f.call_args.kwargs["offset"], -5)
            self.assertEqual(f.call_args.kwargs["window"], (-20, 20))
        self.assertEqual(result["candidates"], 4)
        self.assertEqual(result["validCandidates"], 3)
        self.assertEqual(result["matched"], 2)
        self.assertEqual(result["players"]["reviewed"], 1)
        self.assertEqual(result["full"]["correct"], 2)
        self.assertEqual(result["changedDecisions"]["full"], 1)
        self.assertEqual(result["selective"]["reviewed"], 1)
        # The first automatic start has no reference. Its evidence must still
        # contribute to both recovery ranks before matching for reporting.
        full, selective = [c.args[0] for c in near.call_args_list[1:]]
        np.testing.assert_allclose(full[:, -1], [-1 / 3, 0, 1 / 3])
        np.testing.assert_allclose(selective[:, -1], [-.25, .25])
        np.testing.assert_allclose(selective[:, :2], full[:2, :2])
        for call in fit.call_args_list:
            np.testing.assert_array_equal(call.args[0][0], self.player[3:5])
        np.testing.assert_array_equal(fit.call_args.args[0][1], self.ball[3:5])

    @patch.object(replay, "fit")
    def test_missing_legal_peak_for_unmatched_candidate_is_an_error(self, fit):
        p = self.prepare(fit)
        ticks = np.arange(1, 99)
        ticks = ticks[ticks != 10]
        np.savez(self.peaks, ticks=ticks, peaks=np.zeros((len(ticks), 12, 3)))
        with self.assertRaisesRegex(ValueError, "Missing a legal"):
            replay.evaluate_replay(p, self.ball, self.cuts, self.peaks.parent)


if __name__ == "__main__":
    unittest.main()
