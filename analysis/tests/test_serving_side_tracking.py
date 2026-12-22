import unittest
from unittest.mock import patch

import numpy as np

from analysis.serving_side_formation import features_from_players
from analysis.serving_side_tracking import (
    augment, confidence_calls, crossfit, recording_features, recover, review_only_ball,
)


class TrackingTest(unittest.TestCase):
    def test_pose_extent_and_excluded_predecessor(self):
        # One player at the image center, including an overlapping duplicate.
        ticks = np.arange(0, 71, 5)
        grid = np.zeros((len(ticks), 5, 24, 56), dtype="f")
        grid[:, 0] = -10
        grid[:, 0, 12, 27:29] = 2
        grid[:, 3:5, 12, 27:29] = 1
        grid[:, 1, 12, 28] = -1
        out = features_from_players([3., 3.], ticks, grid, [(0, 8), (3., 3.5)])
        self.assertEqual(out.shape, (2, 288))
        self.assertEqual(list(out[0, :144:36]), [1., 1., 1., 1.])
        self.assertFalse(out[1].any())
        with self.assertRaises(ValueError):
            features_from_players([3.], ticks, grid, [(0, 3.)])

    def test_ranks_keep_ties_and_ignore_scale(self):
        x = np.array([[2, 5], [3, 5], [4, 5]])
        z = recording_features(x)
        np.testing.assert_allclose(z[:, 2:], recording_features(2*x + 3)[:, 2:])
        np.testing.assert_array_equal(z[:, 3], 0.)
        with self.assertRaises(ValueError):
            recording_features(np.array([[np.nan]]))

    def test_acceptance_requires_votes_direction_and_verifier(self):
        near = np.array([[.8, .6, .6], [.3, .2, .1], [.6, .7, .4],
                         [.8, .7, .9], [.8, .6, .6], [.9, .9, .6]])
        decisions = np.array([[1, 1, -1], [0, -1, 0], [1, 1, -1],
                              [1, -1, -1], [1, 1, 1], [1, -1, 1]])
        p = np.array([.95, .04, .99, .99, .01, .94])
        np.testing.assert_array_equal(augment(near, decisions, p), [1, 0, -1, -1, 1, -1])
        np.testing.assert_array_equal(augment(near, decisions, p, veto=True), [1, 0, -1, -1, -1, -1])
        np.testing.assert_array_equal(augment(near, decisions), [1, 0, -1, -1, 1, 1])
        with self.assertRaises(ValueError):
            augment(near, 1 - decisions, p)

    def test_recovery_and_disagreement_priority(self):
        players = [-1, -1, -1, 0, 0, 0, 1, 1, 1]
        combined = [-1, 0, 1] * 3
        np.testing.assert_array_equal(recover(players, combined), [-1, 0, 1, 0, 0, 0, 1, 1, 1])
        np.testing.assert_array_equal(recover(players, combined, prefer_combined=True),
                                      [-1, 0, 1, 0, 0, 1, 1, 0, 1])
        for bad in (combined[:-1], [combined], [2] * len(players)):
            with self.assertRaises(ValueError):
                recover(players, bad)

    def test_joint_confidence_and_second_window_only_on_reviews(self):
        primary = confidence_calls([.125, .8, .6, .4, .5], [.875, .8, .75, .75, .75])
        fallback = confidence_calls([.9, .1, .9, .1, .5], .875)
        np.testing.assert_array_equal(primary, [0, 1, -1, -1, -1])
        np.testing.assert_array_equal(recover(primary, fallback), [0, 1, 1, 0, -1])
        for invalid in ([[.8], [.9]], [.8], np.nan, .4, 1.1):
            with self.assertRaises(ValueError):
                confidence_calls([.6, .4], invalid)

    def test_only_reviewed_ball_windows_contribute_to_new_ranks(self):
        rows = [dict(recordingIndex=rec, sourceGroup=group, label=i % 2)
                for i, (rec, group) in enumerate(zip("aaabccc", "xxxxyyy", strict=True))]
        player = np.arange(14).reshape(7, 2)
        ball = np.array([[2., 8.], [3., 9.], [4., 10.], [1., 11.], [4., 1.], [5., 2.], [6., 3.]])
        allowed = np.array([True] * 6 + [False])
        cuts = {"x": {"coverage": .875}}
        with patch("analysis.serving_side_tracking.fit") as mock_fit:
            score = mock_fit.return_value.near
            score.side_effect = [np.array([.875, .2]), np.array([.125])]
            calls = review_only_ball(rows, [-1, 0, -1, -1, 1, 0, 1], player, ball, allowed,
                                     cuts, training_ball=ball + 5)
        np.testing.assert_array_equal(calls, [1, 0, -1, 0, 1, 0, 1])
        mock_fit.assert_called_once()
        training, labels, groups = mock_fit.call_args.args
        np.testing.assert_array_equal(training[0], player[4:6])
        np.testing.assert_array_equal(training[1], ball[4:6] + 5)
        np.testing.assert_array_equal(labels, [0, 1])
        np.testing.assert_array_equal(groups, ["y", "y"])
        np.testing.assert_array_equal(score.call_args_list[0].args[0], [[0, 1, 2, -.25], [4, 5, 4, .25]])
        np.testing.assert_array_equal(score.call_args_list[1].args[0], [[6, 7, 1, 0]])

    def test_folds_and_train_permissions(self):
        labels = np.arange(144) % 2
        groups = np.repeat(np.arange(6), 24)
        x = np.column_stack((labels * 2 - 1, np.sin(np.arange(len(labels)))))
        allowed = np.arange(144) % 7 != 0

        def trial(target):
            rows = [dict(label=int(y), sourceGroup=str(s)) for y, s in zip(target, groups)]
            return crossfit(rows, [x], allowed)

        p, calls, cuts, model = trial(labels)
        confidence = np.maximum(p[allowed], 1 - p[allowed])
        for key, q in (("coverage", .2), ("coverage85", .15), ("coverage90", .1)):
            self.assertEqual(cuts["refit"][key], np.quantile(confidence, q))
        self.assertTrue(np.array_equal(calls, labels))
        other = trial(np.where(allowed, labels, 1 - labels))
        np.testing.assert_array_equal(other[0], p)
        np.testing.assert_array_equal(other[1], calls)
        np.testing.assert_array_equal(other[-1].weights, model.weights)
        self.assertEqual(cuts, other[2])
        # Changing a whole source cannot change its predictions or thresholds.
        changed = trial(np.where(groups == 1, 1 - labels, labels))
        np.testing.assert_array_equal(changed[0][groups == 1], p[groups == 1])
        self.assertEqual(cuts["1"], changed[2]["1"])
