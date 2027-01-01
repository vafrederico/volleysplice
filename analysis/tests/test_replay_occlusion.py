import unittest

import numpy as np

from analysis.contact_appearance import DESCRIPTOR_SHAPE, _roster_adjustment
from analysis.contact_identity import _gallery_cost, predict_tracks, recover_tracks
from analysis.contact_landmarks import track_views
from analysis.contact_occlusion import (
    drop_excursions, motion_cost, recurring_background, select_paths, stationary_background, window_ticks,
)
from analysis.replay_tracking_eval import (
    continuity, dropouts, holdouts, inputs, recent_overlap, recovery, similar_shirts, track,
)


def detection(x, y=200, h=100):
    return [x, y, x + 40, y + h, .95]


class ReplayOcclusionTests(unittest.TestCase):
    def test_round_trip_to_a_distant_teammate_does_not_displace_an_anchor(self):
        boxes = np.array([[detection(x)] for x in [0, 3, 210, 218, 20, 22, 400, 401]], np.float32)
        cost = np.zeros((8, 1, 1), np.float32)
        ids = np.zeros((8, 1), np.int32)
        np.testing.assert_array_equal(drop_excursions(boxes, cost, ids.copy())[:, 0],
                                      [0, 0, -1, -1, 0, 0, 0, 0])
        cost[2] = -2
        np.testing.assert_array_equal(drop_excursions(boxes, cost, ids.copy()), ids)

    def test_brief_glimpses_require_separate_background_votes(self):
        boxes = np.tile(np.array([detection(200)], np.float32), (801, 1, 1))
        boxes[..., 4] = .05
        crops = np.full((801, 1, 32, 16, 3), 91, np.uint8)
        valid = np.zeros((801, 1), bool)
        cuts = np.zeros(800, bool)
        valid[[0, 310, 320, 330, 340]] = True
        self.assertFalse(recurring_background(boxes, crops, valid, cuts)[0, 0])
        valid[[420, 530, 640]] = True
        self.assertTrue(recurring_background(boxes, crops, valid, cuts)[0, 0])

    def test_beach_and_fours_use_descriptors_after_a_cut(self):
        for players in (4, 8):
            with self.subTest(players=players):
                # The two near teammates change places across an ignored tick.
                # Their gallery crops are identical. Only the patches distinguish them.
                near = np.tile(np.arange(players) < players // 2, (8, 1))
                valid = np.ones(8, bool)
                valid[6] = False
                shape = (8, players + 1)  # padded detector slot
                boxes = np.zeros((*shape, 5), np.float32)
                marks = np.zeros((*shape, *DESCRIPTOR_SHAPE), np.float32)
                refs = []
                for p in range(players):
                    boxes[:, p] = detection(150 + 85*p, h=165 if near[0, p] else 80)
                    marks[:, p, :, p] = 2
                    refs.extend((t, p, boxes[t, p, :4]) for t in range(6))
                marks[7, :2] = marks[7, [1, 0]]
                data = dict(landmarks=marks, pose=np.ones((*shape, 17, 3), np.float32),
                            crops=np.full((*shape, 32, 16, 3), 110, np.uint8))

                def predict(enabled, anchors=refs):
                    return track(data, boxes, anchors, near, valid, (50, 50), None,
                                 filter_background=True, roster_appearance=enabled)[0]

                result = predict(True)
                np.testing.assert_array_equal(result[7, :2], [1, 0])
                np.testing.assert_array_equal(result[6], -1)
                np.testing.assert_array_equal(result[:6], np.tile(np.arange(players), (6, 1)))
                sparse = [ref for ref in refs if ref[0] < 4]
                np.testing.assert_array_equal(predict(True, sparse), predict(False, sparse))
                data["landmarks"] = None
                with self.assertRaisesRegex(ValueError, "--roster-appearance"):
                    predict(True)

    def test_roster_fit_uses_lower_body_cues_and_falls_back_by_side(self):
        # Identical shirts. The near teammates have distinct lower-body patches.
        # The far side has too few valid observations for one teammate.
        n = 8
        shape = (n, 4)
        features = np.zeros((*shape, *DESCRIPTOR_SHAPE), np.float32)
        features[:, 0, 5:] = 1
        features[:, 1, 5:] = -1
        features[6, :2] = features[6, [1, 0]]
        hist = np.ones((*shape, 128), np.float32)
        near = np.tile([True, True, False, False], (n, 1))
        active = np.ones(shape, bool)
        valid = np.ones(n, bool)
        valid[4] = False
        refs = np.array([(t, p, p) for t in range(6) for p in range(4) if (t, p) != (5, 3)])
        cost = _roster_adjustment(features, hist, refs, active, valid, near)
        self.assertLess(cost[6, 0, 1], cost[6, 0, 0])
        self.assertLess(cost[6, 1, 0], cost[6, 1, 1])
        np.testing.assert_array_equal(cost[:, :, 2:], 0)
        np.testing.assert_array_equal(cost[4], 0)
        features[4] = 100
        np.testing.assert_array_equal(cost, _roster_adjustment(features, hist, refs, active, valid, near))
        self.assertIsNone(_roster_adjustment(features, hist, refs, active, ~valid, near))

    def test_diagnostics_use_same_team_and_stop_at_invalid_history(self):
        boxes = np.tile(np.array([detection(100), detection(300), detection(500)], np.float32),
                        (4, 1, 1))
        # Overlap at the first tick, but only one plausible predecessor.
        boxes[0, 1] = detection(126)
        near = np.tile([True, True, False], (4, 1))
        crops = np.full((4, 3, 32, 16, 3), 100, np.uint8)
        crops[3, 1] = 120
        targets = np.array([[3, 3, 3], [0, 1, 2], [0, 1, 2]])
        np.testing.assert_array_equal(similar_shirts(crops, near, targets), [True, True, False])
        valid = np.ones(4, bool)
        self.assertTrue(recent_overlap(boxes, near, valid, targets)[0])
        valid[1] = False
        self.assertFalse(recent_overlap(boxes, near, valid, targets).any())

    def test_background_requires_distant_matching_pixels_in_one_period(self):
        boxes = np.tile(np.array([detection(100), detection(300), detection(500),
                                  detection(700)], np.float32), (1201, 1, 1))
        boxes[:, :3, 4] = .18
        crops = np.zeros((len(boxes), 4, 32, 16, 3), np.uint8)
        crops[:, [0, 1, 3]] = 125
        valid = np.zeros(boxes.shape[:2], bool)
        valid[::300] = True
        # Same geometry, but the second box contains a different person.
        crops[600, 1] = 225
        cuts = np.zeros(len(boxes) - 1, bool)
        mask = recurring_background(boxes, crops, valid, cuts)
        np.testing.assert_array_equal(mask[600], [True, False, False, False])
        # Short edge jitter can use the fixed match, never another jitter tick.
        valid[601:604, 0] = True
        crops[601:604, 0] += 20
        mask = recurring_background(boxes, crops, valid, cuts)
        np.testing.assert_array_equal(mask[600:604, 0], [True, True, True, False])
        cuts[599] = True
        self.assertFalse(recurring_background(boxes, crops, valid, cuts).any())

    def test_filter_precedes_assignment_without_motion_and_respects_anchors(self):
        boxes = np.tile(np.array([detection(100), detection(450)], np.float32), (1201, 1, 1))
        boxes[:, 0, 4] = .2
        crops = np.full((len(boxes), 2, 32, 16, 3), 100, np.uint8)
        near = np.tile([True, False], (len(boxes), 1))
        anchors = [(0, p, boxes[0, p, :4]) for p in range(2)]
        ticks = np.ones(len(boxes), bool)
        plain, _ = predict_tracks(boxes, crops, anchors, 2, near=near)
        filtered, _ = predict_tracks(boxes, crops, anchors, 2, near=near, background_ticks=ticks)
        np.testing.assert_array_equal(filtered[0], [0, 1])
        self.assertTrue((plain[1:] == 0).any())
        self.assertFalse((filtered[1:] == 0).any())
        self.assertTrue((filtered[1:] == 1).any())

    def test_only_filtered_ticks_consult_second_roster_view(self):
        appearance = np.array([[[1., 0.]], [[0., 1.]], [[1., 0.]]], np.float32)
        refs = [(0, 0, 0), (1, 0, 0), (2, 0, 1)]
        cost = _gallery_cost(appearance, None, refs, np.zeros((3, 2), bool),
                             np.ones((3, 1), bool), filtered=np.array([True, False, False]))
        np.testing.assert_allclose(cost[:, 0, 0], [.1, 0., 0.])
        np.testing.assert_allclose(cost[:, 0, 1], [0., 1., 0.])

    def test_asymmetric_window_uses_before_then_after_in_seconds(self):
        window = window_ticks((5., 2.5))
        self.assertEqual(window, (50, 25))
        for values in ((0., 1.), (2.5, -1.), (.15, 5.), (1., np.inf), (np.nan, 1.)):
            with self.assertRaises(ValueError):
                window_ticks(values)
        boxes = np.tile(np.array([[detection(125)]], np.float32), (61, 1, 1))
        ids = np.full((61, 1), -1, np.int32)
        ids[:3] = 0
        forward = motion_cost(boxes, ids, window)
        reverse = motion_cost(boxes, ids[::-1], window)[::-1]
        self.assertLess(forward[52, 0, 0], 0)
        self.assertLess(reverse[27, 0, 0], 0)
        np.testing.assert_array_equal(forward[53:], 0)
        np.testing.assert_array_equal(reverse[28:], 0)
        np.testing.assert_array_equal(forward, motion_cost(boxes, ids[::-1], window[::-1])[::-1])

    def test_sixes_refines_each_view_and_preserves_ignored_ticks(self):
        ticks = 28
        near = np.tile(np.arange(12) < 6, (ticks, 1))
        valid = np.ones(ticks, bool)
        valid[14:16] = False
        boxes = np.zeros((ticks, 12, 5), np.float32)
        crops = np.zeros((ticks, 12, 32, 16, 3), np.uint8)
        pose = np.zeros((ticks, 12, 17, 3), np.float32)
        marks = np.zeros((ticks, 12, *DESCRIPTOR_SHAPE), np.float32)
        anchors = []
        for t in range(ticks):
            for p in range(12):
                j = (t+p) % 12
                boxes[t, j] = detection(130 + 125*(p % 6), h=175 if p < 6 else 85)
                crops[t, j] = [30 + 15*p, 220 - 15*p, 100]
                if t in (2, 24):
                    anchors.append((t, p, boxes[t, j, :4]))
        first, second, _ = track_views(boxes, crops, pose, anchors, near, marks, valid=valid,
                                       templates=True, motion_window=(25, 50))
        for ids in first, second:
            np.testing.assert_array_equal(ids[~valid], -1)
            for t in (2, 24):
                np.testing.assert_array_equal(ids[t], (t+np.arange(12)) % 12)
            for row in ids:
                self.assertEqual(len(set(row[row >= 0])), (row >= 0).sum())
        with self.assertRaisesRegex(ValueError, "six players"):
            track_views(boxes, crops, pose, anchors, ~np.ones_like(near), marks, motion_window=(50, 25))
        with self.assertRaisesRegex(ValueError, "six players"):
            track_views(boxes, crops, pose, anchors, ~np.ones_like(near), marks, sixes_appearance=True)

        # With sparse examples both views must keep exactly the prior result.
        fallback = track_views(boxes, crops, pose, anchors, near, marks, valid=valid,
                               motion_window=(25, 50), sixes_appearance=True)
        np.testing.assert_array_equal(fallback, (first, second))

    def test_three_second_dropout_includes_exactly_thirty_missing_ticks(self):
        boxes = np.tile(np.array([[detection(100)]], np.float32), (32, 1, 1))
        masked, probes = dropouts(boxes, np.zeros(32, int), [], gap=30)
        np.testing.assert_array_equal(masked[1:-1], 0)
        np.testing.assert_array_equal(masked[[0, -1]], boxes[[0, -1]])
        ids = np.where(masked[..., 4] > 0, 0, -1)
        self.assertEqual(recovery(ids, probes, gap=30)["recovered"], 1)

    def test_inclusive_rallies_and_half_open_ignored_frames(self):
        players = list("ABCDEFGH")
        roster = dict(players=players, anchors=[[0, "A", detection(100)[:4]]],
                      sides=[[0, players[:4]]], ignored=[[6, 9]])
        meta = dict(fps=30, frames=24, rallies=[[1, 12], [15, 20]])
        *_, periods = inputs({"boxes": np.zeros((8, 8, 5))}, roster, meta)
        np.testing.assert_array_equal(periods >= 0, [0, 1, 0, 1, 1, 1, 1, 0])
        self.assertNotEqual(periods[1], periods[3])
        self.assertEqual(periods[3], periods[4])
        self.assertNotEqual(periods[4], periods[5])

    def test_stationary_background_requires_repeated_suspicious_detections(self):
        boxes = np.tile(np.array([detection(0), detection(300), detection(600),
                                  detection(800)], np.float32), (121, 1, 1))
        # A person at the image edge, a weak equipment detection, a standing
        # full-body player and a moving player with low detector confidence.
        boxes[:, [1, 3], 4] = .20
        boxes[:, 3, :4:2] -= np.arange(len(boxes))[:, None] * 2
        valid = np.ones(boxes.shape[:2], bool)
        cuts = np.zeros(len(boxes)-1, bool)
        np.testing.assert_array_equal(stationary_background(boxes, valid, cuts)[60],
                                      [True, True, False, False])
        cuts[::40] = True
        self.assertFalse(stationary_background(boxes, valid, cuts).any())
        self.assertFalse(stationary_background(boxes, ~valid, cuts).any())

    def test_damped_motion_survives_gap_then_expires_in_both_directions(self):
        boxes = np.zeros((30, 2, 5), np.float32)
        ids = np.full((30, 1), -1, np.int32)
        ids[:3] = 0
        for t in range(3):
            boxes[t, 0] = detection(100 + 12*t)
        boxes[3:] = [detection(124), detection(205)]
        cost = motion_cost(boxes, ids)
        self.assertLess(cost[15, 1, 0], cost[15, 0, 0])
        self.assertLess(cost[27, 1, 0], 0)
        np.testing.assert_array_equal(cost[28:], 0)
        np.testing.assert_allclose(motion_cost(boxes[::-1], ids[::-1]), cost[::-1])

    def test_overlap_does_not_replace_the_last_clear_velocity(self):
        boxes = np.zeros((12, 2, 5), np.float32)
        ids = np.tile([0, 1], (12, 1))
        for t in range(3):
            boxes[t] = [detection(100 + t*15), detection(220 - t*15)]
        boxes[3:11] = [detection(157), detection(158)]
        boxes[11] = [detection(215), detection(106)]
        ids[11] = -1
        cost = motion_cost(boxes, ids)
        self.assertLess(cost[11, 0, 0], cost[11, 1, 0])
        self.assertLess(cost[11, 1, 1], cost[11, 0, 1])

    def test_path_selection_rejects_new_swaps_and_repairs_short_excursions(self):
        boxes = np.tile(np.array([detection(100), detection(400)], np.float32), (12, 1, 1))
        cost = np.full((12, 2, 2), .3, np.float32)
        sane = np.tile([0, 1], (12, 1))
        swapped = sane.copy()
        swapped[3:6] = [1, 0]
        swapped[8:10] = [1, 0]
        for a, b in ((sane, swapped), (swapped, sane)):
            np.testing.assert_array_equal(select_paths(boxes, cost, a, b), sane)

    def test_real_slots_only_and_resets_at_ignored_ticks_and_side_changes(self):
        n = 52
        boxes = np.zeros((n, 8, 5), np.float32)
        crops = np.zeros((n, 8, 32, 16, 3), np.uint8)
        near = (np.arange(n)[:, None] < 30) == (np.arange(8) < 4)
        valid = np.ones(n, bool)
        valid[26:28] = False
        anchors = []
        for t in range(n):
            for p in range(8):
                slot = (p+t) % 8
                boxes[t, slot] = detection(160 + 160*(p % 4), h=180 if near[t, p] else 80)
                crops[t, slot] = [25 + 25*p, 200 - 25*p, 30 + p*5]
                if t in (2, 33):
                    anchors.append((t, p, boxes[t, slot, :4]))
            if 8 <= t < 20:
                boxes[t, t % 8] = 0
        ids, tracks = predict_tracks(boxes, crops, anchors, 8, near=near, motion_ticks=valid)
        np.testing.assert_array_equal(ids[8:20, 0], -1)
        np.testing.assert_array_equal(tracks[8:20, 0], 0)
        np.testing.assert_array_equal(ids[~valid], -1)
        np.testing.assert_array_equal(tracks[~valid], 0)
        for t in (2, 20, 28, 33):
            np.testing.assert_array_equal(ids[t], (np.arange(8)+t) % 8)
        for row in ids:
            self.assertEqual(len(set(row[row >= 0])), (row >= 0).sum())
        with self.assertRaisesRegex(ValueError, "four or eight players"):
            predict_tracks(boxes, crops, [], 6, near=near[:, :6], motion_ticks=valid)

    def test_beach_tracks_with_five_second_windows(self):
        n = 115
        near = np.tile(np.arange(4) < 2, (n, 1))
        valid = np.ones(n, bool)
        valid[62] = False
        anchors = []
        boxes = np.zeros((n, 4, 5), np.float32)
        crops = np.zeros((n, 4, 32, 16, 3), np.uint8)
        for t in range(n):
            for p in range(4):
                slot = (t+p) % 4
                boxes[t, slot] = detection(100 + 180*p, h=180 if near[t, p] else 80)
                crops[t, slot] = [35 + 40*p, 200 - 40*p, 25 + 5*p]
                if t in (2, 70):
                    anchors.append((t, p, boxes[t, slot, :4]))
        ids, tracks = predict_tracks(boxes, crops, anchors, 4, near=near, motion_ticks=valid,
                                     window=window_ticks((5., 5.)))
        np.testing.assert_array_equal(ids[~valid], -1)
        np.testing.assert_array_equal(tracks[~valid], 0)
        for t in (2, 57, 70, 110):
            np.testing.assert_array_equal(ids[t], (np.arange(4)+t) % 4)

    def test_holdout_excludes_whole_lineup_and_ambiguous_targets(self):
        boxes = np.tile(np.array([detection(100), detection(300)], np.float32), (9, 1, 1))
        anchors = [(t, p, boxes[t, p, :4].copy()) for t in (0, 3, 6) for p in range(2)]
        boxes[3, 1] = boxes[3, 0]
        folds = list(holdouts(anchors, boxes, np.ones(9, bool)))
        self.assertEqual(sum(len(t) for _, (t, _, _) in folds), 4)
        for train, (t, _, _) in folds:
            self.assertNotIn(3, t)
            self.assertFalse(set(t).intersection(a[0] for a in train))

    def test_short_exclusion_also_blocks_interpolation_on_either_side(self):
        boxes = np.tile(np.array([[detection(100)]], np.float32), (5, 1, 1))
        ids = np.array([[0], [-1], [0], [-1], [0]])
        valid = np.array([True, True, False, True, True])
        tracks = recover_tracks(boxes, ids, near=np.ones_like(ids, bool), valid_ticks=valid)
        np.testing.assert_array_equal(tracks[1:4], 0)
        self.assertEqual(ids[2, 0], 0)

    def test_swap_counts_once_and_never_across_rallies(self):
        boxes = np.tile(np.array([detection(100), detection(400)], np.float32), (6, 1, 1))
        boxes[2:4] = boxes[2:4, ::-1].copy()
        measured = np.ones((6, 2), bool)
        score = continuity(boxes, measured, np.array([0, 0, 0, 0, 1, 1]))
        self.assertEqual((score["swaps"], score["jumps"], score["transitions"]), (1, 2, 8))
        measured[1] = False
        score = continuity(boxes, measured, np.array([0, 0, 0, 0, 1, 1]))
        self.assertEqual((score["swaps"], score["distant_returns"]), (0, 2))

    def test_dropout_follows_moving_boxes_across_slot_reordering(self):
        boxes = np.zeros((42, 2, 5), np.float32)
        ids = np.empty((42, 2), np.int32)
        for t in range(42):
            ids[t] = [t % 2, 1 - t % 2]
            boxes[t, ids[t]] = [detection(100 + 3*t), detection(380)]
        periods = np.zeros(42, int)
        masked, probes = dropouts(boxes, periods, [(32, 0, [])])
        self.assertEqual(probes, [(0, 0, 1)])
        np.testing.assert_array_equal(masked[np.arange(1, 11), ids[1:11, 0]], 0)
        np.testing.assert_array_equal(masked[np.arange(42), ids[:, 1]], boxes[np.arange(42), ids[:, 1]])
        self.assertEqual(recovery(ids, probes)["recovered"], 1)
        ids[11] = [0, 1]
        self.assertEqual(recovery(ids, probes)["changed"], 1)
        ids[11] = [-1, -1]
        self.assertEqual(recovery(ids, probes)["unassigned"], 1)
        periods[6:] = -1
        self.assertEqual(dropouts(boxes, periods, [])[1], [])
        periods[:] = 0
        boxes[3, 0] = boxes[3, 1]
        self.assertEqual(dropouts(boxes, periods, [(32, 0, [])])[1], [])
