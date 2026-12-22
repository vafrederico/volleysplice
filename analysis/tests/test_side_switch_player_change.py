import json
import unittest

import numpy as np

from analysis.side_switch_player_change import (
    FEATURES,
    TrainingGame,
    fit_player_change,
    player_gaps,
    predict_player_changes,
)
from analysis.side_switch_training_policy import SideSwitchTrainingPolicyError
from analysis.side_switch_v6 import V6Model


def rally_sequence(switch=True):
    """Two doubles teams, one constant detector distractor and changing slot order."""
    boxes = np.zeros((800, 5, 5), np.float32)
    crops = np.zeros((800, 5, 32, 16, 3), np.uint8)
    rallies = [(10 * i + 3, 10 * i + 7) for i in range(8)]
    colors = [(30, 40, 210), (40, 170, 80), (230, 80, 15), (230, 230, 230)]
    for t in range(len(boxes)):
        for player, color in enumerate(colors):
            near = (player < 2) != (switch and t >= 400)
            bottom = 445 if near else 330
            slot = (player + t // 5) % 4
            x = 240 if (player + t // 100) % 2 else 570
            boxes[t, slot] = (x, 230, x + 50, bottom, .95)
            crops[t, slot] = color
        boxes[t, 4] = (40, 200, 55, 220, .99)
    return boxes, crops, rallies


class PlayerChangeTest(unittest.TestCase):
    def test_side_change_survives_rotations_and_serialization(self):
        gaps = player_gaps(*rally_sequence())
        steady = player_gaps(*rally_sequence(switch=False))
        self.assertEqual([r["gapIndex"] for r in gaps], [1, 2, 3, 4, 5])
        model = fit_player_change([
            TrainingGame("synthetic-change", gaps, [40]),
            TrainingGame("synthetic-rotation", steady, []),
        ])
        payload = json.loads(json.dumps(model.to_dict(), allow_nan=False))
        copy = V6Model.from_dict(payload, expected_names=FEATURES)
        predictions = predict_player_changes(copy, gaps)
        self.assertEqual(predictions, predict_player_changes(model, gaps))
        self.assertEqual([row["transitionTime"] for row in predictions], [40])
        self.assertEqual(predict_player_changes(copy, steady), [])
        self.assertEqual(predict_player_changes(copy, []), [])

    def test_no_observations_or_insufficient_context(self):
        boxes, crops, rallies = rally_sequence()
        self.assertEqual(player_gaps(boxes, crops, rallies[:3]), [])
        # Include the last sample in the three-second post-rally context.
        boxes[300:401] = 0
        self.assertNotIn(3, [row["gapIndex"] for row in player_gaps(boxes, crops, rallies)])
        boxes[:] = 0
        self.assertEqual(player_gaps(boxes, crops, rallies), [])

    def test_ignored_span_breaks_gallery_and_rally_context(self):
        boxes, crops, rallies = rally_sequence()
        rows = player_gaps(boxes, crops, rallies, ignored=[(39, 41)])
        self.assertEqual([row["gapIndex"] for row in rows], [1, 5])
        crops[390:] = 0
        boxes[390:] = 0
        self.assertEqual(player_gaps(boxes, crops, rallies, ignored=[(39, 41)]), rows[:1])

    def test_sparse_input_matches_decimated_cache(self):
        boxes, crops, rallies = rally_sequence()
        self.assertEqual(
            player_gaps(boxes, crops, rallies),
            player_gaps(boxes[::5], crops[::5], rallies, sample_hz=2),
        )

    def test_rejects_bad_times_and_grid(self):
        boxes, crops, rallies = rally_sequence()
        for invalid in [[(1, 3), (2, 4)], [(0, 81)], [(0, np.nan)], [(3, 3)]]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                player_gaps(boxes, crops, invalid)
        with self.assertRaises(ValueError):
            player_gaps(boxes, crops[:-1], rallies)
        with self.assertRaises(ValueError):
            player_gaps(boxes, crops, rallies, sample_hz=3)

    def test_fit_exclusion_precedes_training(self):
        with self.assertRaises(SideSwitchTrainingPolicyError):
            fit_player_change([TrainingGame("beach-source-02", [], [])])
