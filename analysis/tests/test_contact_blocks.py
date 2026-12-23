import unittest

import numpy as np

from analysis.contact_blocks import decode


class BlockTests(unittest.TestCase):
    def setUp(self):
        self.players = list("ABCD")
        self.x = np.zeros((25, 4, 199), np.float32)
        self.stream = dict(
            u=np.zeros((25, 2), np.float32),
            p=np.zeros((25, 2, 4), np.float32),
            near=np.tile([True, True, False, False], (25, 1)),
            valid=np.ones(25, bool),
        )
        self.stream["p"][:, 1] = [0.6, 0, 0.28, 0.12]
        self.stream["u"][7, 1] = 0.8
        self.x[:, :, 0] = 1
        self.x[7, :, 9] = 4
        self.x[7, :, 112] = -3
        self.x[7, :, 151] = 4
        self.events = [dict(action="attack", actor="A", frame=18)]

    def predict(self, fps=30):
        return decode(self.events, self.stream, self.players, fps, self.x)

    def test_replaces_overlapping_prediction_on_opposite_team(self):
        self.events.append(dict(action="block", actor="D", frame=18, score=0.99))
        rows = self.predict()
        self.assertEqual([(r["actor"], r["frame"]) for r in rows], [("A", 18), ("C", 21)])
        self.assertEqual(rows[1]["action"], "block")
        self.assertEqual(rows[1]["alternative"], "D")
        self.assertAlmostEqual(rows[1]["actorScore"], 0.7)
        self.assertAlmostEqual(rows[1]["alternativeScore"], 0.3)
        self.assertEqual(self.events[1]["actor"], "D")
        self.events = [dict(action="attack", actor="A", frame=36)]
        self.stream["u"][9, 1] = 0.9
        self.assertEqual(self.predict(60)[1]["frame"], 48)

    def test_interruption_or_side_change_ends_window(self):
        self.stream["near"][7:] ^= True
        self.assertEqual(self.predict(), self.events)
        self.stream["near"][7:] ^= True
        self.stream["valid"][7] = False
        self.assertEqual(self.predict(), self.events)

    def test_dig_requires_outgoing_path(self):
        self.events.append(dict(action="pass", actor="D", frame=39))
        self.assertEqual(self.predict(), self.events)
        self.x[7, 2, 163] = 4
        self.assertEqual(self.predict()[1]["action"], "block")

    def test_rebound_must_be_contiguous(self):
        self.events.append(dict(action="pass", actor="B", frame=39))
        self.stream["u"][7, 1] = 0.5
        self.assertEqual(self.predict()[1]["actor"], "C")
        self.stream["valid"][11] = False
        self.assertEqual(self.predict(), self.events)
        self.stream["valid"][11] = True
        self.events[1]["action"] = "serve"
        self.assertEqual(self.predict(), self.events)

    def test_overlap_prefers_consistent_airborne_track(self):
        self.x[4:7, 2, 0] = 0
        self.x[8:10, 2, 0] = 0
        row = self.predict()[1]
        self.assertEqual((row["actor"], row["alternative"]), ("D", "C"))
        self.assertAlmostEqual(row["actorScore"], 0.3)

    def test_strong_isolated_block_survives(self):
        self.events = [
            dict(action="block", actor="D", frame=6, score=0.89),
            dict(action="block", actor="C", frame=42, score=0.9),
        ]
        self.assertEqual(self.predict(), self.events[1:])

    def test_terminal_tick_and_empty_input(self):
        self.events = [dict(action="attack", actor="B", frame=72)]
        self.stream["u"][24, 1] = 0.99
        self.assertEqual([row["frame"] for row in self.predict()], [72, 72])
        self.events = []
        self.assertEqual(self.predict(), [])
        with self.assertRaises(ValueError):
            self.predict(24)
