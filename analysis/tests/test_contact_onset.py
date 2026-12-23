import unittest

import numpy as np

from analysis.contact_onset import refine


class OnsetTests(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((40, 4, 199), np.float32)
        self.scene = np.zeros((40, 88), np.float32)
        self.d = dict(
            near=np.tile([True, True, False, False], (40, 1)),
            valid=np.ones(40, bool),
            u=np.zeros((40, 2), np.float32),
            a=np.zeros((40, 5), np.float32),
            p=np.zeros((40, 2, 4), np.float32),
        )
        self.events = [dict(actor="A", action="attack", frame=6)]

    def predict(self, fps=30):
        return refine(self.events, self.d, list("ABCD"), fps, self.x, self.scene)

    def candidate(self, t):
        self.d["u"][t, 0] = 0.3
        self.d["a"][t, 1] = 0.97
        self.d["p"][t, 0] = [0, 0, 0.97, 0.03]
        self.scene[t + 1, -5] = 2
        self.scene[t, -15:-11] = 2

    def test_two_onset_cues_recover_a_dig(self):
        self.candidate(7)
        result = self.predict()
        self.assertEqual(len(result), 2)
        self.assertEqual((result[1]["actor"], result[1]["frame"]), ("C", 21))
        self.assertEqual(result[1]["alternative"], "D")
        self.assertEqual(result[1]["action"], "pass")
        self.assertAlmostEqual(result[1]["score"], 0.3)
        self.scene[8, -5] = 0
        self.assertEqual(self.predict(), self.events)
        self.scene[7, -22:-15] = 2
        self.events[0]["frame"] = 12
        self.assertEqual(self.predict(60)[1]["frame"], 42)

    def test_sound_cannot_choose_weaker_peak(self):
        self.candidate(6)
        self.candidate(9)
        self.d["u"][9, 0] = 0.6
        self.scene[9:] = 0
        self.assertEqual(self.predict(), self.events)

    def test_recovery_respects_boundaries_and_blocks(self):
        self.candidate(7)
        self.d["valid"][5] = False
        self.assertEqual(self.predict(), self.events)
        self.d["valid"][5] = True
        self.d["near"][5:] ^= True
        self.assertEqual(self.predict(), self.events)
        self.d["near"][5:] ^= True
        self.events.append(dict(actor="C", action="block", frame=9))
        self.assertEqual(self.predict(), self.events)

    def test_reception_shift_requires_same_actor_and_ball_turn(self):
        self.events[0]["action"] = "serve"
        self.events.append(dict(actor="C", action="pass", frame=45))
        self.d["u"][15, 0] = 0.99
        self.candidate(10)
        self.x[10, 2, 163] = 2
        self.assertEqual(self.predict(), self.events)
        self.x[10, 2, 175] = 2
        self.assertEqual([e["frame"] for e in self.predict()], [6, 30])
        self.assertEqual(self.events[1]["frame"], 45)
        self.events[1]["actor"] = "D"
        self.assertEqual(self.predict(), self.events)

    def test_terminal_filter_defers_to_motion_sound_or_continuation(self):
        self.events.append(dict(actor="D", action="pass", frame=27))
        self.d["p"][9, 0, 3] = 1
        self.assertEqual(self.predict(), self.events[:1])
        self.x[9, 3, 163] = 3
        self.assertEqual(self.predict(), self.events)
        self.x.fill(0)
        self.scene[9, -5] = 2
        self.assertEqual(self.predict(), self.events)
        self.scene.fill(0)
        self.events.append(dict(actor="C", action="set", frame=54))
        self.d["u"][18, 0] = 1
        self.assertEqual(self.predict(), self.events)
