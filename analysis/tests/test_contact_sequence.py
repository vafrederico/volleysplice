import unittest

import numpy as np

from analysis.contact_sequence import predict


class SequenceTests(unittest.TestCase):
    def setUp(self):
        self.u = np.zeros((64, 2), np.float32)
        self.a = np.full((64, 5), 0.2, np.float32)
        self.p = np.full((64, 2, 4), 0.25, np.float32)
        self.near = np.tile([True, True, False, False], (64, 1))
        self.valid = np.ones(64, bool)

    def touch(self, tick, action, actor):
        channel = int(action == 5)
        self.u[tick, channel] = 0.999
        self.p[tick - 1 : tick + 2, channel] = np.eye(4)[actor]
        if not channel:
            self.a[tick] = np.eye(5)[action]

    def predict(self, fps=30):
        return predict(self.u, self.a, self.p, self.valid, self.near, list("ABCD"), fps)

    def test_sequence_prefers_same_team_set_and_different_actor(self):
        self.touch(5, 0, 2)
        self.touch(17, 1, 0)
        self.touch(33, 2, 1)
        self.touch(48, 3, 0)
        self.touch(55, 1, 3)
        # The most likely setter by appearance alone just received the ball.
        # The next strongest alternative is on the opposite team.
        self.p[32:35, 0] = [0.44, 0.20, 0.36, 0.0]
        rows = self.predict()
        self.assertEqual(
            [(r["actor"], r["action"]) for r in rows],
            [("C", "serve"), ("A", "pass"), ("B", "set"), ("A", "attack"), ("D", "pass")],
        )
        self.assertEqual(rows[2]["alternative"], "A")
        self.assertAlmostEqual(rows[2]["actorScore"], 0.20)
        self.assertEqual([r["frame"] for r in rows], [15, 51, 99, 144, 165])
        self.assertEqual([r["frame"] for r in self.predict(60)], [30, 102, 198, 288, 330])

    def test_coincident_block_and_attack_and_standalone_block(self):
        self.touch(10, 5, 3)
        self.assertEqual([r["action"] for r in self.predict()], ["block"])
        self.touch(10, 3, 0)
        self.assertEqual(
            [(r["frame"], r["action"], r["actor"]) for r in self.predict()],
            [(30, "attack", "A"), (30, "block", "D")],
        )

    def test_invalid_tick_cannot_influence_neighbors_or_service_rotation(self):
        self.touch(10, 0, 0)
        self.touch(12, 0, 1)
        self.valid[11] = False
        rows = self.predict()
        self.assertEqual([(r["frame"], r["actor"]) for r in rows], [(30, "A"), (36, "B")])
        self.u[11] = 1
        self.a[11] = np.eye(5)[4]
        self.p[11] = np.eye(4)[3]
        self.assertEqual(self.predict(), rows)
        self.valid.fill(False)
        self.assertEqual(self.predict(), [])

    def test_swap_of_ends_restarts_play_without_reassigning_roster(self):
        self.near[11:] = ~self.near[11:]
        self.touch(10, 0, 0)
        self.touch(11, 0, 3)
        self.p[10, 0] = np.eye(4)[0]
        self.assertEqual([(r["frame"], r["actor"]) for r in self.predict()], [(30, "A"), (33, "D")])

    def test_rotation_can_correct_a_close_call_but_resets_across_exclusions(self):
        u = np.zeros((400, 2), np.float32)
        a = np.zeros((400, 5), np.float32)
        a[:, 0] = 1
        p = np.full((400, 2, 4), 0.25, np.float32)
        near = np.tile([True, True, False, False], (400, 1))
        valid = np.ones(400, bool)
        for i, actor in enumerate([0, 2, 1, 3, 0, 2, 1, 3]):
            t = i * 45 + 5
            u[t, 0] = 0.99
            p[t - 1 : t + 2, 0] = np.eye(4)[actor]
        p[184:187, 0] = [0.42, 0.58, 0, 0]
        args = (u, a, p, valid, near, list("ABCD"), 30)
        self.assertEqual(predict(*args, rotation=0)[4]["actor"], "B")
        self.assertEqual(predict(*args)[4]["actor"], "A")
        valid[[170, 200]] = False
        self.assertEqual(predict(*args)[4]["actor"], "B")

    def test_empty_and_misaligned_input(self):
        self.assertEqual(self.predict(), [])
        self.p = self.p[:, :, :3]
        with self.assertRaises(ValueError):
            self.predict()

    def test_rebound_support_requires_an_opposing_attack(self):
        self.touch(7, 3, 0)
        self.touch(8, 5, 2)
        self.u[8, 1] = 0.6
        self.touch(14, 1, 1)

        def actions():
            rows = predict(
                self.u,
                self.a,
                self.p,
                self.valid,
                self.near,
                list("ABCD"),
                30,
                rebounds=True,
                flight=True,
            )
            return [r["action"] for r in rows]

        self.assertEqual(actions(), ["attack", "block", "pass"])
        self.p[7:10, 1] = np.eye(4)[1]
        self.assertEqual(actions(), ["attack", "pass"])
        self.p[7:10, 1] = np.eye(4)[2]
        self.p[13:16, 0] = np.eye(4)[3]
        self.assertEqual(actions(), ["attack", "pass"])

    def test_streaks_do_not_bridge_a_change_of_ends(self):
        for t in (1, 31, 61):
            self.touch(t, 0, 0)
        self.p[30:33, 0] = [0.35, 0.65, 0, 0]

        def middle():
            return predict(
                self.u, self.a, self.p, self.valid, self.near, list("ABCD"), 60, streaks=True
            )[1]["actor"]

        self.assertEqual(middle(), "A")
        self.near[20:40] = ~self.near[20:40]
        self.assertEqual(middle(), "B")
