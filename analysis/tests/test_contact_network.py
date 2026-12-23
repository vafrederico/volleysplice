import random
import unittest

import numpy as np
import torch

from analysis.contact_network import ContactNet, decode, loss, proposals, targets
from analysis.contact_scoring import align, counts, metrics
from analysis.interaction_labels import match_frames
from analysis.contact_training import validate_split


class ContactTest(unittest.TestCase):
    def test_source_isolation_and_training_permission(self):
        base = dict(players=["A", "B"], fps=30, trainingAllowed=True)
        manifest = {
            "a": dict(base, split="train", group=1),
            "b": dict(base, split="validation", group=2),
            "c": dict(base, split="evaluation", group=3),
        }
        self.assertEqual(validate_split(manifest), {"train": ["a"], "validation": ["b"]})
        manifest["c"]["group"] = 1
        with self.assertRaises(ValueError):
            validate_split(manifest)
        manifest["c"]["group"] = 3
        manifest["b"]["trainingAllowed"] = False
        with self.assertRaises(ValueError):
            validate_split(manifest)

    def test_aligned_components(self):
        rng = random.Random(42)
        for _ in range(100):
            left = sorted(rng.choices(range(99), k=rng.randrange(30)))
            right = sorted(rng.choices(range(99), k=rng.randrange(30)))
            tol = rng.randrange(6)
            actual = align([dict(frame=i) for i in left], [dict(frame=i) for i in right], tol)
            ref = match_frames(left, right, tol)
            cost = lambda pairs: (len(pairs), sum(abs(left[i] - right[j]) for i, j in pairs))
            self.assertEqual(cost(actual), cost(ref))

    def test_unknowns(self):
        r = [
            {"frame": 2, "actor": None, "action": "pass"},
            {"frame": 3, "actor": "A", "action": "attack"},
        ]
        c = metrics(counts(r, r, 1))
        self.assertEqual((c["playerN"], c["actionN"], c["jointF1"]), (1, 2, 1))
        self.assertEqual(metrics(counts(r, [], 1))["f1"], 0)

    def test_concurrent_block(self):
        r = [dict(frame=15, actor="A", action="dump"), dict(frame=15, actor="B", action="block")]
        y = targets(10, r, ["A", "B"], 30)
        self.assertEqual(y[5, :, 2:].tolist(), [[3, 0], [5, 1]])
        kind = np.eye(5)[np.full(10, 3)]
        players = np.broadcast_to(np.eye(2), (10, 2, 2))
        valid = np.ones(10, bool)
        ps = proposals((y[:, :, 0], kind, players), valid, ["A", "B"], 30)
        pred = decode(ps, 0.5, 0.9)
        self.assertEqual([(p["action"], p["actor"]) for p in pred], [("attack", "A"), ("block", "B")])
        self.assertEqual(len(decode(ps, 0.5, 1.01)), 1)

    def test_roster_permutation_and_padding(self):
        net = ContactNet(7, 3).eval()
        a, b = torch.randn(2, 23, 7), torch.randn(2, 23, 3, 3)
        mask = torch.tensor([[True, True, False], [True, True, True]])
        order = [2, 0, 1]
        u, v, p = net(a, b, mask)
        x, y, q = net(a, b[:, :, order], mask[:, order])
        torch.testing.assert_close(x, u)
        torch.testing.assert_close(y, v)
        torch.testing.assert_close(q, p[..., order])
        self.assertEqual(float(p[0].softmax(-1)[..., 2].max().detach()), 0.0)
        target = torch.zeros(2, 23, 2, 4)
        for valid in (torch.ones(2, 23), torch.zeros(2, 23)):
            cost = loss((x, y, q), target, valid)
            self.assertTrue(bool(cost.isfinite()))
            if not valid.any():
                self.assertEqual(cost.item(), 0.0)
