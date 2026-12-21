import unittest

import torch

from analysis.contact_network import loss
from analysis.contact_team import ActorNet, TeamNet


class TeamModelTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(51)
        self.scene = torch.randn(2, 25, 88, generator=generator)
        self.x = torch.randn(2, 25, 4, 199, generator=generator)
        self.sides = torch.tensor([True, False, True, False]).expand(2, 25, -1)
        self.mask = torch.ones(2, 4, dtype=torch.bool)

    @torch.no_grad()
    def test_roster_order_only_permutes_actor_logits(self):
        team = TeamNet().eval()
        order = [1, 2, 3, 0]
        u, a, p = team(self.scene, self.x, self.sides, self.mask)
        v, b, q = team(self.scene, self.x[:, :, order], self.sides[:, :, order], self.mask)
        torch.testing.assert_close(u, v)
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(p[..., order], q)
        player = torch.cat((self.x, 2 * self.sides[..., None] - 1), -1)
        for context in (False, True):
            model = ActorNet(context=context).eval()
            first = model(player)
            second = model(player[:, :, order])
            for before, after in zip(first, second):
                torch.testing.assert_close(before[:, order], after)

    @torch.no_grad()
    def test_padding_does_not_add_a_player_or_change_valid_predictions(self):
        net = TeamNet().eval()
        self.mask[:, 3] = False
        u, a, p = net(self.scene, self.x, self.sides, self.mask)
        z, b, q = net(self.scene, self.x[:, :, :3], self.sides[:, :, :3], self.mask[:, :3])
        torch.testing.assert_close(u, z)
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(p[..., :3], q)
        self.assertTrue((p.softmax(-1)[..., 3] == 0).all())

    def test_mixed_length_training_with_unknown_labels(self):
        net = TeamNet()
        self.mask[1] = False
        outputs = net(self.scene, self.x, self.sides, self.mask)
        valid = torch.ones(2, 25, dtype=torch.bool)
        valid[1] = False
        labels = torch.zeros(2, 25, 2, 4)
        labels[..., 2:] = -1
        labels[0, 12, 0] = torch.tensor([1.0, 1.0, 3.0, 0.0])
        labels[0, 12, 1] = torch.tensor([1.0, 1.0, 5.0, 1.0])
        cost = loss(outputs, labels, valid) + net.extra(labels, valid)
        cost.backward()
        self.assertTrue(torch.isfinite(cost))
        for layer in net.modules():
            if isinstance(layer, torch.nn.BatchNorm1d):
                self.assertLess(layer.running_var.max().item(), 50.0)
