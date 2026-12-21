"""Training architectures for the offline team and player contact models."""

import torch
from torch import nn
from torch.nn import functional as F

from .contact_network import Residual


class TeamNet(nn.Module):
    """Joint primary/block heat, action and actor logits at 10 Hz.

    The two team pools are computed separately so the temporal stack can
    follow possession. Masked features have a finite floor near the minimum
    of SiLU, including all-padding frames during batch normalization.
    """

    def __init__(self, d=48, g=80):
        super().__init__()
        self.local = nn.Sequential(
            nn.Dropout1d(0.095),
            nn.Conv1d(200, d, 1),
            *[Residual(d, r, 0.15) for r in (1, 2, 3, 1)],
            nn.BatchNorm1d(d),
            nn.SiLU()
        )
        self.scene = nn.Sequential(nn.Dropout1d(0.20), nn.Conv1d(88, d, 1), Residual(d, 1, 0.14))
        self.fuse = nn.Sequential(
            nn.Conv1d(3 * d, g, 1),
            *[Residual(g, r, 0.18) for r in [1, 2, 4, 8, 16, 1, 2]],
            nn.BatchNorm1d(g),
            nn.SiLU()
        )
        self.context = nn.Conv1d(g, d * 2, 1)
        self.local_out = nn.Sequential(
            nn.Conv1d(d * 2, d, 1),
            nn.BatchNorm1d(d),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Conv1d(d, 7, 1),
        )
        self.head = nn.Conv1d(g, 8, 1)

    def forward(self, scene, player, near, mask):
        """Process scene [B,T,88], players [B,T,P,199], sides and a [B,P] roster mask."""
        near = near.to(dtype=player.dtype)
        b, t, p, k = player.shape
        q = near.transpose(1, 2)[:, :, None, :].bool()
        obs = mask[:, :, None, None]
        player = torch.cat([player, near[:, :, :, None] * 2 - 1], 3)
        z = self.local(player.permute(0, 2, 3, 1).reshape(b * p, k + 1, t)).reshape(b, p, -1, t)
        la = z.masked_fill(~(q & obs), -0.30).amax(1)
        lb = z.masked_fill(q | ~obs, -0.30).amax(1)
        ls = self.scene(scene.transpose(1, 2))
        h = self.fuse(torch.cat([la, lb, ls], 1))
        ca, cb = self.context(h).chunk(2, dim=1)
        c = torch.where(q, ca[:, None], cb[:, None])
        h1 = (
            self.local_out(torch.cat([z, c], 2).flatten(0, 1))
            .reshape(b, p, 7, t)
            .permute(0, 3, 1, 2)
        )
        result = self.head(h).transpose(1, 2)
        ap = h1[:, :, :, :2].transpose(-1, -2).masked_fill(~mask[:, None, None, :], -1000.0)
        self.extra_tensors = (result[:, :, 7], near, h1[:, :, :, 2:])
        return result[:, :, :2], result[:, :, 2:7], ap

    def extra(self, y, v):
        """Return the auxiliary loss on the most recent batch with valid ticks v."""
        side, n, act = self.extra_tensors
        target = y[:, :, 0]
        w = target[:, :, 0] * target[:, :, 1] * v * (target[:, :, 3] >= 0)
        actor = target[:, :, 3].long().clamp_min(0)
        side_y = n.gather(2, actor[:, :, None]).squeeze(-1)
        A = act.gather(2, actor[:, :, None, None].expand(-1, -1, 1, 5)).squeeze(2).float()
        reg = F.binary_cross_entropy_with_logits(side.float(), side_y, reduction="none")
        cl = F.cross_entropy(
            A.transpose(1, 2), target[:, :, 2].long(), ignore_index=-1, reduction="none"
        )
        return ((reg * 0.42 + cl * 0.5) * w).sum() / w.sum().clamp_min(1)


class Layer(nn.Module):
    def __init__(self, d, k, drop):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(d, d, k, padding=k // 2, bias=False),
            nn.BatchNorm1d(d),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Conv1d(d, d, 3, padding=1, bias=False),
            nn.BatchNorm1d(d),
        )

    def forward(self, h):
        return F.silu(h + self.layers(h))


class ActorNet(nn.Module):
    """Score each player in a centered window of pose, motion and ball cues.

    The last input channel is +1 for the near team, -1 for the far team
    and 0 for a padded player. Inference uses windows of 25 ticks.
    """

    def __init__(self, d=64, context=True):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(200, d, 1, bias=False),
            nn.BatchNorm1d(d),
            nn.SiLU(),
            nn.Dropout(0.14),
            Layer(d, 3, 0.2),
            Layer(d, 3, 0.2),
            Layer(d, 5, 0.2),
        )
        self.proj = nn.Sequential(nn.Linear(d * 3, d), nn.LayerNorm(d), nn.SiLU(), nn.Dropout(0.18))
        self.context = context
        self.actor = nn.Sequential(
            nn.Linear(d * (3 if context else 1), d), nn.SiLU(), nn.Dropout(0.2), nn.Linear(d, 6)
        )

    def forward(self, x):
        b, t, p, f = x.shape
        side = x[:, t // 2, :, -1]
        h = self.net(x.permute(0, 2, 3, 1).reshape(b * p, f, t))
        z = self.proj(torch.cat([h[:, :, t // 2], h.mean(-1), h.amax(-1)], -1)).reshape(b, p, -1)
        if self.context:
            a = z.masked_fill((side != 1)[:, :, None], -1000).amax(1, keepdim=True)
            c = z.masked_fill((side != -1)[:, :, None], -1000).amax(1, keepdim=True)
            z = torch.cat(
                [
                    z,
                    torch.where(side[:, :, None] > 0, a, c),
                    torch.where(side[:, :, None] > 0, c, a),
                ],
                -1,
            )
        r = self.actor(z)
        return r[:, :, 0].masked_fill(side == 0, -20), r[:, :, 1:]
