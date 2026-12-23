"""Offline contact spotting and within-recording player attribution at 10 Hz."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .contact_decode import ACTIONS, decode as decode, peaks as peaks, proposals as proposals

MODES = {
    "video": ("vis",),
    "motion_only": ("global_motion",),
    "motion": ("global_motion", "audio"),
    "fusion": ("vis", "global_motion", "audio"),
}


def action_group(label):
    return {"receive": "pass", "defense": "pass", "dump": "attack"}.get(label, label)


def targets(length, events, players, fps):
    """Two independent streams. A contact and its block can share a tick."""
    # Columns: kernel, supervision weight, action, actor. Unknown class = -1.
    y = np.zeros((length, 2, 4), np.float32)
    y[:, :, 2:] = -1
    for event in events:
        x = event["frame"] * 10 / fps
        action = action_group(event["action"])
        j = int(action == "block")
        q = (
            1.5
            if event.get("source") == "human"
            else {"low": 0.45, "medium": 0.8}.get(event.get("confidence"), 1.0)
        )
        for i in range(max(0, round(x) - 2), min(length, round(x) + 3)):
            strength = np.exp(-0.5 * ((i - x) / 0.90) ** 2)
            if strength > y[i, j, 0]:
                y[i, j] = (
                    strength,
                    q,
                    ACTIONS.index(action) if action in ACTIONS else -1,
                    players.index(event["actor"]) if event["actor"] in players else -1,
                )
    return y


class Residual(nn.Module):
    def __init__(self, width, dilation, dropout):
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm1d(width),
            nn.SiLU(),
            nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation),
            nn.Dropout1d(dropout),
        )

    def forward(self, x):
        return x + self.block(x)


class ContactNet(nn.Module):
    """Dilated scene TCN and shared, permutation-equivariant player scorer."""

    def __init__(self, global_width, player_width, width=64, local=32):
        super().__init__()
        self.scene = nn.Sequential(nn.Dropout1d(0.25), nn.Conv1d(global_width, width, 1))
        self.track = nn.Sequential(
            nn.Conv1d(player_width, local, 1),
            *(Residual(local, d, 0.12) for d in (1, 2, 4)),
            nn.BatchNorm1d(local),
            nn.SiLU(),
        )
        self.merge = nn.Sequential(
            nn.Conv1d(width + local, width, 1),
            *(Residual(width, d, 0.18) for d in (1, 2, 4, 8, 16, 1)),
            nn.BatchNorm1d(width),
            nn.SiLU(),
        )
        self.context = nn.Conv1d(width, local, 1)
        self.score = nn.Sequential(nn.Conv1d(local, local, 1), nn.SiLU(), nn.Conv1d(local, 2, 1))
        self.head = nn.Conv1d(width, 2 + len(ACTIONS) - 1, 1)

    def forward(self, scene, players, roster):
        # scene B,T,G, players B,T,P,K, roster B,P. A missing track is distinct
        # from a padding slot. Occluded players remain eligible for attribution.
        b, t, p, k = players.shape
        a = self.track(players.permute(0, 2, 3, 1).reshape(b * p, k, t))
        a = a.reshape(b, p, -1, t)
        mask = roster[:, :, None, None]
        pooled = a.masked_fill(~mask, -1e4).amax(1)
        x = self.merge(torch.cat((self.scene(scene.transpose(1, 2)), pooled), 1))
        output = self.head(x).transpose(1, 2)
        conditioned = a + self.context(x)[:, None]
        attribution = self.score(conditioned.reshape(b * p, -1, t)).reshape(b, p, 2, t)
        return output[..., :2], output[..., 2:], attribution.masked_fill(~mask, -1e4).transpose(1, 3)


def loss(outputs, y, valid):
    logits, action, actor = (x.float() for x in outputs)
    heat, weight, kind, player = y.unbind(-1)
    w = heat * weight * valid[..., None]
    pos = logits.new_tensor([9.0, 85.0])
    bce = F.softplus(-logits) * pos * w + F.softplus(logits) * (1 - heat) * valid[..., None]
    detection = (bce[..., 0] + 0.18 * bce[..., 1]).sum() / valid.sum().clamp_min(1)

    def ce(x, labels, weights):
        cost = F.cross_entropy(
            x.reshape(-1, x.size(-1)),
            labels.long().reshape(-1),
            reduction="none",
            ignore_index=-1,
            label_smoothing=0.0,
        )
        return (cost * weights.reshape(-1)).sum() / (weights * (labels >= 0)).sum().clamp_min(1.0)

    classification = ce(action, kind[..., 0], w[..., 0] * (1 + 0.8 * (kind[..., 0] == 4)))
    attribution = ce(actor, player, w * w.new_tensor([1.0, 2.0]))
    return 2 * detection + 0.75 * classification + 0.60 * attribution
