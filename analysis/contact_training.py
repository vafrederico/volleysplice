"""Train 10 Hz contact heads from a local, source-partitioned feature dataset.

The manifest is supplied at runtime. This module never edits the source labels,
uses the evaluation set to tune, or accesses the rally and serve boundaries as inputs.
"""

import argparse
import collections
import csv
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch

from .contact_network import ACTIONS, MODES, ContactNet, action_group, targets, loss, proposals, decode
from .contact_scoring import counts, metrics


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def validate_split(manifest):
    groups = {}
    keys = {"train": [], "validation": []}
    for k, v in manifest.items():
        if not re.fullmatch(r"[A-Za-z0-9_-]+", k):
            raise ValueError("Unsafe recording key")
        group = v["group"]
        if group is None or groups.setdefault(group, v["split"]) != v["split"]:
            raise ValueError("Missing group or source group across partitions")
        if v["split"] in keys:
            if v.get("trainingAllowed") is not True:
                raise ValueError("Not eligible for fitting or tuning")
            if (
                v["fps"] not in (30, 60)
                or not 1 <= len(v["players"]) <= 12
                or len(set(v["players"])) != len(v["players"])
            ):
                raise ValueError("Expected 30/60 fps and one to twelve distinct players")
            keys[v["split"]].append(k)
    if not all(keys.values()):
        raise ValueError("Requires disjoint training and validation groups")
    return keys


class Study:
    def __init__(self, dataset, cache, device):
        self.dataset = dataset
        self.cache = cache
        self.device = device
        self.manifest = read(dataset / "manifest.json")
        self.split = validate_split(self.manifest)
        self.memory = {}

    def data(self, k):
        s = self.manifest[k]
        if k in self.memory:
            return self.memory[k]
        path = self.cache / (k + ".npz")
        with np.load(path) as d:
            v = {x: d[x] for x in ["valid", "global_motion", "audio", "vis", "player"]}
        n = len(v["valid"])
        P = len(s["players"])
        tick = np.arange(n) * (s["fps"] // 10)
        expected = np.ones(n, bool)
        for a, b in s["ignored"]:
            expected[(a <= tick) & (tick < b)] = False
        if not np.array_equal(v["valid"], expected):
            raise ValueError("Ignored intervals do not match cache")
        v["player"] = np.pad(v["player"], ((0, 0), (0, 12 - P), (0, 0)))
        v["roster"] = np.arange(12) < P
        self.memory[k] = v
        return v

    def refs(self, k, field="astra"):
        return [
            dict(x, action=action_group(x["action"])) for x in read(self.dataset / (k + ".json"))[field]
        ]

    def features(self, k, mode):
        d = self.data(k)
        return (
            np.concatenate([d[x] for x in MODES[mode]], -1),
            d["player"][:, :, : 11 if mode == "video" else None],
            d["valid"],
            d["roster"],
        )

    def tensors(self, *xs):
        return [torch.from_numpy(np.ascontiguousarray(x)).to(self.device) for x in xs]

    def batches(self, keys, mode, span=128):
        z = []
        for k in keys:
            if k not in self.split["train"] or not self.manifest[k]["trainingAllowed"]:
                raise ValueError("Training scope violation")
            x, a, valid, roster = self.features(k, mode)
            y = targets(
                len(x), self.refs(k, "targets"), self.manifest[k]["players"], self.manifest[k]["fps"]
            )
            # Add enough padding on each side to prevent cross-recording windows.
            pad = lambda v: np.pad(v, [(span, span)] + [(0, 0)] * (v.ndim - 1))
            z.append(self.tensors(*[pad(v) for v in (x, a, y, valid)], roster))
        return z

    def iterate(self, z, rng, span=128, bs=24):
        indices = []
        for n, (x, *_) in enumerate(z):
            indices += [(n, i) for i in range(int(rng.integers(1, span)), len(x) - span, span)]
        rng.shuffle(indices)
        for i in range(0, len(indices), bs):
            sub = indices[i : i + bs]
            yield tuple(
                torch.stack([z[j][m][t : t + span] if m < 4 else z[j][m] for j, t in sub])
                for m in range(5)
            )

    @torch.inference_mode()
    def infer(self, net, k, mode):
        net.eval()
        x, a, valid, r = self.features(k, mode)
        pieces = []
        for i in range(0, len(x), 2048):
            lo = max(0, i - 64)
            hi = min(len(x), i + 2048 + 64)
            u, t, p = net(*self.tensors(x[None, lo:hi], a[None, lo:hi], r[None]))
            pieces.append(
                [
                    v[0, i - lo : i - lo + 2048].cpu().numpy()
                    for v in (u.sigmoid(), t.softmax(-1), p.softmax(-1))
                ]
            )
        return [np.concatenate(seq) for seq in zip(*pieces)]

    def candidates(self, net, k, mode):
        return proposals(
            self.infer(net, k, mode),
            self.data(k)["valid"],
            self.manifest[k]["players"],
            self.manifest[k]["fps"],
        )

    def tune(self, val, teacher):
        best = -1
        for threshold in np.arange(0.2, 0.96, 0.05).round(3).tolist():
            for block in [0.65, 0.80, 0.90, 0.97, 1.01]:
                c = collections.Counter()
                for k, items in val.items():
                    c.update(
                        counts(
                            teacher[k], decode(items, threshold, block), self.manifest[k]["fps"] * 0.25
                        )
                    )
                v = metrics(c)
                score = (v["f1"] + v["jointF1"]) / 2
                if score > best:
                    best = score
                    result = dict(score=score, threshold=threshold, block=block, **v)
        return result

    def checkpoint(self, net, mode, seed, epoch, keys):
        return dict(
            mode=mode,
            seed=seed,
            epoch=epoch,
            train=keys,
            classes=list(ACTIONS),
            hz=10,
            global_width=net.scene[1].in_channels,
            player_width=net.track[0].in_channels,
            weights={k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
        )

    def train(self, mode, seed, keys=None, epochs=20, validate=True):
        if keys is None:
            keys = self.split["train"]
        random.seed(seed)
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        t0 = time.monotonic()
        z = self.batches(keys, mode)
        x, a = z[0][:2]
        net = ContactNet(x.shape[-1], a.shape[-1]).to(self.device)
        optim = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.015)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=20, eta_min=0.00015)
        teacher = {k: self.refs(k) for k in self.split["validation"]} if validate else {}
        best = -1
        rows = []
        check = None
        for epoch in range(1, epochs + 1):
            net.train()
            total = []
            for x, a, y, mask, r in self.iterate(z, rng):
                optim.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"
                ):
                    pred = net(x, a, r)
                err = loss(pred, y, mask)
                err.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                optim.step()
                total.append(err.detach())
            sched.step()
            if not validate:
                continue
            if epoch not in (3, 6, 9, 12, 16, 20):
                continue
            cv = self.tune({k: self.candidates(net, k, mode) for k in teacher}, teacher)
            row = dict(mode=mode, seed=seed, epoch=epoch, loss=float(torch.stack(total).mean()), **cv)
            rows.append(row)
            print(
                mode,
                epoch,
                round(row["loss"], 3),
                round(cv["f1"], 4),
                round(cv["jointF1"], 4),
                round(cv["score"], 4),
                round(time.monotonic() - t0, 1),
                flush=True,
            )
            if cv["score"] > best:
                best = cv["score"]
                check = self.checkpoint(net, mode, seed, epoch, keys)
                check.update(chosen=row)
        if not validate:
            return net
        assert check is not None
        return rows, check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", choices=[*MODES, "all"], default="all")
    parser.add_argument("--seed", type=int, default=1601)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    study = Study(args.dataset, args.features, "cuda" if torch.cuda.is_available() else "cpu")
    args.output.mkdir(exist_ok=False, parents=True)
    rows = []
    ranking = []
    for name in MODES if args.mode == "all" else [args.mode]:
        trials, check = study.train(name, args.seed)
        rows += trials
        ranking.append(check["chosen"])
        torch.save(check, args.output / (name + ".pt"))
    with (args.output / "validation.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ranking.sort(key=lambda r: -r["score"])
    (args.output / "selected.json").write_text(
        json.dumps(ranking, indent=2, allow_nan=False), encoding="utf8"
    )


if __name__ == "__main__":
    main()
