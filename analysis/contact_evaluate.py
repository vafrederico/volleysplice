"""Score a fixed contact checkpoint on one partition, without changing thresholds."""
import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from .contact_network import ACTIONS, ContactNet, decode
from .contact_scoring import counts, metrics
from .contact_training import Study


def evaluate(study, checkpoint, split):
    cfg = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if cfg["classes"] != list(ACTIONS) or cfg["hz"] != 10:
        raise ValueError("Unexpected checkpoint label space or sample rate")
    if not set(cfg["train"]) <= set(study.split["train"]):
        raise ValueError("The training sources do not match the manifest")
    net = ContactNet(cfg["global_width"], cfg["player_width"])
    net.load_state_dict(cfg["weights"])
    net = net.to(study.device).eval()
    chosen = cfg["chosen"]
    counter = Counter()
    rows = {}
    for key, source in study.manifest.items():
        if source["split"] != split:
            continue
        events = decode(study.candidates(net, key, cfg["mode"]), chosen["threshold"], chosen["block"])
        score = counts(study.refs(key), events, source["fps"] * 0.25)
        rows[key] = metrics(score)
        counter.update(score)
    if not rows:
        raise ValueError("Empty partition")
    return dict(mode=cfg["mode"], split=split, bySource=rows, pooled=metrics(counter))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "validation", "evaluation"], default="evaluation")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    study = Study(args.dataset, args.features, "cuda" if torch.cuda.is_available() else "cpu")
    print(json.dumps(evaluate(study, args.checkpoint, args.split), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
