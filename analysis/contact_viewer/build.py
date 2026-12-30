"""Create a local HTML replay from saved predictions. No training or server.

Pass a JSON array of videos with name, media, predictions, fps, frames, rallies.
Media and prediction paths are relative to this private input file. Rallies are
ordered pairs of frame indices. Each predictions file contains JSON Lines with
frame, actor, action and optional bbox960 (xyxy in a 960x540 coordinate system).
An optional tracks path points to a 10 Hz NPZ with players, tracks (xyxy and
score), ids (negative for missing measurements), and optional valid tick mask.
Optional ballPeaks points to an NPZ with 10 Hz peaks (tick, 12, x/y/score).
Optional sides lists [first frame, near player letters] entries from the roster.
Keep both the configuration and the resulting HTML outside version control.
"""

import argparse
import json
from pathlib import Path
import re


def prepare_tracks(path, video):
    """Pack only rally windows. A fifth coordinate flags tracker gap fills."""
    import numpy as np

    step = video["fps"] // 10
    ticks = (video["frames"] + step - 1) // step
    with np.load(path, allow_pickle=False) as data:
        if "tracks" in data:
            players = data["players"].tolist()
            tracks, measured = data["tracks"], data["ids"] >= 0
        else:
            players = data["roster"].tolist()
            tracks, measured = data["box"], data["measured"]
        valid = data["valid"] if "valid" in data else np.ones(ticks, dtype=bool)
        if "step" in data and data["step"].item() != step:
            raise ValueError("Unexpected tracking stride")
    if (len(set(players)) != len(players) or not all(re.fullmatch("[A-Z]", p) for p in players)
            or any(e["p"] not in players for e in video["events"])):
        raise ValueError("Incompatible tracking roster")
    if (tracks.shape != (ticks, len(players), 5) or measured.shape != tracks.shape[:2]
            or valid.shape != (ticks,)):
        raise ValueError("Track dimensions disagree with video or roster")

    # The viewer includes contacts up to one second outside the core, then
    # one second of playback context. Include bracketing samples at the edges.
    keep = np.zeros(ticks, dtype=bool)
    for start, end in video["rallies"]:
        keep[max(0, start // step - 21):end // step + 22] = True
    present = (tracks[:, :, 4] > 0) & (keep & valid.astype(bool))[:, None]
    coords = tracks[:, :, :4]
    boxes = coords[present]
    if (not np.isfinite(boxes).all() or (boxes[:, :2] >= boxes[:, 2:]).any()
            or (boxes < 0).any() or (boxes > [960, 540, 960, 540]).any()):
        raise ValueError("Invalid 960 by 540 tracking geometry")
    samples = {}
    for tick in np.flatnonzero(present.any(axis=1)):
        row = [None] * len(players)
        for col in np.flatnonzero(present[tick]):
            box = coords[tick, col].round().astype(int).tolist()
            if not measured[tick, col]:
                box.append(1)
            row[col] = box
        samples[int(tick)] = row
    return dict(players=players, step=step, samples=samples)


def prepare_video(record, directory):
    fps, frames = record["fps"], record["frames"]
    if fps not in (30, 60) or frames < 1:
        raise ValueError("Expected a nonempty 30 or 60 fps video")
    previous = -1
    if not record["rallies"]:
        raise ValueError("Missing rally ranges")
    for start, end in record["rallies"]:
        if not previous < start < end <= frames:
            raise ValueError("Invalid or overlapping rallies")
        previous = end

    events = []
    with (directory / record["predictions"]).open(encoding="utf-8-sig") as file:
        for line in file:
            row = json.loads(line)
            f, action, player = row["frame"], row["action"], row["actor"]
            if not isinstance(f, int) or not 0 <= f < frames or (events and f < events[-1]["f"]):
                raise ValueError("Invalid or out-of-order contact frame")
            if abs(row.get("seconds", f / fps) - f / fps) > .0001:
                raise ValueError("Prediction timebase disagrees with frame rate")
            if action not in ("serve", "pass", "set", "attack", "block", "freeball"):
                raise ValueError("Unknown grouped action")
            if not re.fullmatch("[A-Z]", player):
                raise ValueError("Expected a roster letter")
            box = row.get("bbox960")
            if box is not None:
                x, y, right, bottom = box
                if not x < right or not y < bottom:
                    raise ValueError("Invalid contact box")
                box = [round(v, 1) for v in box]
            events.append(dict(f=f, a=action, p=player, box=box,
                               interpolated=bool(row.get("interpolated"))))

    media = (directory / record["media"]).resolve(strict=True)
    video = dict(name=record["name"], src=media.as_uri(), fps=fps, frames=frames,
                 rallies=record["rallies"], events=events)
    if record.get("sides"):
        video["sides"] = record["sides"]
    if record.get("tracks"):
        video["tracks"] = prepare_tracks(directory / record["tracks"], video)
    if record.get("ballPeaks"):
        if __package__:
            from .ball import prepare_ball
        else:
            from ball import prepare_ball
        video["ball"] = prepare_ball(directory / record["ballPeaks"], video)
    return video


def render(videos, output, font=None):
    if not videos:
        raise ValueError("No videos supplied")
    ui = Path(__file__).parent
    html = (ui / "index.html").read_text(encoding="utf8")
    replacements = {
        "FONT": font.resolve(strict=True).as_uri() if font else "",
        "STYLE": (ui / "viewer.css").read_text(encoding="utf8"),
        "SCRIPT": (ui / "court.mjs").read_text(encoding="utf8") + "\n" + (ui / "viewer.js").read_text(encoding="utf8"),
        "VIDEOS": json.dumps(videos, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c"),
    }
    for key, value in replacements.items():
        html = html.replace("{{" + key + "}}", value)
    output.write_text(html, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--font", type=Path, help="Optional local Inter variable WOFF2")
    args = parser.parse_args()
    records = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    render([prepare_video(item, args.manifest.parent) for item in records], args.output, args.font)
