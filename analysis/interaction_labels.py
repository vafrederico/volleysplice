"""Import blind player/ball and contact passes into reviewable, frame-indexed records."""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

CONFIDENCE = {"h": "high", "m": "medium", "l": "low"}
OCCLUSION = {"p": "partial", "c": "clipped"}
ABSENCE = {"o": "out_of_frame", "x": "fully_occluded", "u": "indeterminate"}
ACTIONS = set("serve receive set attack dump defense freeball block other unknown".split())
TECHNIQUES = set("bump hands swing tip onehand foot body other unknown".split())


def frame_labels(lines: Iterable[str], *, players: set[str], requested: set[int],
                 width: int, height: int) -> list[dict]:
    """Read frame and ID:xyxy:flag tokens. Missing frames stay missing."""
    result = {}
    for line in lines:
        if not line.strip():
            continue
        number, *tokens = line.split()
        frame = int(number)
        if frame in result or frame not in requested:
            raise ValueError(f"Duplicate or unexpected frame {frame}")
        objects = {}
        for token in tokens:
            track, coords, flag = token.split(":")
            if track in objects or track not in players | {"B"}:
                raise ValueError(f"Unexpected or repeated ID at {frame}: {track}")
            box = center = None
            if coords == "?":
                if flag not in ABSENCE:
                    raise ValueError(f"Missing visibility at {frame}: {token}")
                state = ABSENCE[flag]
            else:
                if flag not in CONFIDENCE and flag not in OCCLUSION:
                    raise ValueError(f"Invalid localization state at {frame}: {token}")
                box = list(map(float, coords.split(",")))
                x0, y0, x1, y1 = box
                if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
                    raise ValueError(f"Invalid box at {frame}: {token}")
                center = [(x0 + x1) / 2, (y0 + y1) / 2]
                state = OCCLUSION.get(flag, "visible")
            objects[track] = dict(kind="ball" if track == "B" else "player",
                                  visibility=state, confidence=CONFIDENCE.get(flag),
                                  boxXYXY=box, centerXY=center)
        if objects.keys() != players | {"B"}:
            raise ValueError(f"Incomplete roster at {frame}")
        result[frame] = dict(frame=frame, objects=objects)
    return [result[f] for f in sorted(result)]


def contact_labels(lines: Iterable[str], *, players: set[str], frame_count: int) -> list[dict]:
    """One line per proposed rally, with independent action and technique labels."""
    result = []
    for group, line in enumerate(filter(str.strip, lines), 1):
        for token in line.split():
            number, actor, action, technique, level, error = token.split(",")
            frame, radius = int(number), int(error)
            if not 0 <= frame < frame_count or not 0 <= radius < frame_count:
                raise ValueError(f"Invalid time: {token}")
            if result and frame < result[-1]["frame"]:
                raise ValueError(f"Unordered contacts: {token}")
            if (actor not in players | {"?"} or action not in ACTIONS
                    or technique not in TECHNIQUES or level not in CONFIDENCE):
                raise ValueError(f"Invalid contact: {token}")
            result.append(dict(frame=frame, group=group, actor=None if actor == "?" else actor,
                               action=action, technique=technique, confidence=CONFIDENCE[level],
                               uncertaintyFrames=radius))
    return result


def match_frames(left: Sequence[int], right: Sequence[int], tolerance: int) -> list[tuple[int, int]]:
    """Maximize ordered one-to-one matches, then minimize total absolute frame error."""
    if tolerance < 0 or list(left) != sorted(left) or list(right) != sorted(right):
        raise ValueError("Expected nonnegative tolerance and ordered inputs")
    previous = [(0, 0)] * (len(right) + 1)
    steps = [bytearray(len(right) + 1) for _ in range(len(left) + 1)]
    for i, a in enumerate(left, 1):
        row = [(0, 0)]
        for j, b in enumerate(right, 1):
            best, step = (previous[j], 1) if previous[j] >= row[-1] else (row[-1], 2)
            if abs(a - b) <= tolerance:
                count, score = previous[j - 1]
                candidate = count + 1, score - abs(a - b)
                if candidate > best:
                    best, step = candidate, 3
            steps[i][j] = step
            row.append(best)
        previous = row
    i, j = len(left), len(right)
    pairs = []
    while i and j:
        step = steps[i][j]
        if step == 3:
            pairs.append((i - 1, j - 1))
        i -= bool(step & 1)
        j -= bool(step & 2)
    return pairs[::-1]


def compare_boxes(a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
    """Return IoU and center separation in native pixels for two valid boxes."""
    w, h = (max(0, min(a[k+2], b[k+2]) - max(a[k], b[k])) for k in (0, 1))
    area = sum((x1-x0)*(y1-y0) for x0, y0, x1, y1 in (a, b))
    distance = math.hypot(*(a[k]+a[k+2]-b[k]-b[k+2] for k in (0, 1))) / 2
    return w*h / (area - w*h), distance
