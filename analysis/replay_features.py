"""Compute roster-independent features while the next pose batches run."""

from time import perf_counter

import numpy as np

from .contact_motion import measure_slots
from .contact_trajectory import R, _stabilize, trajectory_features


_BLOCK = 192
# R observations for the fit, two for projection and one for frame differences.
_CONTEXT = R + 2 + 1


def _measure(gray, boxes, origin, start, stop):
    before = perf_counter()
    camera = _stabilize(gray, origin)
    paths = trajectory_features(gray, boxes, camera=camera)
    maps = measure_slots(gray, boxes)
    # Preserve the cumulative camera displacement at the next block's first
    # context frame. Resetting this to zero can change float32 trajectories.
    part = tuple(x[start:stop] for x in (paths, *maps))
    return camera[stop - _CONTEXT].copy(), part, perf_counter() - before


class FeatureBlocks:
    """Read only complete ticks, keeping one block in flight and its two margins."""

    def __init__(self, pool):
        self._pool = pool
        self._start = 0
        self._origin = None
        self._pending = None
        self._parts = []
        self.seconds = 0.

    def _collect(self):
        if self._pending is not None:
            self._origin, part, duration = self._pending.result()
            self.seconds += duration
            self._parts.append(part)
            self._pending = None

    def submit(self, arrays, ready):
        """Consume a completed prefix, including right context unless at EOF."""
        boxes, _, gray, _ = arrays
        while self._start < len(gray):
            stop = self._start + _BLOCK
            if stop + _CONTEXT > ready:
                if ready < len(gray):
                    return
                stop = len(gray)
            self._collect()
            left = max(0, self._start - _CONTEXT)
            window = slice(left, stop + _CONTEXT)
            self._pending = self._pool.submit(
                _measure, gray[window], boxes[window], self._origin,
                self._start - left, stop - left,
            )
            self._start = stop

    def result(self):
        self._collect()
        paths, *maps = (np.concatenate(parts) for parts in zip(*self._parts))
        return paths, maps
