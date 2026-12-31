import tempfile
import unittest
from pathlib import Path

import numpy as np

from analysis.contact_viewer.build import prepare_tracks


class PlayerOverlayTests(unittest.TestCase):
    def test_full_timeline_preserves_exclusions_and_missing_boxes(self):
        video = dict(fps=30, frames=360, events=[], rallies=[[90, 96], [270, 279]])
        tracks = np.tile(np.array([10., 20., 30., 40., .9]), (120, 2, 1))
        valid = np.ones(120, bool)
        valid[60] = False
        tracks[61, 0, 4] = 0
        ids = np.zeros((120, 2), int)
        ids[61, 1] = -1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tracks.npz"
            np.savez(path, players=["A", "B"], tracks=tracks, ids=ids, valid=valid)
            samples = prepare_tracks(path, video)["samples"]
        self.assertEqual(set(samples), set(range(120)) - {60})
        self.assertEqual(samples[61], [None, [10, 20, 30, 40, 1]])
