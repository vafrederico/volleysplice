import contextlib
import io
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from analysis import contact_tracking_predict as cli


class TrackingModelPairTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.paths = {}
        for key in (
            "video",
            "roster",
            "motion",
            "actor",
            "team",
            "context",
            "pose-packed",
            "pose-wide",
            "pose-center",
        ):
            self.paths[key] = self.root / key
            self.paths[key].touch()
        self.paths["roster"].write_text(
            json.dumps(
                {
                    "players": ["A", "B"],
                    "sides": [[0, ["A"]]],
                    "anchors": [[0, "A", [25, 50, 80, 220]], [0, "B", [290, 100, 330, 265]]],
                }
            ),
            encoding="utf-8",
        )

    def args(self, *keys, output="out"):
        flags = [
            item for k in ("video", "roster", *keys) for item in ("--" + k, str(self.paths[k]))
        ]
        return [*flags, "--output", str(self.root / output)]

    def test_all_incomplete_or_mixed_pairs_fail_before_media_access(self):
        with patch.object(cli.cv2, "VideoCapture") as cap:
            for present in itertools.product((False, True), repeat=4):
                names = tuple(
                    k
                    for k, selected in zip(("motion", "actor", "team", "context"), present)
                    if selected
                )
                if names in (("motion", "actor"), ("team", "context")):
                    continue
                with self.subTest(names=names), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as caught:
                        cli.main(self.args(*names, "pose-packed"))
                    self.assertEqual(caught.exception.code, 2)
            cap.assert_not_called()

    def test_missing_joint_model_files_fail_early(self):
        for key in ("team", "context"):
            with self.subTest(key=key), contextlib.redirect_stderr(io.StringIO()) as stderr:
                self.paths[key].unlink()
                with self.assertRaises(SystemExit):
                    cli.main(self.args("team", "context", "pose-packed"))
                self.assertIn(str(self.paths[key]), stderr.getvalue())
                self.paths[key].touch()

    def test_routes_both_model_pairs_with_each_pose_mode(self):
        cap = Mock()
        cap.get.side_effect = lambda key: 30 if key == cv2.CAP_PROP_FPS else 6
        modules = {"analysis.contact_attribution": Mock(), "analysis.contact_joint": Mock()}
        for module in modules.values():
            module.predict_cached.return_value = (
                [{"frame": 0, "actor": "A"}],
                np.zeros((2, 2), np.int32),
                np.zeros((2, 2, 5), np.float32),
            )
        visual = tuple(object() for _ in range(4))
        with (
            patch.dict(sys.modules, modules),
            patch.object(cli.cv2, "VideoCapture", return_value=cap),
            patch.object(cli, "_audio") as audio,
            patch.object(cli, "_visual", return_value=visual) as extract,
            patch.object(cli, "DualPoseDetector") as dual,
            patch.object(cli, "PackedPoseDetector") as packed,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            for name, pair in (
                ("analysis.contact_attribution", ("motion", "actor")),
                ("analysis.contact_joint", ("team", "context")),
            ):
                for detector, flags, options, workers in (
                    (packed, ("pose-packed",), [], 2),
                    (dual, ("pose-wide", "pose-center"), ["--workers", "1"], 1),
                ):
                    dest = pair[0] + "-" + flags[0]
                    for module in modules.values():
                        module.reset_mock()
                    cli.main([*self.args(*pair, *flags, output=dest), *options])
                    detector.assert_called_with(*(self.paths[k] for k in flags), threads=2)
                    extract.assert_called_with(cap, detector.return_value, 6, 3, workers=workers)
                    for key, module in modules.items():
                        self.assertEqual(module.predict_cached.call_count, int(key == name))
                    kwargs = modules[name].predict_cached.call_args.kwargs
                    paths = {key: path for key, path in kwargs.items() if key.endswith("_path")}
                    self.assertEqual(paths, {k + "_path": self.paths[k] for k in pair})
                    self.assertEqual(kwargs["players"], ["A", "B"])
                    self.assertEqual(kwargs["fps"], 30)
                    self.assertIs(kwargs["audio"], audio.return_value)
                    for key, value in zip(("boxes", "crops", "gray", "pose"), visual):
                        self.assertIs(kwargs[key], value)
                    self.assertTrue((self.root / dest / "events.jsonl").exists())
                    self.assertTrue((self.root / dest / "tracks.npz").exists())
