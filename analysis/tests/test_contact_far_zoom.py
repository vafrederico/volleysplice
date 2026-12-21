import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from analysis import contact_pose as pose
from analysis import contact_tracking_predict as cli


class FarZoomTests(unittest.TestCase):
    anchors = [[350, 180, 380, 260], [580, 190, 610, 270]]

    def test_view_clamps_to_source_and_rejects_bad_anchors(self):
        view = pose._far_view(self.anchors)
        self.assertEqual((view.x, view.y, view.width, view.height), (320, 136, 320, 160))
        for boxes in ([[0, 0, 960, 540]], [[900, 490, 958, 540]], [[0, 0, 120, 50]]):
            v = pose._far_view(boxes)
            self.assertEqual(v.width, 2 * v.height)
            self.assertEqual(v.width % 32, 0)
            self.assertTrue(0 <= v.x <= 960 - v.width and 0 <= v.y <= 540 - v.height)
        for bad in ([], [[0, 0, 1]], [[1, 2, 0, 4]], [[0, 0, np.nan, 100]], [[0, 0, 961, 10]]):
            with self.assertRaises(ValueError):
                pose._far_view(bad)

    def test_extra_pass_reuses_wide_and_adds_only_new_untruncated_people(self):
        frame = np.random.default_rng(7).integers(0, 256, (540, 960, 3), np.uint8)
        primary = np.zeros((1, 56, 12600), np.float16)
        center = np.zeros((1, 56, 8820), np.float16)
        zoom = np.zeros_like(primary)
        primary[0, :8, 0] = [640, 80, 40, 100, .5, 640, 80, .75]
        zoom[0, :5, 0] = [640, 312, 120, 225, .99]  # stronger duplicate of primary
        zoom[0, :8, 1] = [320, 240, 80, 120, .25, 320, 180, .5]
        zoom[0, :5, 2] = [330, 240, 80, 120, .2]  # duplicate within far view
        zoom[0, :5, 3] = [35, 240, 80, 120, .9]  # clipped left
        zoom[0, :5, 4] = [820, 450, 80, 120, .8]  # clipped bottom
        zoom[0, :5, 5] = [950, 220.5, 80, 75, .8]  # only 25 source pixels tall
        wide = Mock(dtype=np.float16)
        wide.run.side_effect = [primary, zoom]
        narrow = Mock(dtype=np.float16)
        narrow.run.return_value = center
        with patch.object(pose, "_Runtime", side_effect=[wide, narrow]) as runtime:
            detector = pose.DualPoseDetector("wide", "center", far_anchors=self.anchors)
            boxes, points = detector.detect(frame)
        self.assertEqual(runtime.call_count, 2)
        self.assertEqual(wide.run.call_count, 2)
        self.assertEqual(narrow.run.call_count, 1)
        expected = cv2.resize(frame[136:296, 320:640], (1280, 480))
        expected = (expected[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255).astype(np.float16)
        np.testing.assert_array_equal(wide.run.call_args.args[0][0], expected)
        np.testing.assert_allclose(boxes, [[465, 202.5, 495, 277.5, .5], [390, 196, 410, 236, .25]])
        np.testing.assert_allclose(points[:, 0], [[480, 240, .75], [400, 196, .5]])

    def test_far_pass_can_be_empty_and_caps_at_twenty(self):
        view = pose._far_view(self.anchors)
        raw = np.zeros((1, 56, 12600), np.float32)
        empty = pose._decode_far(raw, view)
        self.assertEqual(empty[1].shape, (0, 17, 3))
        for i in range(25):
            raw[0, :5, i] = [20 + i * 48, 200, 24, 100, .8 - .01 * i]
        boxes, _ = pose._merge(empty, pose._decode_far(raw, view), strict=True)
        self.assertEqual(len(boxes), 20)
        self.assertAlmostEqual(boxes[-1, 4], .61)

    def test_cli_requires_dual_and_uses_only_valid_far_anchors(self):
        roster = {
            "players": ["A", "B"],
            "sides": [[0, ["A"]], [9, ["B"]]],
            "anchors": [[0, "A", self.anchors[0]], [6, "B", self.anchors[0]]],
            "ignored": [[6, 9]],
        }
        cap = Mock()
        cap.get.side_effect = lambda k: 30 if k == cv2.CAP_PROP_FPS else 24
        with (tempfile.TemporaryDirectory() as temp,
              patch.dict("sys.modules", {"analysis.contact_attribution": Mock()}),
              patch.object(cli.cv2, "VideoCapture", return_value=cap),
              patch.object(cli, "_audio", side_effect=RuntimeError("stop after detector setup")),
              patch.object(cli, "DualPoseDetector") as dual,
              patch("sys.stderr", new_callable=io.StringIO) as errors):
            source = Path(temp) / "input"
            source.write_text(json.dumps(roster))
            args = [arg for flag in ("--video", "--roster", "--motion", "--actor")
                    for arg in (flag, str(source))]
            args.extend(["--far-zoom", "--output", temp])
            with self.assertRaises(SystemExit):
                cli.main([*args, "--pose-packed", str(source)])
            self.assertIn("--far-zoom requires --pose-wide", errors.getvalue())
            args.extend(["--pose-wide", str(source), "--pose-center", str(source)])
            with self.assertRaises(SystemExit):
                cli.main(args)
            self.assertIn("outside ignored time", errors.getvalue())
            dual.assert_not_called()
            roster["anchors"].append([12, "A", self.anchors[1]])
            source.write_text(json.dumps(roster))
            with self.assertRaisesRegex(RuntimeError, "stop after detector setup"):
                cli.main(args)
            dual.assert_called_once_with(source, source, threads=2, far_anchors=[self.anchors[1]])
