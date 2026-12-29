import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from analysis import contact_attribution, contact_joint, contact_landmarks as lm
from analysis import contact_tracking_predict as cli


class LandmarkTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((540, 960, 3), np.uint8)
        self.frame[:, :480] = [100, 30, 80]
        self.frame[:, 480:] = [40, 120, 20]
        self.near = np.tile([True, False], (6, 1))
        self.boxes = np.zeros((6, 3, 5), np.float32)
        self.pose = np.zeros((6, 3, 17, 3), np.float32)
        self.crops = np.zeros((6, 3, 32, 16, 3), np.uint8)
        for t in range(6):
            i, j = t % 2, 1 - t % 2
            self.boxes[t, i] = [215, 210, 285, 410, .96]
            self.boxes[t, j] = [580, 210, 620, 310, .93]
            self.pose[t, i] = [250, 300, .98]
            self.pose[t, j] = [600, 275, .95]
            self.crops[t, i] = self.frame[300, 250]
            self.crops[t, j] = self.frame[275, 600]
        self.anchors = [(0, p, self.boxes[0, p, :4]) for p in range(2)]

    def test_stripes_match_interleaved_pixels_and_numpy_percentiles(self):
        crops = np.random.default_rng(37).integers(256, size=(512, 32, 16, 3), dtype=np.uint8)
        crops[1], crops[2] = 0, 255
        for batch in (crops[:1], crops[::3], crops):
            pixels = batch[:, 2:32, 5:11].reshape(len(batch), 6, 5, 6, 3).astype(np.float32)
            b, g, r = np.moveaxis(pixels, -1, 0)
            v = (b + g + r) / 3
            a = np.stack([v / 38, (r - g) / 7, (b - g) / 7], axis=-1)
            low, high = np.percentile(v, [20, 80], axis=(2, 3)) / 40
            reference = np.concatenate([
                a.mean((2, 3)), a.std((2, 3)) * .7,
                low[..., None], high[..., None],
                np.abs(np.diff(v, axis=2)).mean((2, 3))[..., None] / 20,
                np.abs(np.diff(v, axis=3)).mean((2, 3))[..., None] / 20,
            ], -1).reshape(len(batch), 60)
            actual = lm._stripes(batch)
            self.assertEqual(actual.shape, reference.shape)
            self.assertEqual(actual.dtype, reference.dtype)
            self.assertEqual(actual.tobytes(), reference.tobytes())

    def test_stream_shape_order_and_padding(self):
        out = np.empty((6, 3, 7, 13), np.float32)
        data = lm.extract((self.frame for _ in range(6)), self.boxes, self.pose, out=out)
        self.assertIs(out, data)
        np.testing.assert_array_equal(data[0, 0], data[1, 1])
        np.testing.assert_array_equal(data[:, 2], 0)
        self.assertFalse(np.array_equal(data[0, 0], data[0, 1]))
        for length in (5, 7):
            with self.assertRaises(ValueError):
                lm.extract([self.frame] * length, self.boxes, self.pose)
        with self.assertRaises(ValueError):
            lm.describe_frame(self.frame[:200], self.boxes[0], self.pose[0])

    def test_both_views_handle_slot_permutations_and_missing_detections(self):
        self.boxes[2] = 0
        expected = np.tile([[0, 1], [1, 0]], (3, 1))
        expected[2] = -1
        data = lm.extract([self.frame] * 6, self.boxes, self.pose)
        for ids in lm.track_views(
            self.boxes, self.crops, self.pose, self.anchors, self.near, data
        ):
            np.testing.assert_array_equal(ids, expected)
        for ids in lm.track_views(self.boxes, self.crops, self.pose, [], self.near, data):
            np.testing.assert_array_equal(ids, -1)

    def test_templates_keep_original_slots_and_accept_short_recordings(self):
        data = lm.extract([self.frame] * 6, self.boxes, self.pose)
        args = (self.boxes, self.crops, self.pose, self.anchors, self.near, data)
        first, second = lm.track_views(*args)
        a, b, maps = lm.track_views(*args, templates=True)
        np.testing.assert_array_equal(first, a)
        np.testing.assert_array_equal(second, b)
        self.assertIsNone(maps)
        self.assertIsNone(lm.track_views(
            self.boxes, self.crops, self.pose, [], self.near, data, templates=True
        )[2])
        with self.assertRaises(ValueError):
            lm.track_views(*args, templates=True, valid=np.ones(7, bool))
        tiled = [np.concatenate([arr] * 60) if isinstance(arr, np.ndarray) else arr for arr in args]
        a, b, maps = lm.track_views(*tiled, templates=True, valid=np.ones(360, bool))
        np.testing.assert_array_equal(a, np.tile(first, (60, 1)))
        np.testing.assert_array_equal(b, np.tile(second, (60, 1)))
        for view in maps:
            self.assertEqual(view.shape, (360, 2, 2))
            np.testing.assert_allclose(view.sum(-1), 1, atol=1e-6)

    def test_template_votes_correct_isolated_swaps_and_skip_ignored_ticks(self):
        ticks = 360
        features = np.ones((ticks, 2, 7, 13), np.float32)
        features[:, 1] = -1
        base = np.zeros((ticks, 2, 2), np.float32)
        visible = np.ones((ticks, 2), bool)
        valid = np.ones(ticks, bool)
        valid[250:265] = False
        index = np.tile(np.arange(2), (ticks, 1))
        strength = np.full(index.shape, .959, np.float32)
        links = (index, index, strength, strength)
        swapped = index.copy()
        swapped[[143, 251]] = [1, 0]
        swapped[202] = -1
        maps = lm._template_maps(features, base, visible, valid, links, (swapped, swapped))
        p = np.tile(np.eye(2, dtype=np.float32), (ticks, 1, 1))
        result = lm.combine(p, p, maps)
        np.testing.assert_array_equal(result[143].argmax(-1), [1, 0])
        np.testing.assert_array_equal(result[202], p[202])
        np.testing.assert_array_equal(result[251], p[251])
        np.testing.assert_allclose(result.sum(-1), 1., atol=1e-6)
        np.testing.assert_array_equal(strength, np.full(index.shape, .959, np.float32))
        np.testing.assert_array_equal(lm.combine(p, 1 - p, None), .5)
        with self.assertRaises(ValueError):
            lm.combine(p, p[:, :1], maps)
        with self.assertRaises(ValueError):
            lm.combine(p, p, (maps[0],))

    def test_joint_prediction_averages_scores_and_uses_primary_boxes(self):
        ids = np.tile([[0, 1], [1, 0]], (3, 1))
        scene = np.zeros((6, 88), np.float32)
        x = np.zeros((6, 2, 199), np.float32)
        meta = SimpleNamespace(custom_metadata_map={"contact.sequence": "{}"})
        with (
            patch.object(lm, "track_views", return_value=(ids, ids[:, ::-1])),
            patch.object(contact_attribution, "features", side_effect=[(scene, x), (scene, x + 1)]) as inputs,
            patch("analysis.contact_trajectory.trajectory_features") as paths,
            patch.object(contact_joint, "_session") as session,
            patch.object(contact_joint, "team_outputs") as score,
            patch.object(contact_joint.contact_context_actor, "predict") as context,
            patch.object(contact_joint.contact_sequence, "predict", return_value=[]) as decode,
        ):
            session.return_value.get_modelmeta.return_value = meta
            score.side_effect = [
                dict(u=scene[:, :2] + v, a=scene[:, :5] + v, p=x[:, :, :2] + v)
                for v in (.25, .75)
            ]
            _, actual, tracks = contact_joint.predict_cached(
                team_path="model", context_path=None, players=["A", "B"], fps=30,
                anchors=self.anchors, near=self.near, valid=np.ones(6, bool), boxes=self.boxes,
                crops=self.crops, gray=np.zeros((6, 144, 256), np.uint8), pose=self.pose,
                audio=np.zeros((6, 36), np.float32), landmarks=np.zeros((6, 3, 7, 13), np.float32)
            )
        context.assert_not_called()
        paths.assert_called_once()
        for call in inputs.call_args_list:
            self.assertIs(call.kwargs["trajectories"], paths.return_value)
        self.assertEqual(score.call_count, 2)
        for key in ("u", "a", "p"):
            np.testing.assert_array_equal(decode.call_args.kwargs[key], .5)
        np.testing.assert_array_equal(actual, ids)
        np.testing.assert_allclose(tracks[:, 0, 4], .96)

    def test_cli_collects_descriptors_in_the_same_video_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input"
            path.write_text(json.dumps(dict(
                players=["A", "B"], sides=[[0, ["A"]]], anchors=[[0, "A", [215, 210, 285, 410]]]
            )), encoding="utf-8")
            args = ["--landmarks", "--video", str(path), "--pose-packed", str(path),
                    "--roster", str(path), "--output", directory]
            cap = Mock()
            cap.get.side_effect = lambda k: 30 if k == cv2.CAP_PROP_FPS else 6
            cap.grab.return_value = True
            cap.retrieve.return_value = True, self.frame
            with (
                patch.object(cli.cv2, "VideoCapture", return_value=cap),
                patch.object(cli, "PackedPoseDetector") as detector,
                patch.object(cli, "_audio"), patch.object(cli, "_write"),
                patch.object(contact_joint, "predict_cached", return_value=([], [], [])) as infer,
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()),
            ):
                detector.return_value.detect.return_value = self.boxes[0, :2], self.pose[0, :2]
                with self.assertRaises(SystemExit):
                    cli.main([*args, "--motion", str(path), "--actor", str(path)])
                cli.main([*args, "--team", str(path)])
            self.assertEqual(cap.retrieve.call_count, 2)
            kwargs = infer.call_args.kwargs
            self.assertIsNone(kwargs["context_path"])
            np.testing.assert_array_equal(
                kwargs["landmarks"], lm.extract([self.frame] * 2, kwargs["boxes"], kwargs["pose"])
            )
