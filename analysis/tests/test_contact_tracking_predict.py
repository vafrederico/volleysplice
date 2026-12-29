import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from analysis import contact_tracking_predict as cli


class ContactTrackingPredictTests(unittest.TestCase):
    def setUp(self):
        self.roster = {
            "players": ["A", "B"],
            "anchors": [[0, "A", [0, 0, 80, 160]], [19, "B", [340, 265, 435, 420]]],
            "sides": [[0, ["A"]], [7, ["B"]]],
            "ignored": [[6, 12]],
        }

    def test_source_frame_grid_and_half_open_ranges(self):
        players, anchors, near, valid = cli._roster(self.roster, 20, 6)
        self.assertEqual(players, ["A", "B"])
        self.assertEqual(anchors[1], (3, 1, [340, 265, 435, 420]))
        np.testing.assert_array_equal(near, [[1, 0], [1, 0], [0, 1], [0, 1]])
        np.testing.assert_array_equal(valid, [True, False, True, True])

    def test_invalid_sides_and_boxes(self):
        for value in ([], [[1, ["A"]]], [[0, ["Z"]]], [[0, ["A"]], [0, ["B"]]]):
            with self.assertRaises(ValueError):
                cli._roster(dict(self.roster, sides=value), 20, 6)
        for value in ([], [[20, "A", [0, 0, 10, 10]]], [[0, "B", [0, 10, 90, 550]]]):
            with self.assertRaises(ValueError):
                cli._roster(dict(self.roster, anchors=value), 20, 6)

    def test_visual_sampling_and_crop_resampling(self):
        image = np.random.default_rng(52).integers(0, 256, (540, 960, 3), np.uint8)
        cap = Mock()
        cap.grab.return_value = True
        cap.retrieve.return_value = (True, image)
        detector = Mock()
        detector.detect.return_value = (
            np.array([[15.8, 37., 84.4, 211.3, .9]], np.float32),
            np.ones((1, 17, 3), np.float32),
        )
        boxes, crops, gray, pose = cli._visual(cap, detector, 7, 3)
        self.assertEqual(cap.grab.call_count, 7)
        self.assertEqual(detector.detect.call_count, 3)
        self.assertEqual(boxes.shape, (3, 20, 5))
        np.testing.assert_array_equal(boxes[:, 1:], 0)
        np.testing.assert_array_equal(pose[:, 0], 1)
        small = cv2.resize(image, (256, 144), interpolation=cv2.INTER_AREA)
        np.testing.assert_array_equal(gray[2], cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        medium = cv2.resize(image[37:211, 15:84], (40, 80), interpolation=cv2.INTER_LINEAR)
        np.testing.assert_array_equal(crops[0, 0], cv2.resize(medium, (16, 32), interpolation=cv2.INTER_AREA))

    def test_audio_and_duration_guard(self):
        with patch.object(cli.subprocess, "check_output", return_value=np.zeros(16000, "<f4").tobytes()):
            features = cli._audio("aligned.wav", 10)
            self.assertEqual(features.shape, (10, 36))
            self.assertTrue(np.isfinite(features).all())
            with self.assertRaises(ValueError):
                cli._audio("aligned.wav", 16)

    def test_parallel_visual_preserves_tick_order_landmarks_and_partial_tail(self):
        class Detector:
            def detect(self, image):
                x = int(image[0, 0, 0])
                return (np.float32([[x, 3, x + 40, 78, .8]]),
                        np.full((1, 17, 3), x, np.float32))

        def extract(workers):
            cap = Mock()
            cap.retrieve.side_effect = [(True, np.full((54, 96, 3), i, np.uint8)) for i in range(9)]
            marks = np.empty((9, 20, 7, 13), np.float32)
            arrays = cli._visual(cap, Detector(), 50, 6, landmarks=marks, workers=workers)
            self.assertEqual(cap.grab.call_count, 50)
            self.assertEqual(cap.retrieve.call_count, 9)
            return (*arrays, marks)

        for serial, parallel in zip(extract(1), extract(3)):
            np.testing.assert_array_equal(serial, parallel)

    def test_parallel_visual_propagates_failed_last_tick(self):
        cap = Mock()
        cap.retrieve.return_value = True, np.zeros((540, 960, 3), np.uint8)
        detector = Mock()
        detector.detect.side_effect = RuntimeError("inference failed")
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            cli._visual(cap, detector, 2, 3, workers=2)

    def test_existing_outputs_survive_and_new_file_is_rolled_back(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            (out/"tracks.npz").write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                cli._write(out, [], np.zeros((2, 2), int), np.zeros((2, 2, 5)), ["A", "B"], 3)
            self.assertFalse((out/"events.jsonl").exists())
            self.assertEqual((out/"tracks.npz").read_bytes(), b"keep")

    def test_cli_both_detector_modes_and_export_contract(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root/"input"
            source.write_text(json.dumps(self.roster), encoding="utf-8")
            cap = Mock()
            cap.get.side_effect = lambda key: 60 if key == cv2.CAP_PROP_FPS else 20
            cap.grab.return_value = True
            cap.retrieve.return_value = True, np.zeros((54, 96, 3), np.uint8)
            detector = Mock()
            detector.detect.return_value = np.empty((0, 5)), np.empty((0, 17, 3))
            fake = Mock()
            boxes = np.zeros((4, 2, 5), np.float32)
            boxes[0, 1] = [3, 5, 13, 25, .7]
            ids = np.full((4, 2), -1, np.int32)
            ids[0, 1] = 0
            fake.predict_cached.return_value = [{"frame": 0, "actor": "B"}], ids, boxes
            with (patch.dict(sys.modules, {"analysis.contact_attribution": fake}),
                  patch.object(cli.cv2, "VideoCapture", return_value=cap),
                  patch.object(cli, "_audio", return_value=np.zeros((4, 36))),
                  patch.object(cli, "PackedPoseDetector", return_value=detector) as packed,
                  patch.object(cli, "DualPoseDetector", return_value=detector) as dual):
                for mode, flags in (("pair", ["--pose-wide", "--pose-center"]), ("stack", ["--pose-packed"])):
                    output = root/mode
                    args = [v for flag in ["--video", "--roster", "--motion", "--actor", *flags]
                            for v in (flag, str(source))]
                    cli.main([*args, "--output", str(output)])
                    call = fake.predict_cached.call_args.kwargs
                    self.assertEqual(call["pose"].shape, (4, 20, 17, 3))
                    self.assertEqual(call["fps"], 60)
                    with np.load(output/"tracks.npz", allow_pickle=False) as saved:
                        self.assertEqual(set(saved), {"box", "center", "measured", "roster", "step"})
                        self.assertEqual(saved["step"].item(), 6)
                        np.testing.assert_array_equal(saved["roster"], ["A", "B"])
                        np.testing.assert_array_equal(saved["measured"], ids >= 0)
                        np.testing.assert_array_equal(saved["center"][0, 1], [8, 15])
                    self.assertEqual(json.loads((output/"events.jsonl").read_text())["actor"], "B")
                dual.assert_called_once_with(source, source, threads=2)
                packed.assert_called_once_with(source, threads=2)
                self.assertEqual(cap.release.call_count, 2)
