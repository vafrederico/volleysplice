import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from analysis import distilled_inference as inference


class DistilledInferenceTests(unittest.TestCase):
    def test_one_decode_feeds_sequential_motion_and_even_encoder_ticks(self):
        pts = np.array([0., .24, .51, .76, 1.01])
        times = np.arange(5) / 4
        frames = np.random.default_rng(72).integers(256, size=(5, 108, 192, 3), dtype=np.uint8)

        def run(workers):
            cap = Mock()
            cap.grab.side_effect = [True]*5 + [False]
            cap.retrieve.side_effect = [(True, frame) for frame in frames]
            cap.get.side_effect = pts * 1000
            encoder = Mock()
            encoder.run.side_effect = lambda _, inputs: (inputs["image"][:, :, 100, 100],)
            with patch.object(cv2, "VideoCapture", return_value=cap):
                result = inference.visual_inputs(
                    "test.mp4", pts, np.arange(5), times, inference.FeatureConfig(), encoder, workers)
            cap.release.assert_called_once()
            self.assertEqual(cap.retrieve.call_count, 5)
            self.assertEqual(encoder.run.call_count, 3)
            return result

        serial, parallel = run(1), run(2)
        for expected, actual in zip(serial, parallel, strict=True):
            np.testing.assert_array_equal(expected, actual)
        visual, tokens, quality = parallel
        self.assertEqual(len(visual), 5)
        np.testing.assert_allclose(quality[:, 5], [0., .01, .01])
        for i, frame in enumerate(frames[::2]):
            tensor, _, _ = inference.mobile.preprocess_frame(frame)
            np.testing.assert_array_equal(tokens[i], tensor[:, 100, 100])

    def test_mismatched_graph_fails_before_session_creation(self):
        with TemporaryDirectory() as tmp, patch.object(inference, "cpu_session") as session:
            root = Path(tmp)
            entry = {"directory": "recall", "embeddingPrecision": "fp16-rounded",
                     "files": {"encoder": {"name": "encoder.onnx", "sha256": "0"*64}}}
            (root / "manifest.json").write_text(json.dumps({"variants": {"high-recall": entry}}))
            (root / "recall").mkdir()
            (root / "recall/encoder.onnx").write_bytes(b"changed")
            with patch.object(inference, "MODELS", root), self.assertRaisesRegex(ValueError, "Incorrect encoder"):
                inference.predict(Path("unused"), "high-recall", 2)
            session.assert_not_called()
