import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from analysis.contact_pose import (
    DualPoseDetector, PackedPoseDetector, PoseDetector,
    decode, decode_dual, decode_packed,
    preprocess, preprocess_dual, preprocess_packed,
)


class ContactPoseTests(unittest.TestCase):
    def test_static_half_precision_runtime_adapter(self):
        runtime = Mock()
        session = runtime.InferenceSession.return_value
        session.get_inputs.return_value = [
            SimpleNamespace(name="images", type="tensor(float16)", shape=[1, 3, 384, 640])
        ]
        session.get_outputs.return_value = [
            SimpleNamespace(type="tensor(float16)", shape=[1, 56, 5040])
        ]
        session.run.return_value = [np.zeros((1, 56, 5040), np.float16)]
        with patch.dict("sys.modules", {"onnxruntime": runtime}):
            detector = PoseDetector("model.onnx", threads=2)
            boxes, points = detector.detect(np.zeros((540, 960, 3), np.uint8))
            self.assertEqual(runtime.SessionOptions.return_value.intra_op_num_threads, 2)
            self.assertEqual(session.run.call_args.args[1]["images"].dtype, np.float16)
            self.assertEqual(boxes.shape, (0, 5))
            self.assertEqual(points.shape, (0, 17, 3))
            session.get_outputs.return_value[0].shape = [1, 300, 57]
            with self.assertRaises(ValueError):
                PoseDetector("nms.onnx")

    def test_resize_pad_rgb_and_normalization(self):
        frame = np.random.default_rng(2026).integers(256, size=(540, 960, 3), dtype=np.uint8)
        expected = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_LINEAR)
        actual = preprocess(frame)
        self.assertTrue(actual.flags.c_contiguous)
        self.assertEqual(actual.shape, (1, 3, 384, 640))
        np.testing.assert_allclose(actual[0, :, :12], 114 / 255)
        np.testing.assert_allclose(actual[0, :, -12:], 114 / 255)
        np.testing.assert_allclose(actual[0, :, 12:-12], expected.transpose(2, 0, 1)[::-1] / 255)
        np.testing.assert_array_equal(preprocess(frame, np.float16), actual.astype(np.float16))

    def test_nms_restores_unclipped_points_and_clips_boxes(self):
        raw = np.zeros((1, 56, 5040), np.float32)
        raw[0, :5, :5] = np.array([
            [95, 100, 40, 100, .6],     # lower score overlap
            [100, 100, 40, 100, .8],
            [10, 14, 40, 40, .9],       # extends beyond top and left
            [610, 368, 80, 50, .5],     # extends beyond bottom and right
            [200, 250, 60, 60, .085],   # exclusive score threshold
        ]).T
        raw[0, 5:8, 2] = [6, 10, .765]
        raw[0, -3:, 1] = [22, 30, .66]
        boxes, points = decode(raw)
        np.testing.assert_allclose(boxes, [
            [0, 0, 45, 33, .9], [120, 57, 180, 207, .8], [855, 496.5, 960, 540, .5]
        ])
        self.assertEqual(points.shape, (3, 17, 3))
        np.testing.assert_allclose(points[0, 0], [9, -3, .765])
        np.testing.assert_allclose(points[1, -1], [33, 27, .66])
        self.assertEqual(raw[0, 6, 2], 10)

    def test_size_filter_after_clipping_and_empty_shapes(self):
        raw = np.zeros((1, 56, 5040), np.float16)
        raw[0, :5, :3] = np.array([
            [0, 100, 8, 80, .9], [200, 0, 40, 50, .8], [300, 60, 40, 16, .88]
        ]).T
        boxes, points = decode(raw)
        self.assertEqual(boxes.shape, (0, 5))
        self.assertEqual(points.shape, (0, 17, 3))
        self.assertEqual(points.dtype, np.float32)

    def test_top_candidates_and_output_limit(self):
        raw = np.zeros((1, 56, 5040), np.float32)
        for i in range(21):
            raw[0, :5, i] = [15 + 30 * i, 100, 16, 50, .99 - .01 * i]
        boxes, _ = decode(raw)
        self.assertEqual(len(boxes), 20)
        self.assertAlmostEqual(boxes[-1, 4], .8)
        raw[0, :5, 21:201] = np.array([300, 40, 1, 1, 1])[:, None]
        self.assertEqual(len(decode(raw)[0]), 0)

    def test_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            preprocess(np.zeros((540, 960, 3), np.float32))
        with self.assertRaises(ValueError):
            preprocess(np.zeros((540, 960), np.uint8))
        with self.assertRaises(ValueError):
            decode(np.zeros((1, 5040, 56), np.float32))

    def test_dual_and_packed_region_boundaries(self):
        image = np.random.default_rng(0).integers(256, size=(540, 960, 3), dtype=np.uint8)
        wide, center = preprocess_dual(image)
        packed = preprocess_packed(image)
        self.assertEqual(wide.shape, (1, 3, 480, 1280))
        self.assertEqual(center.shape, (1, 3, 448, 960))
        self.assertEqual(packed.shape, (1, 3, 736, 832))
        for tensor, crop in [
            (wide, image[180:540]),
            (center[:, :, 14:-14], image[170:422, 192:768]),
            (packed[:, :, :333], image[156:540]),
            (packed[:, :, 372:], image[194:418, 224:736]),
        ]:
            expected = cv2.resize(crop, tensor.shape[:1:-1], interpolation=cv2.INTER_LINEAR)
            np.testing.assert_array_equal(tensor[0, ::-1].transpose(1, 2, 0),
                                          expected.astype(np.float32) / 255)
        np.testing.assert_allclose(center[:, :, :14], 114 / 255)
        np.testing.assert_allclose(center[:, :, -14:], 114 / 255)
        np.testing.assert_allclose(packed[:, :, 333:372], 114 / 255)
        half = (*preprocess_dual(image, np.float16), preprocess_packed(image, np.float16))
        for fp16, fp32 in zip(half, (wide, center, packed)):
            self.assertTrue(fp16.flags.c_contiguous)
            np.testing.assert_array_equal(fp16.view(np.uint16), fp32.astype(np.float16).view(np.uint16))

    def test_all_input_bytes_match_float_division_before_rounding(self):
        image = np.zeros((540, 960, 3), np.uint8)
        image[:, :768] = np.repeat(np.arange(256, dtype=np.uint8), 3)[None, :, None]
        resized = cv2.resize(image[180:], (1280, 480), interpolation=cv2.INTER_LINEAR)
        expected = resized.transpose(2, 0, 1)[::-1].astype(np.float32) / 255
        self.assertEqual(len(np.unique(resized)), 256)
        for dtype in (np.float32, np.float16):
            wide, _ = preprocess_dual(image, dtype)
            np.testing.assert_array_equal(wide[0], expected.astype(dtype))

    def test_dual_merge_prefers_wide_on_overlap_and_sorts_new_people(self):
        wide = np.zeros((1, 56, 12600), np.float32)
        center = np.zeros((1, 56, 8820), np.float32)
        wide[0, :8, 0] = [640, 160, 80, 160, .4, 640, 100, .75]
        center[0, :5, 0] = [480, 231, 100, 200, .9]  # duplicate, even with higher confidence
        center[0, :8, 1] = [180, 214, 60, 100, .8, 180, 164, .25]
        center[0, :5, 2] = [920, 214, 40, 120, .9]  # small person at outer edge
        center[0, :5, 3] = [350, 380, 40, 100, .8]  # center crop truncation
        boxes, points = decode_dual(wide, center)
        np.testing.assert_allclose(boxes, [[282, 260, 318, 320, .8], [450, 240, 510, 360, .4]])
        np.testing.assert_allclose(points[:, 0], [[300, 260, .25], [480, 255, .75]])
        with self.assertRaises(ValueError):
            decode_dual(center, wide)

    def test_packed_transforms_views_separately_and_ignores_gap(self):
        raw = np.zeros((1, 56, 12558), np.float32)
        raw[0, :8, 0] = [416, 166.5, 52, 111, .5, 416, 111, .75]
        raw[0, :8, 1] = [208, 554, 52, 130, .3, 208, 463, .25]
        raw[0, :5, 2] = [400, 350, 100, 200, .9]
        raw[0, :5, 3] = [400, 150, 100, 200, .049]
        boxes, points = decode_packed(raw)
        np.testing.assert_allclose(boxes, [[450, 284, 510, 412, .5], [336, 266, 368, 346, .3]])
        np.testing.assert_allclose(points[:, 0], [[480, 284, .75], [352, 250, .25]])
        self.assertEqual(decode_packed(np.zeros_like(raw))[1].shape, (0, 17, 3))

    def test_multiview_cpu_adapters(self):
        runtime = Mock()

        def session(width, height, count):
            model = Mock()
            model.get_inputs.return_value = [
                SimpleNamespace(name="rgb", type="tensor(float16)", shape=[1, 3, height, width])
            ]
            model.get_outputs.return_value = [
                SimpleNamespace(type="tensor(float16)", shape=[1, 56, count])
            ]
            model.run.return_value = [np.zeros((1, 56, count), np.float16)]
            return model

        models = [session(1280, 480, 12600), session(960, 448, 8820), session(832, 736, 12558)]
        runtime.InferenceSession.side_effect = models
        with patch.dict("sys.modules", {"onnxruntime": runtime}):
            dual = DualPoseDetector("wide.onnx", "center.onnx")
            packed = PackedPoseDetector("packed.onnx")
            for detector in (dual, packed):
                boxes, points = detector.detect(np.zeros((540, 960, 3), np.uint8))
                self.assertEqual(boxes.shape, (0, 5))
                self.assertEqual(points.shape, (0, 17, 3))
            for model in models:
                tensor = model.run.call_args.args[1]["rgb"]
                self.assertEqual(tensor.dtype, np.float16)
                self.assertEqual(list(tensor.shape), model.get_inputs()[0].shape)
