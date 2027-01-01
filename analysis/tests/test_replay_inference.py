from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from importlib.util import find_spec
from itertools import cycle
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from analysis import replay_cache, replay_cuda as cuda, replay_inference as replay
from analysis.contact_attribution import features
from analysis.contact_tracking_predict import _visual_arrays
from analysis.contact_trajectory import trajectory_features
from analysis.replay_cpu import _compact, _WorkerSessions
from analysis.replay_features import FeatureBlocks


class ReplayInferenceTests(unittest.TestCase):
    def test_missing_setter_needs_close_measured_teammate_and_usable_window(self):
        stream = dict(p=np.array([[[.3, .7, 0, 0]], [[.54, .46, 0, 0]], [[.4, .6, 0, 0]]]),
                      valid=np.ones(3, bool), near=np.tile([True, True, False, False], (3, 1)))
        ids = np.tile([-1, 0, 1, 2], (3, 1))
        tracks = np.zeros((3, 4, 5), np.float32)
        tracks[1, 1] = [20, 30, 60, 130, .9]
        rows = [dict(action="set", frame=3, actor="A")]

        def pick():
            return replay._visible_setters(rows, stream, list("ABCD"), ids, tracks, 3)[0]

        self.assertEqual(pick()["actor"], "B")
        self.assertEqual(pick()["center960"], [40, 80])
        self.assertEqual(pick()["alternative"], "A")
        rows.append(dict(action="attack", frame=6, actor="B"))
        self.assertEqual(pick(), rows[0])
        rows.pop()
        ids[0, 0] = 3
        self.assertEqual(pick(), rows[0])
        ids[0, 0] = -1
        stream["valid"][0] = False
        self.assertEqual(pick(), rows[0])

    def test_pose_warmup_overlaps_distinct_sessions_without_graph_capture(self):
        barrier = Barrier(2, timeout=5)
        wide, center = Mock(), Mock()
        options = [Mock(), Mock()]

        def run(io, opts):
            opts.add_run_config_entry.assert_called_once_with("gpu_graph_id", "-1")
            barrier.wait()
            if io is wide.io:
                raise RuntimeError("wide setup failed")

        wide.session.run_with_iobinding.side_effect = run
        center.session.run_with_iobinding.side_effect = run
        runtime = SimpleNamespace(RunOptions=Mock(side_effect=options))
        with patch.dict(sys.modules, {"onnxruntime": runtime}):
            with self.assertRaisesRegex(RuntimeError, "wide setup failed"):
                cuda._warm_pose(wide, center)
        for model in (wide, center):
            self.assertIs(model.session.run_with_iobinding.call_args.args[0], model.io)

    @unittest.skipUnless(find_spec("onnx"), "Optional ONNX graph dependency")
    def test_ball_normalization_preserves_triplet_order_for_short_batches(self):
        import onnx
        from onnx import TensorProto, helper, numpy_helper
        from onnx.reference import ReferenceEvaluator

        def constant(name, value):
            tensor = numpy_helper.from_array(np.asarray(value))
            return helper.make_node("Constant", [], [name], value=tensor)

        inp = helper.make_tensor_value_info("images", TensorProto.UINT8, ["batch", 3, 288, 512, 3])
        nodes = [
            helper.make_node("Transpose", ["images"], ["channels"], perm=[0, 1, 4, 2, 3]),
            helper.make_node("Cast", ["channels"], ["pixels"], to=TensorProto.FLOAT),
            constant("offset", np.float32(114)),
            helper.make_node("Sub", ["pixels", "offset"], ["centered"]),
            constant("scale", np.float32(60)),
            helper.make_node("Div", ["centered", "scale"], ["normalized"]),
        ]
        outputs = []
        for index in (1, 0, 2):
            name, key = f"frame_{index}", f"index_{index}"
            nodes.append(constant(key, np.int64(index)))
            nodes.append(helper.make_node("Gather", ["normalized", key], [name], axis=1))
            outputs.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, ["batch", 3, 288, 512]))
        graph = helper.make_graph(nodes, "ball", [inp], outputs)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        optimized = onnx.load_from_string(cuda._ball_frames(model))
        onnx.checker.check_model(optimized)
        frames = np.random.default_rng(61).integers(256, size=(5, 288, 512, 3), dtype=np.uint8)
        for n in (1, 3):
            actual = ReferenceEvaluator(optimized).run(None, {"images": frames[:n+2]})
            normalized = (frames.transpose(0, 3, 1, 2).astype(np.float32) - 114) / 60
            for offset, view in zip((1, 0, 2), actual, strict=True):
                self.assertEqual(view.tobytes(), normalized[offset:offset+n].tobytes())

    @unittest.skipUnless(find_spec("onnx"), "Optional ONNX graph dependency")
    def test_fused_ball_stem_preserves_decoder_constants_and_rejects_variants(self):
        import onnx
        from onnx import TensorProto, helper, numpy_helper
        from analysis import replay_cuda_ops as ops

        def constant(name, value):
            return helper.make_node("Constant", [], [name], value=numpy_helper.from_array(value))

        def model(scale=60, reverse=False, shared=False):
            src = helper.make_tensor_value_info("images", TensorProto.UINT8, ["batch", 3, 288, 512, 3])
            out = helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", 6, 288, 512])
            idx = helper.make_tensor_value_info("index", TensorProto.INT64, [])
            nodes = [
                helper.make_node("Transpose", ["images"], ["planes"], perm=[0, 1, 4, 2, 3]),
                helper.make_node("Cast", ["planes"], ["pixels"], to=TensorProto.FLOAT),
                constant("offset", np.array(114, np.float32)),
                constant("scale", np.array(scale, np.float32)),
                helper.make_node("Sub", ["pixels", "offset"], ["centered"]),
                helper.make_node("Div", ["centered", "scale"], ["values"]),
            ]
            for i, name in enumerate(("current", "prev", "next")):
                offset = (1, 2, 0)[i] if reverse else (1, 0, 2)[i]
                nodes.append(constant(name + "_id", np.array(offset, np.int64)))
                nodes.append(helper.make_node("Gather", ["values", name + "_id"], [name], axis=1))
            for name in ("prev", "next"):
                nodes.append(helper.make_node("Sub", ["current", name], [name + "_diff"]))
                nodes.append(helper.make_node("Abs", [name + "_diff"], [name + "_abs"]))
                nodes.append(helper.make_node("ReduceMean", [name + "_abs"], [name + "_mean"],
                                              axes=[1], keepdims=1))
            nodes.extend([
                helper.make_node("Min", ["prev_mean", "next_mean"], ["min"]),
                helper.make_node("Concat", ["current", "prev_mean", "next_mean", "min"],
                                 ["features"], axis=1),
                helper.make_node("Identity", ["prev_id"], ["index"]),
            ])
            if shared:
                nodes.append(helper.make_node("Identity", ["prev_mean"], ["extra"]))
            graph = helper.make_graph(nodes, "ball", [src], [out, idx])
            return cuda._ball_frames(helper.make_model(
                graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)]))

        opts = Mock()
        opts.get_session_config_entry.side_effect = RuntimeError("old library")
        blob = model()
        self.assertEqual(ops.fuse_ball_inputs(blob, opts), blob)
        self.assertIsNone(ops.pose_preparer(opts, None, None))
        opts.get_session_config_entry.side_effect = None
        opts.get_session_config_entry.return_value = "1"
        with patch.object(ops, "_check_ball") as check:
            for variant in [model(scale=61), model(reverse=True), model(shared=True)]:
                with self.assertRaises(ValueError):
                    ops.fuse_ball_inputs(variant, opts)
            check.assert_not_called()
            result = onnx.load_from_string(ops.fuse_ball_inputs(blob, opts))
            check.assert_called_once()
            check.side_effect = RuntimeError("provider mismatch")
            with self.assertRaisesRegex(RuntimeError, "provider mismatch"):
                ops.fuse_ball_inputs(blob, opts)
        onnx.checker.check_model(result)
        constant, fused, decoder = result.graph.node
        self.assertEqual(constant.output, decoder.input)
        self.assertEqual((fused.domain, fused.op_type), ("volleycut", "BallInputs"))
        self.assertEqual(list(fused.output), ["features"])
        self.assertEqual(len(result.graph.initializer), 0)

        if os.environ.get("VOLLEYCUT_TEST_REPLAY_CUDA_OPS"):
            library = Path(os.environ["VOLLEYCUT_TEST_REPLAY_CUDA_OPS"]).resolve(strict=True)
            actual = ops.fuse_ball_inputs(blob, ops.checked_options(library))
            self.assertEqual(actual, result.SerializeToString())

    @unittest.skipUnless(os.environ.get("VOLLEYCUT_TEST_REPLAY_CUDA_OPS"), "Optional compiled operators")
    def test_cuda_pose_inputs_match_opencv_and_preserve_unused_batch_slots(self):
        import torch
        from analysis import replay_cuda_ops as ops

        library = Path(os.environ["VOLLEYCUT_TEST_REPLAY_CUDA_OPS"]).resolve(strict=True)
        options = ops.checked_options(library)
        frames = np.random.default_rng(101).integers(256, size=(4, 540, 960, 3), dtype=np.uint8)
        frames[0] = 0
        frames[0, 180, :] = 255
        frames[0, :, 192] = 255
        frames[1] = 255
        expected = [cuda.pose.preprocess_dual(frame, np.float16) for frame in frames]
        with torch.cuda.stream(torch.cuda.Stream()):
            buffers = [torch.empty((4, *x.shape[1:]), device="cuda", dtype=torch.float16)
                       for x in expected[0]]
            prepare = ops.pose_preparer(options, *buffers)
            self.assertIsNotNone(prepare)
            with self.assertRaisesRegex(ValueError, "input buffer"):
                ops.pose_preparer(options, buffers[0], buffers[1].transpose(2, 3))
            pinned = torch.from_numpy(frames).pin_memory()
            for n in (4, 1, 3, 1):
                for buf in buffers:
                    buf.fill_(-1)
                prepare(pinned[:n])
                for view, buf in enumerate(buffers):
                    actual = buf.cpu().numpy()
                    reference = np.concatenate([pair[view] for pair in expected[:n]])
                    self.assertEqual(actual[:n].tobytes(), reference.tobytes())
                    self.assertTrue(np.all(actual[n:] == -1))
            with self.assertRaises(ValueError):
                prepare(pinned[:0])
            with self.assertRaises(ValueError):
                prepare(pinned[:, :-1])

    @unittest.skipUnless(find_spec("onnx"), "Optional ONNX graph dependency")
    def test_cuda_bias_rewrite_preserves_shared_bias_and_output_names(self):
        from onnx import helper, numpy_helper

        weights = numpy_helper.from_array(np.ones((4, 3, 1, 1), np.float16), "kernel")
        bias = numpy_helper.from_array(np.arange(4, dtype=np.float16), "bias")
        shared = numpy_helper.from_array(np.zeros(4, np.float16), "shared")
        graph = helper.make_graph([
            helper.make_node("Conv", ["x", "kernel", "bias"], ["y"]),
            helper.make_node("Conv", ["x", "kernel", "shared"], ["z"]),
            helper.make_node("Identity", ["shared"], ["other"]),
        ], "pose", [], [], [weights, bias, shared])
        cuda._separate_bias(graph)
        conv, add, second, _ = graph.node
        self.assertEqual(list(conv.input), ["x", "kernel"])
        self.assertEqual(add.op_type, "Add")
        self.assertEqual(list(add.input), [conv.output[0], "bias"])
        self.assertEqual(list(add.output), ["y"])
        self.assertEqual(list(second.input), ["x", "kernel", "shared"])
        self.assertEqual(list(graph.initializer[2].dims), [4])
        reshaped = numpy_helper.to_array(graph.initializer[1])
        self.assertEqual(reshaped.shape, (1, 4, 1, 1))
        self.assertEqual(reshaped.tobytes(), bias.raw_data)

    @unittest.skipUnless(find_spec("torch"), "Optional CUDA runner dependency")
    def test_direct_pose_tensor_matches_float_normalization_and_padding(self):
        import torch

        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            raw = torch.arange(256, dtype=torch.uint8, device=device).reshape(1, 16, 16)
            images = torch.stack([raw, raw.flip(1), raw.flip(2)], -1)
            for border in (0, 14):
                target = torch.full((2, 3, 16 + 2 * border, 16), 114 / 255,
                                    device=device, dtype=torch.float16)
                reference = target.clone()
                rgb = images.permute(0, 3, 1, 2).flip(1)
                reference[:1, :, border:border+16].copy_(rgb.float().div_(255))
                cuda._normalize_pose(images, target)
                self.assertTrue(torch.equal(target.view(torch.int16), reference.view(torch.int16)))

    @unittest.skipUnless(find_spec("onnx") and find_spec("onnxruntime"), "Optional ONNX dependencies")
    def test_fused_pose_activation_requires_private_values_and_preserves_shape(self):
        from onnx import TensorProto, helper, numpy_helper
        from analysis.replay_cuda_ops import fuse_bias_silu

        def model(width, shared=None):
            def value(name):
                return helper.make_tensor_value_info(name, TensorProto.FLOAT16, [2, 4, 3, width])

            bias = numpy_helper.from_array(np.ones((1, 4, 1, 1), np.float16), "bias")
            outputs = [value("output")]
            if shared:
                outputs.append(value(shared))
            graph = helper.make_graph([
                helper.make_node("Add", ["x", "bias"], ["sum"]),
                helper.make_node("Sigmoid", ["sum"], ["sig"]),
                helper.make_node("Mul", ["sum", "sig"], ["activated"]),
                helper.make_node("Identity", ["activated"], ["output"]),
            ], "activation", [value("x")], outputs, [bias])
            return helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)])

        pose = model(10)
        fuse_bias_silu(pose)
        fused, identity = pose.graph.node
        self.assertEqual((fused.domain, fused.op_type), ("volleycut", "BiasSilu"))
        self.assertEqual(list(fused.input), ["x", "bias"])
        self.assertEqual(fused.output, identity.input)
        shape, = pose.graph.value_info
        self.assertEqual([d.dim_value for d in shape.type.tensor_type.shape.dim], [2, 4, 3, 10])
        for shared in ("sum", "sig"):
            with self.assertRaisesRegex(ValueError, "No compatible"):
                fuse_bias_silu(model(10, shared))
        odd = model(5)
        with self.assertRaisesRegex(ValueError, "paired pixels"):
            fuse_bias_silu(odd)
        self.assertEqual(len(odd.graph.output), 1)

    @staticmethod
    def blocked_graph(channels=16):
        def node(op, source, target):
            domain = "com.microsoft" if op == "QuickGelu" else "com.microsoft.nchwc"
            return SimpleNamespace(domain=domain, op_type=op, input=[source],
                                   output=[target], attribute=[])

        unpack = node("ReorderOutput", "blocked", "planar")
        unpack.attribute.append(SimpleNamespace(name="channels", i=channels))
        act = node("QuickGelu", "planar", "activated")
        pack = node("ReorderInput", "activated", "result")
        return SimpleNamespace(node=[unpack, act, pack], output=[SimpleNamespace(name="result")])

    def test_pose_workers_reuse_separate_sessions_and_share_over_the_cap(self):
        sessions = [Mock(), Mock()]
        for index, session in enumerate(sessions):
            session.run.return_value = index
        model = _WorkerSessions(cycle(sessions))
        self.assertIs(model.get_inputs(), sessions[0].get_inputs.return_value)
        self.assertIs(model.get_outputs(), sessions[0].get_outputs.return_value)
        ready = Barrier(4)

        def detect():
            first = model.run(None, {})
            ready.wait(timeout=10)
            return first, model.run(None, {})

        with ThreadPoolExecutor(4) as pool:
            tasks = [pool.submit(detect) for _ in range(4)]
            self.assertCountEqual([t.result() for t in tasks], [(0, 0), (1, 1)] * 2)

    def test_cpu_activation_preserves_blocked_order_and_output(self):
        graph = self.blocked_graph()
        self.assertEqual(_compact(graph), 1)
        act, = graph.node
        self.assertEqual((act.op_type, act.input, act.output), ("QuickGelu", ["blocked"], ["result"]))
        self.assertEqual(_compact(graph), 0)

    def test_cpu_layout_keeps_partial_blocks_branches_and_other_operations(self):
        for channels in (0, 8, 17):
            self.assertEqual(_compact(self.blocked_graph(channels)), 0)
        for name in ("planar", "activated"):
            graph = self.blocked_graph()
            graph.output.append(SimpleNamespace(name=name))
            self.assertEqual(_compact(graph), 0)
        graph = self.blocked_graph()
        graph.node[1].op_type = "Softmax"
        self.assertEqual(_compact(graph), 0)
        graph = self.blocked_graph()
        graph.node[-1].attribute.append(SimpleNamespace(name="channels_last", i=1))
        self.assertEqual(_compact(graph), 0)

    def test_motion_blocks_match_whole_video_across_camera_shifts_and_short_tail(self):
        n = 397
        rng = np.random.default_rng(51)
        arrays = _visual_arrays(n)
        boxes, _, gray, pose = arrays
        texture = rng.integers(0, 128, (144, 256), dtype=np.uint8)
        for i in range(n):
            gray[i] = np.roll(texture, (i // 19, i // 31), axis=(0, 1))
            cv2.circle(gray[i], (95 + i % 65, 45 + i % 27), 3, 240, -1)
        boxes[:, :2] = [[290, 136, 380, 280, .9], [384, 194, 465, 348, .88]]
        ids = rng.integers(-1, 2, (n, 2))
        inputs = gray, boxes, pose, rng.random((n, 36), dtype=np.float32), ids, np.ones(n, bool)
        with ThreadPoolExecutor(1) as executor:
            blocks = FeatureBlocks(executor)
            for stop in range(12, n, 12):
                blocks.submit(arrays, stop)
            blocks.submit(arrays, n)
            paths, maps = blocks.result()
        self.assertEqual(paths.tobytes(), trajectory_features(gray, boxes).tobytes())
        actual = features(*inputs, trajectories=paths, measurements=maps)
        cached = features(None, *inputs[1:], trajectories=paths, measurements=maps)
        for before, after, restored in zip(features(*inputs), actual, cached, strict=True):
            self.assertEqual(before.tobytes(), after.tobytes())
            self.assertEqual(before.tobytes(), restored.tobytes())
        with self.assertRaisesRegex(ValueError, "Missing gray"):
            features(None, *inputs[1:], measurements=maps)
        with self.assertRaisesRegex(ValueError, "Missing gray"):
            features(None, *inputs[1:], trajectories=paths)

    def test_pending_trajectories_equal_completed_array(self):
        boxes, _, gray, points = _visual_arrays(23)
        boxes[:, 0] = [10, 20, 50, 100, .9]
        gray.fill(0)
        inputs = (gray, boxes, points, np.zeros((23, 36), np.float32),
                  np.zeros((23, 2), np.int32), np.ones(23, bool))
        paths = np.random.default_rng(22).random((23, 20, 48), dtype=np.float32)
        future = Future()
        future.set_result(paths)
        expected = features(*inputs, trajectories=paths)
        result = features(*inputs, trajectories=future)
        for a, b in zip(expected, result):
            self.assertEqual(a.tobytes(), b.tobytes())

    def test_unavailable_shared_memory_falls_back_and_cache_skips_allocation(self):
        data = {"gray": np.zeros((1200, 1, 1), np.uint8)}
        with patch.object(replay.shared_memory, "SharedMemory", side_effect=OSError) as create:
            with replay._paths(data, workers=2) as paths:
                self.assertIsNone(paths)
            create.reset_mock()
            saved = data["paths"] = np.zeros(1)
            with replay._paths(data, workers=2) as paths:
                self.assertIs(paths, saved)
            create.assert_not_called()

    def test_observation_identity_excludes_only_roster_independent_inputs(self):
        args = SimpleNamespace(video=Path("input"), audio=None, device="cpu")

        def fingerprint(players, rect):
            roster = {"players": list(range(players)), "anchors": [[0, 0, rect]]}
            return replay_cache.observation_key(args, Path("release"), roster)

        with (patch.object(replay_cache, "_runtime", side_effect=lambda device: device),
              patch.object(replay_cache, "_digest", side_effect=str)):
            initial = fingerprint(4, [1, 2, 3, 4])
            self.assertEqual(initial, fingerprint(8, [2, 3, 4, 5]))
            sixes = fingerprint(12, [1, 2, 3, 4])
            args.roster_appearance = True
            self.assertNotEqual(initial, fingerprint(4, [1, 2, 3, 4]))
            self.assertEqual(fingerprint(4, [1, 2, 3, 4]), fingerprint(8, [2, 3, 4, 5]))
            self.assertEqual(sixes, fingerprint(12, [1, 2, 3, 4]))
            args.roster_appearance = False
            self.assertNotEqual(fingerprint(12, [1, 2, 3, 4]), fingerprint(12, [2, 3, 4, 5]))
            args.device = "cuda"
            self.assertNotEqual(initial, fingerprint(4, [1, 2, 3, 4]))
            with_ops = replay_cache.observation_key(args, Path("release"),
                                                     {"players": list(range(4))}, cuda_ops=Path("ops"))
            self.assertNotEqual(with_ops, fingerprint(4, [1, 2, 3, 4]))
            current = fingerprint(12, [1, 2, 3, 4])
            args.sixes_pass = "archive"
            self.assertNotEqual(current, fingerprint(12, [1, 2, 3, 4]))
            args.sixes_pass = "linear"
            self.assertNotEqual(current, fingerprint(12, [1, 2, 3, 4]))
            args.sixes_pass = "batch"
            args.device, args.audio = "cpu", Path("sound")
            self.assertNotEqual(initial, fingerprint(4, [1, 2, 3, 4]))

    def test_archive_sixes_uses_planar_far_session_only_on_request(self):
        release = SimpleNamespace(ROOT=Path("release"), geometry=lambda *_: ((), {"parts": [()]}))
        ort = Mock()
        with (patch.dict(sys.modules, {"onnxruntime": ort}),
              patch.object(replay.pose, "_Runtime") as model,
              patch.object(replay, "pose_model") as optimized):
            replay._far_detector(release, [], [], archive=True)
            options = ort.SessionOptions.return_value
            self.assertEqual(options.intra_op_num_threads, 1)
            self.assertIs(options.graph_optimization_level, ort.GraphOptimizationLevel.ORT_ENABLE_BASIC)
            ort.InferenceSession.assert_called_once_with(
                str(release.ROOT / "wide.onnx"), options, providers=["CPUExecutionProvider"]
            )
            optimized.assert_not_called()
            self.assertIs(model.call_args.args[0], ort.InferenceSession.return_value)
            replay._far_detector(release, [], [])
            optimized.assert_called_once_with(release.ROOT / "wide.onnx", 1)
            self.assertIs(model.call_args.args[0], optimized.return_value)

    def test_sixes_seeks_match_release_even_if_codec_advances_one_extra_frame(self):
        captures = []

        class Capture:
            def __init__(self, *args):
                self.position = 0
                self.released = False
                captures.append(self)

            def set(self, key, frame):
                self.position = frame
                return True

            def get(self, key):
                return self.position

            def read(self):
                self.position += 1
                return True, self.position if len(captures) > 1 else self.position - 1

            def grab(self):
                self.position += 1

            def release(self):
                self.released = True

        with patch.object(cv2, "VideoCapture", Capture):
            self.assertEqual(list(cuda.sixes_frames("input", 33, 3)),
                             [0, 3] + [3*t + 1 for t in range(2, 33)])
        self.assertEqual(len(captures), 16)
        self.assertTrue(all(cap.released for cap in captures))

    def test_incomplete_sixes_chunk_fails_and_closes_reader(self):
        cap = Mock()
        cap.read.return_value = False, None
        with patch.object(cv2, "VideoCapture", return_value=cap):
            with self.assertRaisesRegex(ValueError, "tick 0"):
                next(cuda.sixes_frames("input", 17, 3))
        cap.release.assert_called_once()

    def test_cache_requires_matching_input_and_unmodified_payload(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = dict(peaks=np.arange(6, dtype=np.float32).reshape(3, 2), landmarks=None)
            replay_cache.save(root, "good", data)
            self.assertIsNone(replay_cache.load(root, "other"))
            copy = replay_cache.load(root, "good")
            self.assertIsNone(copy["landmarks"])
            np.testing.assert_array_equal(copy["peaks"], data["peaks"])
            path = root / "good.npz"
            (root / "other.npz").write_bytes(path.read_bytes())
            with self.assertRaisesRegex(ValueError, "checksum"):
                replay_cache.load(root, "other")
            with np.load(path) as saved:
                checksum = saved["checksum"]
            np.savez(path, checksum=checksum, peaks=data["peaks"] + 1)
            with self.assertRaisesRegex(ValueError, "checksum"):
                replay_cache.load(root, "good")

    def test_cache_round_trip_keeps_slot_measurements_separate_from_ball_peaks(self):
        with TemporaryDirectory() as tmp:
            maps = tuple(np.arange(n, dtype=np.float32) for n in (24, 48, 30))
            data = dict(peaks=np.ones((1, 12, 3), np.float32), measurements=maps)
            replay_cache.save(Path(tmp), "test", data)
            copy = replay_cache.load(Path(tmp), "test")
            self.assertEqual(len(copy["measurements"]), 3)
            for x, y in zip(data["measurements"], copy["measurements"]):
                np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(data["peaks"], copy["peaks"])

    def test_sparse_crops_and_complete_measurements_replace_gray_only_on_disk(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            crops = np.zeros((3, 20, 32, 16, 3), np.uint8)
            gray = np.ones((3, 144, 256), np.uint8)
            data = dict(crops=crops, gray=gray, paths=np.ones(3))
            replay_cache.save(root, "empty", data)
            copy = replay_cache.load(root, "empty")
            np.testing.assert_array_equal(copy["gray"], gray)
            np.testing.assert_array_equal(copy["crops"], crops)
            crops[2, 18, -1, -1, 1] = 1
            crops[0, 9] = 255
            data["measurements"] = (np.ones(1), np.ones(2), np.ones(3))
            replay_cache.save(root, "complete", data)
            with np.load(root / "complete.npz") as stored:
                self.assertNotIn("gray", stored)
                self.assertNotIn("crops", stored)
                self.assertEqual(len(stored["patches"]), 2)
            copy = replay_cache.load(root, "complete")
            self.assertIsNone(copy["gray"])
            self.assertIs(data["gray"], gray)
            np.testing.assert_array_equal(copy["crops"], crops)

    def test_verification_catches_one_changed_ball_score_and_signed_zero(self):
        with TemporaryDirectory() as tmp:
            before, after = Path(tmp) / "before", Path(tmp) / "after"
            for folder in (before, after):
                folder.mkdir()
                (folder / "events.jsonl").write_bytes(b"{}\n")
                np.savez(folder / "tracks.npz", box=np.zeros(1), roster=np.array(["A"]))
                np.savez(folder / "ball-peaks.npz", peaks=np.zeros(1, np.float32))
            replay.verify_outputs(before, after)
            for value in (-0., 1.e-9):
                np.savez_compressed(after / "ball-peaks.npz", peaks=np.array([value], np.float32))
                with self.assertRaisesRegex(ValueError, "peaks"):
                    replay.verify_outputs(before, after)

    def test_triplet_neighbors_cross_batch_and_clip_boundaries(self):
        for n in (1, 2, 11, 12, 13, 23, 24, 25):
            batches = list(cuda._batches(iter(range(n))))
            triples = []
            for left, images, right in batches:
                self.assertLessEqual(len(images), cuda.BATCH)
                triples.extend(zip([left, *images], images, [*images[1:], right]))
            self.assertEqual(triples, [(max(0, i-1), i, min(i+1, n-1)) for i in range(n)])

    def test_prefetch_orders_samples_and_propagates_reader_failure(self):
        runner = cuda.ReplayCuda.__new__(cuda.ReplayCuda)
        runner.stream = None
        runner.buffers = [[], []]

        def prepare(batch, buffers, pool, gray):
            buffers[:] = batch[1]
            gray[:, 0, 0] = buffers
            return batch[1]

        def infer(buffers, n, times):
            return None, np.broadcast_to(np.array(buffers)[:, None, None], (n, 12, 3))

        runner._infer = infer
        torch = SimpleNamespace(cuda=SimpleNamespace(stream=lambda stream: nullcontext()))
        with (patch.dict(sys.modules, {"torch": torch}), patch.object(cuda, "_post"),
              patch.object(cuda, "_prepare", prepare),
              patch.object(cuda, "_samples", return_value=iter(range(37)))):
            arrays, peaks = runner.visual(None, 37 * 3, 3, {})
            np.testing.assert_array_equal(peaks[:, 0, 0], np.arange(37))
            np.testing.assert_array_equal(arrays[2][:, 0, 0], np.arange(37))

            def broken():
                yield from range(16)
                raise ValueError("decoder stopped")

            with patch.object(cuda, "_samples", return_value=broken()):
                with self.assertRaisesRegex(ValueError, "decoder stopped"):
                    runner.visual(None, 37 * 3, 3, {})

    def test_release_resizes_and_postprocessing(self):
        frame = np.random.default_rng(33).integers(256, size=(540, 960, 3), dtype=np.uint8)
        wide, center, ball = [np.empty((*shape, 3), np.uint8) for shape in
                              [(480, 1280), (420, 960), (288, 512)]]
        gray = np.empty((144, 256), np.uint8)
        cuda._resize(frame, wide, center, ball, gray)
        small = cv2.resize(frame, (256, 144), interpolation=cv2.INTER_AREA)
        np.testing.assert_array_equal(gray, cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        np.testing.assert_array_equal(wide, cv2.resize(frame[180:], (1280, 480)))
        np.testing.assert_array_equal(center, cv2.resize(frame[170:422, 192:768], (960, 420)))
        np.testing.assert_array_equal(ball, cv2.resize(frame, (512, 288), interpolation=cv2.INTER_AREA))
        original = np.empty_like(frame)
        motion = np.empty_like(gray)
        resized = np.empty_like(ball)
        cuda._resize(frame, original, None, resized, motion)
        np.testing.assert_array_equal(original, frame)
        np.testing.assert_array_equal(motion, gray)
        np.testing.assert_array_equal(resized, ball)
        flipped = frame[:, ::-1]
        cuda._area_resize(flipped, ball)
        np.testing.assert_array_equal(ball, cv2.resize(flipped, (512, 288), interpolation=cv2.INTER_AREA))

        arrays = _visual_arrays(3)
        rows = np.zeros((2, 1, 180, 56), np.float32)
        rows[0, 0, 0, :5] = [640, 160, 80, 160, .75]
        cuda._post(arrays, None, 2, [frame], rows, None)
        boxes, crops, _, _ = arrays
        np.testing.assert_array_equal(boxes[2, 0], [450, 240, 510, 360, .75])
        np.testing.assert_array_equal(boxes[:2], 0)
        patch_image = cv2.resize(frame[240:360, 450:510], (40, 80))
        np.testing.assert_array_equal(crops[2, 0], cv2.resize(patch_image, (16, 32), interpolation=cv2.INTER_AREA))

    def test_background_filter_reaches_both_decoders_without_motion(self):
        release = Mock()
        runtime = SimpleNamespace(detect=Mock())
        views, single = release.track_views, release.track_features
        with patch.dict(sys.modules, {"passmix": SimpleNamespace(runtime=runtime),
                                      "passmix.runtime": runtime}):
            with replay._release_hooks(release, None, {}, filter_background=True):
                release.track_features()
                release.track_views()
        single.assert_called_once_with(filter_background=True)
        views.assert_called_once_with(filter_background=True)
        self.assertIs(release.track_features, single)
        self.assertIs(release.track_views, views)

    def test_single_view_descriptors_do_not_enable_the_sixes_detector(self):
        release = SimpleNamespace(ROOT=Path("bundle"), DESCRIPTOR_SHAPE=(7, 13))
        args = SimpleNamespace(audio=None, video=Path("proxy"), workers=1, roster_appearance=True)
        runner = Mock()
        runner.visual.return_value = _visual_arrays(2), None
        with (patch.object(replay, "_audio", return_value=None),
              patch.object(replay.devices, "cuda_operation", return_value=nullcontext()),
              patch.object(replay, "_far_detector") as far):
            for players in (4, 8):
                data = replay._observe(release, args, None, 6, 3, [], np.ones((2, players), bool),
                                       {}, runner)
                self.assertEqual(data["landmarks"].shape, (2, 20, 7, 13))
                self.assertIs(runner.visual.call_args.kwargs["marks"], data["landmarks"])
                self.assertIsNone(runner.visual.call_args.kwargs["far"])
            far.assert_not_called()

    def test_appearance_marks_only_reach_the_single_tracker(self):
        release = Mock()
        runtime = SimpleNamespace(detect=Mock())
        views, single = release.track_views, release.track_features
        marks = np.empty((2, 20, 7, 13), np.float32)
        with patch.dict(sys.modules, {"passmix": SimpleNamespace(runtime=runtime),
                                      "passmix.runtime": runtime}):
            with replay._release_hooks(release, None, {}, appearance_marks=marks):
                release.track_features()
                release.track_views()
        single.assert_called_once_with(appearance_marks=marks)
        views.assert_called_once_with()
        self.assertIs(release.track_features, single)

    def test_sixes_appearance_only_changes_the_paired_tracker(self):
        release = Mock()
        runtime = SimpleNamespace(detect=Mock())
        views, single = release.track_views, release.track_features
        with patch.dict(sys.modules, {"passmix": SimpleNamespace(runtime=runtime),
                                      "passmix.runtime": runtime}):
            with replay._release_hooks(release, None, {}, motion_window=(50, 50),
                                       filter_background=True, sixes_appearance=True):
                release.track_features()
                release.track_views()
        single.assert_called_once_with(motion_window=(50, 50), filter_background=True)
        views.assert_called_once_with(motion_window=(50, 50), filter_background=True, sixes_appearance=True)
        self.assertIs(release.track_views, views)

    def test_motion_window_reaches_both_decoders_only_inside_release_hooks(self):
        release = Mock()
        runtime = SimpleNamespace(detect=Mock())
        views, single, recover = release.track_views, release.track_features, release.recover_tracks
        valid = np.array([True, False, True])
        with patch.dict(sys.modules, {"passmix": SimpleNamespace(runtime=runtime),
                                      "passmix.runtime": runtime}):
            with replay._release_hooks(release, None, {}, motion_window=(25, 80), valid=valid):
                release.track_features()
                release.track_views()
                release.recover_tracks()
        single.assert_called_once_with(motion_window=(25, 80))
        views.assert_called_once_with(motion_window=(25, 80))
        self.assertIs(recover.call_args.kwargs["valid_ticks"], valid)
        self.assertIs(release.track_features, single)
        self.assertIs(release.track_views, views)
        self.assertIs(release.recover_tracks, recover)

    def test_pass_decoder_sees_only_requested_peaks_and_hooks_restore_on_error(self):
        peaks = np.ones((9, 12, 3), np.float32)
        release = Mock()
        original = release.team_outputs
        runtime = SimpleNamespace(detect=Mock())
        detect = runtime.detect
        with patch.dict(sys.modules, {"passmix": SimpleNamespace(runtime=runtime),
                                     "passmix.runtime": runtime}):
            with self.assertRaisesRegex(ValueError, "contact grid"):
                with replay._release_hooks(release, peaks, {}):
                    found = runtime.detect(None, None, [8, 0, 0], 9)
                    np.testing.assert_array_equal(found[[0, 8]], 1)
                    np.testing.assert_array_equal(found[1:-1], 0)
                    np.testing.assert_array_equal(runtime.detect(None, None, [], 9), 0)
                    runtime.detect(None, None, [-1], 9)
        self.assertIs(runtime.detect, detect)
        self.assertIs(release.team_outputs, original)
        np.testing.assert_array_equal(peaks, 1)
