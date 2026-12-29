import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from analysis import devices, replay_inference, setup_runtime


class DeviceTests(unittest.TestCase):
    def test_setup_prefers_detected_hardware_but_never_overlays_runtime_wheels(self):
        with (patch.object(setup_runtime, "_installed", return_value=False) as installed,
              patch.object(setup_runtime.platform, "system", return_value="Linux"),
              patch.object(setup_runtime.platform, "machine", return_value="x86_64"),
              patch.object(setup_runtime, "cuda_identity") as probe,
              patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0")):
            self.assertEqual(setup_runtime.requirements(), "requirements-cuda.txt")
            probe.side_effect = devices.CudaUnavailable("no driver")
            self.assertEqual(setup_runtime.requirements(), "requirements.txt")
            installed.side_effect = [False, True, True, False, True, True]
            self.assertEqual(setup_runtime.requirements(), "requirements-cuda.txt")
            self.assertEqual(setup_runtime.requirements(), "requirements.txt")
            with self.assertRaisesRegex(RuntimeError, "Both ONNX"):
                setup_runtime.requirements()

    def test_cache_identity_follows_visible_devices_and_driver(self):
        with (patch.object(devices.subprocess, "check_output", return_value="one, gpu, driver") as query,
              patch.dict(os.environ, CUDA_VISIBLE_DEVICES="1")):
            first = devices.cuda_identity()
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"
            self.assertNotEqual(first, devices.cuda_identity())
            os.environ["CUDA_VISIBLE_DEVICES"] = "1"
            query.return_value = "one, gpu, next"
            self.assertNotEqual(first, devices.cuda_identity())
            query.side_effect = FileNotFoundError
            with self.assertRaises(devices.CudaUnavailable):
                devices.cuda_identity()

    def test_explicit_cpu_does_not_probe_gpu(self):
        with patch.object(devices, "cuda_provider_available", side_effect=AssertionError):
            result, info = devices.run_with_device("cpu", str)
        self.assertEqual((result, info["device"]), ("cpu", "cpu"))
        with self.assertRaises(ValueError):
            devices.run_with_device("unknown", str)

    def test_hidden_gpu_and_cpu_only_runtime(self):
        runtime = Mock()
        with patch.dict(sys.modules, {"onnxruntime": runtime}):
            runtime.get_available_providers.return_value = ["CPUExecutionProvider", "CUDAExecutionProvider"]
            for hidden in ("", "-1"):
                with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=hidden):
                    self.assertFalse(devices.cuda_provider_available())
            runtime.get_available_providers.return_value = ["CPUExecutionProvider"]
            self.assertEqual(devices.run_with_device("auto", str)[0], "cpu")
            with self.assertRaises(devices.CudaUnavailable):
                devices.run_with_device("cuda", str)

    def test_provider_initialization_must_not_silently_switch_to_cpu(self):
        runtime = Mock()
        runtime.InferenceSession.return_value.get_providers.return_value = ["CPUExecutionProvider"]
        with patch.dict(sys.modules, {"onnxruntime": runtime}):
            with self.assertRaises(devices.CudaUnavailable):
                devices.onnx_session(Path("encoder.onnx"), "cuda")

    @patch.object(devices, "cuda_provider_available", return_value=True)
    def test_auto_retries_only_cuda_failures(self, probe):
        for error in [ValueError("bad input"), RuntimeError("bad checksum")]:
            run = Mock(side_effect=error)
            with self.assertRaises(type(error)):
                devices.run_with_device("auto", run)
            run.assert_called_once_with("cuda")
        run = Mock(side_effect=devices.CudaUnavailable("missing driver"))
        with self.assertRaises(devices.CudaUnavailable):
            devices.run_with_device("cuda", run)
        run.assert_called_once_with("cuda")

    @patch.object(devices, "cuda_provider_available", return_value=True)
    def test_replay_selects_before_cache_lookup_and_restarts_on_failure(self, probe):
        args = SimpleNamespace(device="auto", video="input", cuda_ops=None)
        with (patch.object(replay_inference.features, "_ffprobe_info", return_value={"duration": 36}),
              patch.object(replay_inference, "_predict",
                           side_effect=[devices.CudaUnavailable("out of memory"), {}]) as predict):
            result = replay_inference.predict(None, args)
        self.assertEqual([c.args[1].device for c in predict.call_args_list], ["cuda", "cpu"])
        self.assertEqual(args.device, "auto")
        self.assertEqual(result["device"], "cpu")
        self.assertIn("out of memory", result["deviceReason"])

    @patch.object(devices, "cuda_provider_available", return_value=True)
    def test_replay_short_clip_and_cuda_only_options(self, probe):
        args = SimpleNamespace(device="auto", video="input", cuda_ops=None)
        with (patch.object(replay_inference.features, "_ffprobe_info", return_value={"duration": 5}),
              patch.object(replay_inference, "_predict", side_effect=lambda *_: {})):
            self.assertEqual(replay_inference.predict(None, args)["device"], "cpu")
            args.cuda_ops = Path("trusted.so")
            self.assertEqual(replay_inference.predict(None, args)["device"], "cuda")
            args.device = "cpu"
            with self.assertRaises(ValueError):
                replay_inference.predict(None, args)
