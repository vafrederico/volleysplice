from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from analysis import array_cache, cli, research
from analysis.config import DEFAULT_RESEARCH_CACHE
from analysis.distilled_inference import RallyResult


class ResearchTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.video = Path(folder.name) / "input.mp4"
        self.video.write_bytes(b"first")
        self.cache = Path(folder.name) / "cache"
        for target, value in (
            ("analysis.research.rally.verified_assets", ({"encoder": "a"}, {})),
            ("analysis.research.array_cache.runtime_identity", "cpu"),
        ):
            mock = patch(target, return_value=value)
            mock.start()
            self.addCleanup(mock.stop)

    @staticmethod
    def example():
        return RallyResult(
            times=np.arange(12) / 4, duration=3.,
            av=np.zeros((12, 104), np.float32), tokens=np.zeros((6, 4, 960), np.float32),
            quality=np.zeros((6, 6), np.float32), scores=np.full((12, 4), .7, np.float32),
            decoder=dict(smoothing=.5, enter=.3, minimum=.5, boundary=False),
            report=dict(sha256={"scores": "expected"}, seconds={"total": 1.}),
        )

    def test_doctor_checks_research_runtime(self):
        def dependency(name):
            if name == "onnxruntime":
                raise ImportError("missing runtime")
            return np

        with patch.object(cli.importlib, "import_module", side_effect=dependency):
            result, status = cli._doctor()
        self.assertEqual(status, 1)
        self.assertFalse(result["ready"])
        self.assertFalse(result["dependencies"]["onnxruntime"]["available"])

    def test_default_cli_and_python_reuse_without_fresh_inference(self):
        args = cli.build_parser().parse_args(["research", "--video", str(self.video)])
        self.assertEqual((args.workers, args.variant, args.cache_dir), (2, "high-recall", DEFAULT_RESEARCH_CACHE))
        with patch.object(research.rally, "predict", return_value=self.example()) as predict:
            output = StringIO()
            with redirect_stdout(output):
                status = cli.run(["research", "--video", str(self.video), "--cache-dir", str(self.cache)])
            self.assertEqual(status, 0)
            self.assertEqual(json.loads(output.getvalue())["cache"], "miss")
            result = research.analyze(self.video, cache_dir=self.cache)
            predict.assert_called_once_with(self.video.resolve(), "high-recall", 2)
        self.assertEqual(result.report["cache"], "hit")
        self.assertNotIn("seconds", result.report)
        np.testing.assert_array_equal(result.scores, self.example().scores)
        self.assertEqual(len(result.decode()), 1)
        self.assertFalse(result.decode(enter=.9))
        self.assertEqual(len(result.decode(valid=result.times != 1.5)), 2)
        with self.assertRaises(ValueError):
            result.decode(unknown=True)

    def test_cache_binds_bytes_variant_assets_code_and_runtime(self):
        key = research._key(self.video, "high-recall")
        self.assertNotEqual(key, research._key(self.video, "high-f1"))
        with patch.object(research.rally, "verified_assets", return_value=({"encoder": "b"}, {})):
            self.assertNotEqual(key, research._key(self.video, "high-recall"))
        with patch.object(array_cache, "runtime_identity", return_value="new runtime"):
            self.assertNotEqual(key, research._key(self.video, "high-recall"))
        original = research.sha256_file
        with patch.object(research, "sha256_file",
                          side_effect=lambda p: "changed" if p.name == "features.py" else original(p)):
            self.assertNotEqual(key, research._key(self.video, "high-recall"))
        self.video.write_bytes(b"other")
        self.assertNotEqual(key, research._key(self.video, "high-recall"))

    def test_verify_always_runs_both_paths_and_refuses_mismatches_before_publication(self):
        different = self.example()
        different.report["sha256"] = {"scores": "changed"}
        with patch.object(research.rally, "predict", side_effect=[self.example(), different]) as predict:
            with self.assertRaisesRegex(ValueError, "serial execution"):
                research.analyze(self.video, cache_dir=self.cache, verify=True)
            self.assertEqual([c.args[-1] for c in predict.call_args_list], [2, 1])
            self.assertFalse(self.cache.exists())
        with patch.object(research.rally, "predict", side_effect=[different, self.example(), self.example()]):
            research.analyze(self.video, cache_dir=self.cache)
            with self.assertRaisesRegex(ValueError, "Cached results differ"):
                research.analyze(self.video, cache_dir=self.cache, verify=True)

    def test_no_cache_and_changed_source(self):
        with patch.object(research.rally, "predict", return_value=self.example()), \
                patch.object(research, "_key", side_effect=AssertionError("unexpected cache lookup")):
            result = research.analyze(self.video, cache_dir=None)
            self.assertEqual(result.report["cache"], "disabled")

        def replace_source(*args):
            self.video.write_bytes(b"changed")
            return self.example()

        with patch.object(research.rally, "predict", side_effect=replace_source):
            with self.assertRaisesRegex(ValueError, "Source changed"):
                research.analyze(self.video, cache_dir=self.cache)
            self.assertFalse(self.cache.exists())

    def test_cache_rejects_wrong_content_and_object_arrays(self):
        array_cache.save(self.cache, "test", {"x": np.arange(3)})
        with np.load(self.cache / "test.npz", allow_pickle=False) as archive:
            checksum = archive["checksum"]
        np.savez(self.cache / "test.npz", checksum=checksum, x=np.arange(4))
        with self.assertRaisesRegex(ValueError, "checksum"):
            array_cache.load(self.cache, "test")
        with self.assertRaises(ValueError):
            array_cache.save(self.cache, "test", {"x": np.array([{}])})
        with self.assertRaises(ValueError):
            array_cache.load(self.cache, "../outside")
