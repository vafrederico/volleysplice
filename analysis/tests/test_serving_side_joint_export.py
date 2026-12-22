"""Rebuild the public bundle from inference parameters without study fixtures."""
import importlib.util
import json
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest

import numpy as np

from analysis.serving_side_ball_peaks import NAMES
from analysis.serving_side_tracking import Verifier

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/export-serving-side-joint.py"
spec = importlib.util.spec_from_file_location("joint_export", SCRIPT)
assets = importlib.util.module_from_spec(spec)
spec.loader.exec_module(assets)
BUNDLE = assets.BUNDLE
MANIFEST = json.loads((BUNDLE / "manifest.json").read_bytes())


def unpack(name):
    values = np.frombuffer((BUNDLE / name).read_bytes(), dtype=">f8")
    mean, scale, weights = values[1:].reshape(3, 758)
    return Verifier(mean, scale, weights, values[0])


class JointExportTest(unittest.TestCase):
    def test_frozen_bundle(self):
        canonical = (BUNDLE / "manifest.json").read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(sha256(canonical).hexdigest(),
                         "262ec12c495dbb41e811f0fc7f668e9c74447bacbf4f754387d25728fe4dd141")
        files = MANIFEST["files"]
        self.assertEqual({p.name for p in BUNDLE.iterdir()},
                         {"manifest.json", "ball.onnx", "primary.bin", "shift-primary-late.bin"})
        for entry in files.values():
            name = entry["name"]
            self.assertEqual(entry, assets.checked_file(name, (BUNDLE / name).read_bytes()))
        player = assets.PLAYER
        self.assertEqual(MANIFEST["playerDetector"], assets.checked_file(player.name, player.read_bytes()))
        self.assertEqual(MANIFEST["features"]["widths"], [288, 288, len(NAMES), len(NAMES)])
        for key, expected in (("primary", .43946219313924156), ("fallback", .42198100348214246)):
            model = unpack(files[key]["name"])
            self.assertTrue((model.scale > 0).all())
            self.assertAlmostEqual(model.near(np.zeros((1, 758)))[0], expected, places=10)

    def test_ball_graph_contract(self):
        try:
            import onnxruntime as ort
        except ImportError:
            self.skipTest("Install ONNX Runtime to exercise the detector")
        sampling = MANIFEST["sampling"]
        session = ort.InferenceSession(str(BUNDLE / "ball.onnx"), providers=["CPUExecutionProvider"])
        images = np.zeros(sampling["ballInputShape"], dtype=np.uint8)
        peaks, = session.run([sampling["ballOutput"]], {sampling["ballInput"]: images})
        self.assertEqual(list(peaks.shape), sampling["ballOutputShape"])
        self.assertEqual(peaks.dtype, np.float32)
        self.assertTrue(np.isfinite(peaks).all())

    def test_only_frozen_parameters_are_republished(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)
            target = source / "export"
            windows = {}
            for role, field in (("primary", "coverage85"), ("fallback", "coverage")):
                name = MANIFEST["files"][role]["name"]
                config = MANIFEST["heads"][role]
                windows[Path(name).stem] = dict(window=config["windowTicks"], offset=config["phaseOffsetTicks"],
                                                 cutoffs={"refit": {field: config["confidenceCutoff"]}})
                np.savez(source / f"joint-{Path(name).stem}.npz", **vars(unpack(name)), near=[.1], autoNear=[.2])
            report = source / "joint-results.json"
            report.write_text(json.dumps(dict(windows=windows, policies=["ignore me"])), encoding="utf8")
            ball = BUNDLE / "ball.onnx"
            assets.export(source, target, ball)
            assets.export(source, BUNDLE, ball, check=True)
            self.assertEqual(json.loads((target / "manifest.json").read_bytes()), MANIFEST)
            (target / "primary.bin").write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "differs"):
                assets.export(source, target, ball, check=True)
            windows["primary"]["offset"] += 1
            report.write_text(json.dumps(dict(windows=windows)), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "window"):
                assets.export(source, target, ball)

    def test_invalid_parameters_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "head.npz"
            for invalid in (dict(scale=np.zeros(758)), dict(mean=np.ones(757)), dict(intercept=np.nan)):
                fields = {**vars(unpack("primary.bin")), **invalid}
                np.savez(source, **fields)
                with self.subTest(field=next(iter(invalid))), self.assertRaises(ValueError):
                    assets.encode_head(source)


if __name__ == "__main__":
    unittest.main()
