import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from analysis import contact_exchange as exchange
from analysis.contact_sequence import predict as base_predict


class ExchangeTests(unittest.TestCase):
    @staticmethod
    def inputs(ticks=64, players=4, fps=30):
        return dict(
            players=list("ABCDEFGHIJKL"[:players]),
            fps=fps,
            u=np.zeros((ticks, 2), np.float32),
            p=np.full((ticks, 2, players), 1 / players, np.float32),
            a=np.full((ticks, 5), 0.2, np.float32),
            x=np.zeros((ticks, players, 199), np.float32),
            scene=np.zeros((ticks, 88), np.float32),
            valid=np.ones(ticks, bool),
            near=np.tile(np.arange(players) < players // 2, (ticks, 1)),
            head=dict(center=[0] * 22, scale=[1] * 22, weights=[0] * 22, bias=0.0),
        )

    def test_classifier_schema_and_json_path(self):
        inputs = self.inputs()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "model.json"
            path.write_text(json.dumps(inputs["head"]), encoding="utf-8")
            model = exchange.load_head(path)
            self.assertEqual(model["weights"].shape, (22,))
            self.assertEqual(exchange.predict(**dict(inputs, head=path)), [])
        for bad in (dict(bias=np.inf), dict(weights=[1]), dict(scale=[0] * 22), dict(center=[])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                exchange.load_head(dict(inputs["head"], **bad))
        with self.assertRaises(ValueError):
            exchange.load_head({})

    def test_validates_grid_and_handles_empty_video(self):
        self.assertEqual(exchange.predict(**self.inputs(ticks=0)), [])
        for key in ("a", "x", "scene", "p", "u", "valid", "near"):
            inputs = self.inputs()
            inputs[key] = inputs[key][:-1]
            with self.subTest(key=key), self.assertRaises(ValueError):
                exchange.predict(**inputs)
        with self.assertRaises(ValueError):
            exchange.predict(**self.inputs(fps=24))

    def test_heat_boost_requires_separate_support_and_preserves_block_channel(self):
        d = self.inputs(ticks=300)
        heat = d["u"]
        heat[1:150:5, 0] = 0.9
        heat[:, 1] = 0.15
        heat[[181, 200, 241], 0] = 0.2
        saved = heat.copy()
        bounds = exchange._segments(d["valid"], d["near"])
        boosted, active = exchange._calibrate(heat, d["valid"], bounds)
        self.assertTrue(active)
        self.assertGreater(boosted[181, 0], 0.8)
        self.assertAlmostEqual(boosted[241, 0], 0.2)
        np.testing.assert_array_equal(boosted[:, 1], saved[:, 1])
        np.testing.assert_array_equal(heat, saved)
        for cut in ("ignored", "side"):
            mask, side = d["valid"].copy(), d["near"].copy()
            if cut == "ignored":
                mask[190] = False
            else:
                side[190:] ^= True
            adjusted, _ = exchange._calibrate(heat, mask, exchange._segments(mask, side))
            self.assertAlmostEqual(adjusted[181, 0], 0.2)
        heat[1:150:5, 0] = 0.99
        self.assertFalse(exchange._calibrate(heat, d["valid"], bounds)[1])

    def test_weak_fragments_preserve_simultaneous_blocks(self):
        rows = [
            dict(frame=3, action="serve"),
            dict(frame=33, action="attack"),
            dict(frame=33, action="block"),
            dict(frame=100 * 3, action="serve"),
        ]
        heat = np.zeros(120)
        heat[100] = 0.99
        self.assertEqual(exchange._trim(rows, 3, heat), rows[2:])
        heat[11] = 0.99
        self.assertEqual(exchange._trim(rows, 3, heat), rows)

    def test_independent_block_prevents_overriding_a_swing(self):
        d = self.inputs(fps=60)
        d["head"]["bias"] = -10.0
        d["u"][20, :] = 0.9999
        d["a"][20] = [0, 0, 0, 1, 0]
        d["p"][20, 0] = [1, 0, 0, 0]
        d["p"][20, 1] = [0, 0, 0, 1]
        rows = exchange.predict(**d)
        self.assertEqual(
            [(r["frame"], r["actor"], r["action"]) for r in rows],
            [(120, "A", "attack"), (120, "D", "block")],
        )
        d["u"][20, 1] = 0
        self.assertEqual(exchange.predict(**d)[0]["action"], "freeball")

    def test_feature_order_and_clip_edges(self):
        d = self.inputs()
        d["x"][:, 2, 0] = 1
        d["x"][0, 2, 9] = 2
        d["x"][-1, 2, 10] = 3
        d["scene"][1, -5] = 4
        f = exchange._features(d["x"], d["scene"], np.array([0, 63]), np.array([2, 2]))
        self.assertEqual(f.shape, (2, 22))
        np.testing.assert_array_equal(f[:, [0, 1, 2, 18]], [[1, 2, 0, 4], [1, 0, 3, 0]])

    def test_possession_and_return_windows_stop_at_exclusions_and_side_swaps(self):
        d = self.inputs()
        d["head"]["bias"] = -0.7
        d["head"]["weights"][1] = -2
        d["x"][20, 0, 9] = 3
        d["u"][:, 0] = 0.99
        rows = [
            dict(frame=18 * 3, actor="A", action="attack"),
            dict(frame=27 * 3, actor="C", action="pass"),
        ]
        with patch.object(exchange.contact_sequence, "predict", return_value=rows):
            self.assertEqual(exchange.predict(**d)[0]["action"], "freeball")
            d["valid"][19] = False
            out = exchange.predict(**d)
            self.assertEqual(out, rows)
            d["valid"][19] = True
            d["near"][19:] ^= True
            self.assertEqual(exchange.predict(**d), rows)
            self.assertEqual(rows[0]["action"], "attack")

    def test_crossing_set_and_failed_set(self):
        d = self.inputs()
        d["head"]["bias"] = -0.7
        d["a"][39] = [0, 0, 0.95, 0, 0.05]
        d["u"][:, 0] = 0.99
        rows = [
            dict(frame=12, action="set", actor="A"),
            dict(frame=54, action="pass", actor="C"),
            dict(frame=117, action="freeball", actor="D"),
        ]
        with patch.object(exchange.contact_sequence, "predict", return_value=rows):
            out = exchange.predict(**d)
        self.assertEqual([r["action"] for r in out], ["freeball", "pass", "set"])

    def test_large_roster_uses_base_decoder(self):
        d = self.inputs(players=12)
        d["u"][8, 0] = 0.9999
        d["a"][8] = [0, 0, 0, 1, 0]
        d["p"][8, 0] = np.eye(12)[4]
        d["head"]["bias"] = -10.0
        expected = base_predict(**{k: v for k, v in d.items() if k not in ("head", "scene", "x")})
        self.assertTrue(expected)
        self.assertEqual(exchange.predict(**d), expected)


if __name__ == "__main__":
    unittest.main()
