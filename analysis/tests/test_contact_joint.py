import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from analysis import contact_joint as joint


class JointTests(unittest.TestCase):
    def test_exchange_decodes_without_context_and_emits_native_frame_numbers(self):
        import json

        t = 64
        x = np.zeros((t, 4, 199))
        heat = np.zeros((t, 2))
        heat[31, 0] = 0.999
        scores = dict(
            u=heat, a=np.eye(5)[np.zeros(t, int)], p=np.full((t, 2, 4), 0.25)
        )
        meta = SimpleNamespace(custom_metadata_map={"contact.sequence": "{}"})
        args = dict(
            team_path="unused", context_path=None,
            players=list("ABCD"), fps=30, scene=np.zeros((t, 88)), x=x,
            near=np.tile([True, True, False, False], (t, 1)), valid=np.arange(t) > 5,
            exchange_path=dict(center=[0] * 22, scale=[1] * 22, weights=[0] * 22, bias=0),
        )
        with patch.object(joint, "_session") as session, patch.object(
            joint, "team_outputs", return_value=scores
        ):
            session.return_value.get_modelmeta.return_value = meta
            rows = joint.predict_features(**args)
            self.assertEqual([r["frame"] for r in json.loads(json.dumps(rows))], [93])
            with self.assertRaises(ValueError):
                joint.predict_features(**args, role_path="other", shot_path="other")

    def test_chunking_restores_every_tick_with_context(self):
        lengths = []

        class Session:
            def run(self, names, batch):
                self_names = ["heat", "action", "actor"]
                if names != self_names:
                    raise ValueError(names)
                t = batch["scene"][..., 0]
                lengths.append(t.shape[1])
                return [t, batch["local"][..., 1], batch["side"]]

        t = np.arange(2111)
        scene = np.broadcast_to(t[:, None], (len(t), 88))
        x = np.broadcast_to(t[:, None, None], (len(t), 4, 199))
        near = np.broadcast_to(t[:, None] % 2, (len(t), 4))
        out = joint.team_outputs(Session(), scene, x, near)
        np.testing.assert_array_equal(out["u"], t)
        np.testing.assert_array_equal(out["a"], x[:, :, 1])
        np.testing.assert_array_equal(out["p"], near)
        self.assertEqual(lengths, [1120, 1183, 159])
        with self.assertRaises(ValueError):
            joint.team_outputs(Session(), scene[:-1], x, near)

    def test_metadata_controls_block_cutoff_and_context_does_not_replace_block(self):
        class Session:
            def get_modelmeta(self):
                return SimpleNamespace(custom_metadata_map={"contact.sequence": '{"block":0.90}'})

            def run(self, _, batch):
                u = np.zeros((1, 16, 2), np.float32)
                u[0, 7] = [0.999, 0.93]
                a = np.zeros((1, 16, 5), np.float32)
                a[0, :, 3] = 1
                p = np.zeros((1, 16, 2, 4), np.float32)
                p[..., 2] = 1
                return u, a, p

        primary = np.zeros((16, 4), np.float32)
        primary[:, 0] = 1
        with patch.object(joint, "_session", return_value=Session()), patch.object(
            joint.contact_context_actor, "predict", return_value=primary
        ):
            rows = joint.predict_features(
                team_path="unused",
                context_path="unused",
                players=list("ABCD"),
                fps=60,
                scene=np.zeros((16, 88)),
                x=np.zeros((16, 4, 199)),
                near=np.tile([True, True, False, False], (16, 1)),
                valid=np.ones(16, bool),
            )
        self.assertEqual(
            [(r["frame"], r["actor"], r["action"]) for r in rows],
            [(42, "A", "attack"), (42, "C", "block")],
        )
