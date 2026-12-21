import unittest

import numpy as np
import onnx
import onnxruntime as ort
import torch

from analysis.contact_encoder import ContactEncoder, DEFAULT_WEIGHTS
from analysis.mobile_visual_features import preprocess_frame, regional_pool_weights


class ContactEncoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.encoder = ContactEncoder("cpu")
        # Expose the tensor before the graph's final regional pooling, in memory only.
        graph = onnx.load(DEFAULT_WEIGHTS)
        assert graph.graph.node[-4].op_type == "Reshape"
        output = graph.graph.node[-4].input[0]
        graph.graph.output.append(onnx.helper.make_tensor_value_info(
            output, onnx.TensorProto.FLOAT, [1, 960, 7, 7]))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        cls.reference = ort.InferenceSession(
            graph.SerializeToString(), options, providers=["CPUExecutionProvider"])

    def check_encoder(self, encoder):
        rng = np.random.default_rng(42)
        for height, width in [(270, 480), (241, 143)]:
            image = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
            frames = [image, image[:, ::-1]]
            result = encoder.encode(frames)
            self.assertEqual(result.shape, (2, 960, 7, 7))
            self.assertEqual(result.dtype, np.float16)
            self.assertTrue(result.flags.c_contiguous)
            for sample, frame in zip(result, frames):
                tensor, box, _ = preprocess_frame(frame)
                pool = regional_pool_weights(box[None], 7, 7)
                tokens, spatial = self.reference.run(None, {"image": tensor[None], "pool_weights": pool})
                actual = sample.astype(np.float32)
                pooled = np.einsum("chw,rhw->rc", actual, pool[0])
                # Error budget includes FP16 storage and optional CUDA TF32 convolutions.
                budget = 0.003 if encoder.device.type == "cuda" else 0.0005
                for got, wanted in [(actual, spatial[0]), (pooled, tokens[0])]:
                    error = np.linalg.norm(got - wanted) / np.linalg.norm(wanted)
                    self.assertLess(error, budget)

    def test_production_parity(self):
        self.check_encoder(self.encoder)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_production_parity(self):
        self.check_encoder(ContactEncoder("cuda", weights_path=DEFAULT_WEIGHTS))

    def test_input_contract(self):
        self.assertEqual(self.encoder.encode([]).shape, (0, 960, 7, 7))
        image = np.zeros((128, 128, 3), np.uint8)
        for frames in [[image, image[1:]], [image.astype(np.float32)], [image[:, :, 0]], [image[:0]]]:
            with self.assertRaises(ValueError):
                self.encoder.encode(frames)


if __name__ == "__main__":
    unittest.main()
