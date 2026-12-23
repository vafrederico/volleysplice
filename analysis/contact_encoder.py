"""Extract the distilled rally encoder's last spatial features before regional pooling."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import onnx
import torch
from torch import nn
from torchvision.models import mobilenet_v3_large

from .mobile_visual_features import RGB_MEAN, RGB_STD, sha256_file


BUNDLES = Path(__file__).resolve().parents[1] / "prod/public/runtime/rally-models"
DEFAULT_WEIGHTS = BUNDLES / "recall/encoder.onnx"


def _load_features(path: Path) -> nn.Module:
    """Reconstruct the production backbone so the single-image ONNX can run in batches."""
    variants = json.loads((BUNDLES / "manifest.json").read_text())["variants"]
    if sha256_file(path) not in {v["files"]["encoder"]["sha256"] for v in variants.values()}:
        raise ValueError("Expected a pinned distilled-large web encoder")
    graph = onnx.load(path).graph
    weights = {w.name: w for w in graph.initializer}
    # ONNX already folded the BatchNorm transforms into the convolution kernels and biases.
    # The meta device avoids random initialization and preserves the training RNG state.
    with torch.device("meta"):
        features = mobilenet_v3_large(weights=None, norm_layer=lambda _: nn.Identity()).features
    convs = (m for m in features.modules() if isinstance(m, nn.Conv2d))
    nodes = (n for n in graph.node if n.op_type == "Conv")
    for conv, node in zip(convs, nodes, strict=True):
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        kernel, bias = (onnx.numpy_helper.to_array(weights[k]).copy() for k in node.input[1:])
        if (tuple(conv.weight.shape) != kernel.shape or bias.shape != (conv.out_channels,)
                or conv.groups != attrs["group"] or conv.stride != tuple(attrs["strides"])
                or conv.padding * 2 != tuple(attrs["pads"]) or conv.dilation != tuple(attrs["dilations"])):
            raise ValueError(f"Unexpected convolution layout in {node.name}")
        conv.weight = nn.Parameter(torch.from_numpy(kernel), requires_grad=False)
        conv.bias = nn.Parameter(torch.from_numpy(bias), requires_grad=False)
    return features.eval()


class ContactEncoder:
    """Frozen MobileNetV3-Large with FP32 inference and FP16 spatial feature storage."""

    def __init__(self, device: str = "cuda", weights_path: str | Path | None = None):
        self.device = torch.device(device)
        path = DEFAULT_WEIGHTS if weights_path is None else Path(weights_path)
        self.features = _load_features(path).to(self.device, memory_format=torch.channels_last)
        self.mean = torch.tensor(RGB_MEAN, device=self.device)
        self.std = torch.tensor(RGB_STD, device=self.device)

    @torch.inference_mode()
    def encode(self, frames: Sequence[np.ndarray]) -> np.ndarray:
        """Map equal-size BGR uint8 images to contiguous [batch, 960, 7, 7] features."""
        if not len(frames):
            return np.empty((0, 960, 7, 7), np.float16)
        shape = frames[0].shape
        if (len(shape) != 3 or shape[-1] != 3 or min(shape) < 1
                or any(f.dtype != np.uint8 or f.shape != shape for f in frames)):
            raise ValueError("Expected equal-size HWC BGR uint8 frames")
        height, width, _ = shape
        scale = 224 / max(height, width)
        h, w = max(1, round(height * scale)), max(1, round(width * scale))
        y, x = (224 - h) // 2, (224 - w) // 2
        # Match mobile_visual_features.preprocess_frame without its per-frame quality
        # statistics. Resize before channel conversion and upload only byte pixels.
        images = np.zeros((len(frames), 224, 224, 3), np.uint8)
        for dst, frame in zip(images, frames):
            scaled = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
            cv2.cvtColor(scaled, cv2.COLOR_BGR2RGB, dst=dst[y:y+h, x:x+w])
        pixels = torch.from_numpy(images).to(self.device).float()
        pixels.div_(255.).sub_(self.mean).div_(self.std)
        spatial = self.features(pixels.permute(0, 3, 1, 2))
        return spatial.half().contiguous().cpu().numpy()
