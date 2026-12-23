"""Batched YOLOX-Nano boxes for contact research.

Use the person-alternative experiment's trusted assets directory containing
yolox_nano.pth and YOLOX-<YOLOX_COMMIT>. Install matching torch/torchvision,
OpenCV, numpy and YOLOX dependencies (loguru, psutil, tabulate), or put
the experiment's python-dependencies directory on PYTHONPATH. Pass the
assets directory explicitly. This module does not download weights.

Feed decoded BGR frames, typically 16–32 at a time. Boxes include spectators
and may miss distant or occluded players. Assign identities separately.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
from torchvision.ops import nms

from analysis.person_alternative_detectors import MAXIMUM_DETECTIONS, YoloXNanoDetector


_HEIGHT, _WIDTH = 448, 800
_SCORE = 0.12
_IOU = 0.45
_CANDIDATES = 256


def _batch(frames: Sequence[np.ndarray]) -> tuple[np.ndarray, float]:
    """Preserve the detector's BGR, top-left letterbox and 0–255 input range."""
    shape = frames[0].shape
    if (len(shape) != 3 or shape[2] != 3 or min(shape) < 1
            or any(im.shape != shape or im.dtype != np.uint8 for im in frames)):
        raise ValueError("Expected identically shaped uint8 HWC BGR frames")
    height, width = shape[:2]
    scale = min(_HEIGHT / height, _WIDTH / width)
    h, w = max(1, int(height * scale)), max(1, int(width * scale))
    batch = np.empty((len(frames), _HEIGHT, _WIDTH, 3), dtype=np.uint8)
    batch[:, h:] = 114
    batch[:, :h, w:] = 114
    for index, frame in enumerate(frames):
        cv2.resize(frame, (w, h), dst=batch[index, :h, :w], interpolation=cv2.INTER_LINEAR)
    return batch, scale


def _people(predictions: torch.Tensor, width: int, height: int, scale: float) -> list[np.ndarray]:
    """Filter COCO person class before NMS and transfer candidates once per batch."""
    probability, category = predictions[..., 5:].max(dim=-1)
    scores = (predictions[..., 4] * probability).masked_fill_(category != 0, 0)
    scores, idx = scores.topk(min(_CANDIDATES, scores.shape[1]), dim=1)
    boxes = predictions[..., :4].gather(1, idx[..., None].expand(-1, -1, 4))
    # CPU NMS avoids synchronizing CUDA for each image's variable-length result.
    rows = torch.cat((boxes, scores[..., None]), dim=2).float().cpu()
    center, extent = rows[..., :2] / scale, rows[..., 2:4] / (2 * scale)
    rows[..., :2], rows[..., 2:4] = center - extent, center + extent
    rows[..., 0:4:2].clamp_(0, width)
    rows[..., 1:4:2].clamp_(0, height)
    valid = ((rows[..., 4] >= _SCORE) & (rows[..., 2] > rows[..., 0])
             & (rows[..., 3] > rows[..., 1]))
    outputs = []
    for frame, mask in zip(rows, valid):
        candidates = frame[mask]
        keep = nms(candidates[:, :4], candidates[:, 4], _IOU)[:MAXIMUM_DETECTIONS]
        outputs.append(candidates[keep].numpy())
    return outputs


class PersonDetector:
    """Return absolute float32 (left, top, right, bottom, confidence) per frame."""

    def __init__(self, assets: Path | str, device: str = "cuda"):
        self.device = torch.device(device)
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        detector = YoloXNanoDetector(Path(assets))
        self.model = detector.model.eval().to(
            device=self.device, dtype=self.dtype, memory_format=torch.channels_last
        )

    @torch.inference_mode()
    def detect(self, frames: Sequence[np.ndarray]) -> list[np.ndarray]:
        if not len(frames):
            return []
        batch, scale = _batch(frames)
        inputs = torch.from_numpy(batch).to(self.device, dtype=self.dtype).permute(0, 3, 1, 2)
        height, width = frames[0].shape[:2]
        return _people(self.model(inputs), width, height, scale)
