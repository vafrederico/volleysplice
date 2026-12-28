"""Research reference for raw YOLO11n-pose ONNX inference.

Supply a local external model without embedded NMS. Inputs are single 960 x 540
BGR frames. Outputs are unassigned people (including spectators) in the source
coordinate system. Identity and court-side assignment are separate stages.

Use PoseDetector for the 640-wide baseline, DualPoseDetector for separate
wide and center models, or PackedPoseDetector for the stacked-view model.
The court filters assume an end-line camera with players near image center.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


_INPUT = (1, 3, 384, 640)
_OUTPUT = (1, 56, 5040)
_DTYPES = {"tensor(float)": np.float32, "tensor(float16)": np.float16}
# Match the original float32 divide followed by the model's input cast.
# OpenCV can move the half-precision bit patterns through its uint16 kernels.
_UNIT = np.arange(256, dtype=np.float32) / 255
_HALF_BITS = _UNIT.astype(np.float16).view(np.uint16)


def _validate_frame(frame: np.ndarray, dtype) -> None:
    if frame.shape != (540, 960, 3) or frame.dtype != np.uint8:
        raise ValueError("Expected one 540 x 960 x 3 uint8 BGR frame")
    if dtype not in (np.float32, np.float16):
        raise ValueError("Expected float32 or float16 tensor type")


def preprocess(frame: np.ndarray, dtype=np.float32) -> np.ndarray:
    """Resize, center-pad with gray, and return contiguous NCHW RGB in [0, 1]."""
    _validate_frame(frame, dtype)
    return _tensor(frame, _INPUT[2:], (_View(0, 0, 960, 540, 12, 360),), dtype)


def _nms(boxes: np.ndarray, threshold: float = .5, limit: int = 20) -> list[int]:
    """Suppress overlapping boxes. Input must already be in descending score order."""
    left, top, right, bottom = boxes.T
    area = (right - left) * (bottom - top)
    indices = np.arange(len(boxes))
    keep = []
    while len(indices) and len(keep) < limit:
        i, rest = indices[0], indices[1:]
        keep.append(int(i))
        width = np.minimum(right[i], right[rest]) - np.maximum(left[i], left[rest])
        height = np.minimum(bottom[i], bottom[rest]) - np.maximum(top[i], top[rest])
        overlap = np.maximum(width, 0) * np.maximum(height, 0)
        indices = rest[overlap <= threshold * (area[i] + area[rest] - overlap)]
    return keep


def decode(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return N x 5 clipped xyxy/score boxes and N x 17 x 3 unclipped COCO xy/conf."""
    if raw.shape != _OUTPUT or raw.dtype not in (np.float16, np.float32):
        raise ValueError("Expected a raw float32 or float16 [1, 56, 5040] pose tensor")
    scores = raw[0, 4].astype(np.float32, copy=False)
    valid = np.flatnonzero(scores > 0.085)
    top = valid[np.argsort(-scores[valid], kind="stable")[:180]]
    rows = raw[0].T[top].astype(np.float32, copy=False)
    origin = rows[:, :2] - 0.5 * rows[:, 2:4]
    boxes = np.column_stack((origin, origin + rows[:, 2:4]))
    boxes[:, 1::2] -= 12
    boxes *= 1.5
    np.clip(boxes, 0, (960, 540, 960, 540), out=boxes)
    good = (boxes[:, 3] - boxes[:, 1] > 25) & (boxes[:, 2] - boxes[:, 0] > 6)
    boxes, rows = boxes[good], rows[good]
    keep = _nms(boxes)
    points = rows[keep, 5:].reshape(-1, 17, 3)
    points[:, :, 1] -= 12
    points[:, :, :2] *= 1.5
    return np.column_stack((boxes[keep], rows[keep, 4])), points


@dataclass(frozen=True)
class _View:
    """Source crop mapped to a full-width vertical region of the model input."""

    x: int
    y: int
    width: int
    height: int
    top: int
    rows: int
    centered: bool = False


_WIDE = _View(0, 180, 960, 360, 0, 480)
_CENTER = _View(192, 170, 576, 252, 14, 420, True)
_PACK_WIDE = _View(0, 156, 960, 384, 0, 333)
_PACK_CENTER = _View(224, 194, 512, 224, 372, 364, True)
_WIDE_SIZE = (480, 1280)
_CENTER_SIZE = (448, 960)
_PACK_SIZE = (736, 832)


def _far_view(anchors):
    """Locate a 2:1 view from far-side roster boxes, allowing space for jumps."""
    boxes = np.asarray(anchors, dtype=np.float64)
    if boxes.ndim != 2 or boxes.shape[1] != 4 or len(boxes) == 0:
        raise ValueError("Far zoom requires at least one far-side roster box")
    left, top, right, bottom = boxes.T
    if not np.all(
        (0 <= left) & (left < right) & (right <= 960)
        & (0 <= top) & (top < bottom) & (bottom <= 540)
    ):
        raise ValueError("Expected far-side xyxy boxes in 960x540 coordinates")
    width = min(960, int(np.ceil((right.max() - left.min() + 48) / 32)) * 32)
    height = width // 2
    x = int(np.clip(np.median(boxes[:, [0, 2]]) - width / 2, 0, 960 - width))
    y = int(np.clip(bottom.max() + 26 - height, 0, 540 - height))
    return _View(x, y, width, height, 0, _WIDE_SIZE[0])


def _tensor(frame, size, views, dtype):
    height, width = size
    table = _HALF_BITS if dtype == np.float16 else _UNIT
    tensor = np.empty((1, 3, height, width), table.dtype)
    if len(views) != 1 or views[0].rows != height:
        tensor.fill(table[114])
    for view in views:
        region = frame[view.y:view.y + view.height, view.x:view.x + view.width]
        image = cv2.resize(region, (width, view.rows), interpolation=cv2.INTER_LINEAR)
        planes = tensor[0, ::-1, view.top:view.top + view.rows]
        for channel, plane in zip(cv2.split(image), planes):
            cv2.LUT(channel, table, dst=plane)
    return tensor.view(dtype)


def preprocess_dual(frame: np.ndarray, dtype=np.float32) -> tuple[np.ndarray, np.ndarray]:
    """Return the wide 480 x 1280 and center 448 x 960 RGB tensors, in that order."""
    _validate_frame(frame, dtype)
    return (_tensor(frame, _WIDE_SIZE, (_WIDE,), dtype),
            _tensor(frame, _CENTER_SIZE, (_CENTER,), dtype))


def preprocess_packed(frame: np.ndarray, dtype=np.float32) -> np.ndarray:
    """Stack two resized crops in one 736 x 832 RGB tensor with a 39-row gray gap."""
    _validate_frame(frame, dtype)
    return _tensor(frame, _PACK_SIZE, (_PACK_WIDE, _PACK_CENTER), dtype)


def _output_shape(size):
    height, width = size
    return 1, 56, sum((height // stride) * (width // stride) for stride in (8, 16, 32))


def _candidates(raw, size, limit):
    if raw.shape != _output_shape(size) or raw.dtype not in (np.float16, np.float32):
        raise ValueError(f"Expected a raw float32 or float16 {_output_shape(size)} pose tensor")
    # Keep the benchmark's candidate ordering for equal FP16 scores.
    if size == _PACK_SIZE:
        indices = np.flatnonzero(raw[0, 4] >= .02)
        scores = raw[0, 4, indices].astype(np.float32, copy=False)
        top = indices[np.argsort(-scores)[:limit]]
    else:
        top = np.argsort(-raw[0, 4].astype(np.float32, copy=False))[:limit]
    return raw[0].T[top].astype(np.float32, copy=False)


def _decode_view(rows, view, size, packed):
    width = size[1]
    valid = rows[:, 4] >= (.02 if view.centered else .05)
    if packed:
        # Route by box center. Predictions in the separator belong to neither view.
        valid &= (rows[:, 1] > view.top) & (rows[:, 1] < view.top + view.rows)
    rows = rows[valid]
    origin = rows[:, :2] - rows[:, 2:4] * .5
    boxes = np.column_stack((origin, origin + rows[:, 2:4]))
    boxes[:, ::2] = np.clip(boxes[:, ::2] * view.width / width + view.x, 0, 960)
    boxes[:, 1::2] = np.clip(
        (boxes[:, 1::2] - view.top) * view.height / view.rows + view.y, 0, 540
    )
    good = (boxes[:, 3] - boxes[:, 1] > 20) & (boxes[:, 2] - boxes[:, 0] > 5)
    boxes, rows = boxes[good], rows[good]
    keep = _nms(boxes, .54, 40)
    boxes, rows = boxes[keep], rows[keep]

    # Small people at the edges are usually spectators or on an adjacent court.
    left, top, right, bottom = boxes.T
    h = bottom - top
    cx = (left + right) * .5
    good = (h > 50) & ((h > 85) | ((cx > 220) & (cx < 740)))
    if view.centered:
        good &= (left > view.x + 4) & (right < view.x + view.width - 4)
        good &= bottom < view.y + view.height - 4
        if packed:
            good &= top > view.y + 4
    rows = rows[good]
    points = rows[:, 5:].reshape(-1, 17, 3)
    points[:, :, 0] = points[:, :, 0] * view.width / width + view.x
    points[:, :, 1] = (points[:, :, 1] - view.top) * view.height / view.rows + view.y
    return np.column_stack((boxes[good], rows[:, 4])), points


def _decode_far(raw, view):
    """Map the extra wide-model pass back to the uncompressed source crop."""
    rows = _candidates(raw, _WIDE_SIZE, 220)
    rows = rows[rows[:, 4] >= .02]
    half = rows[:, 2:4] * .5
    boxes = np.column_stack((rows[:, :2] - half, rows[:, :2] + half))
    boxes[:, ::2] = view.x + boxes[:, ::2] * view.width / _WIDE_SIZE[1]
    boxes[:, 1::2] = view.y + boxes[:, 1::2] * view.height / _WIDE_SIZE[0]
    keep = _nms(boxes, .58, 60)
    boxes, rows = boxes[keep], rows[keep]
    left, top, right, bottom = boxes.T
    good = (
        (left > view.x + 1) & (right < view.x + view.width - 1)
        & (top > view.y + 1) & (bottom < view.y + view.height - 1)
        & (right - left >= 5) & (bottom - top > 25)
    )
    points = rows[good, 5:].reshape(-1, 17, 3)
    points[:, :, 0] = view.x + points[:, :, 0] * view.width / _WIDE_SIZE[1]
    points[:, :, 1] = view.y + points[:, :, 1] * view.height / _WIDE_SIZE[0]
    return np.column_stack((boxes[good], rows[good, 4])), points


def _merge(wide, center, *, strict=False):
    """Keep wide-view boxes on overlap and take up to 20 people by confidence."""
    a, p = wide
    b, q = center
    lo = np.maximum(b[:, None, :2], a[None, :, :2])
    hi = np.minimum(b[:, None, 2:4], a[None, :, 2:4])
    intersection = np.prod(np.maximum(hi - lo, 0), axis=2)
    area_a = np.prod(a[:, 2:4] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:4] - b[:, :2], axis=1)
    overlap = intersection / (area_a[None, :] + area_b[:, None] - intersection)
    novel = (overlap < .42).all(axis=1) if strict else ~(overlap > .42).any(axis=1)
    boxes = np.vstack((a, b[novel]))
    points = np.concatenate((p, q[novel]))
    order = np.argsort(-boxes[:, 4])[:20]
    return boxes[order], points[order]


def decode_dual(wide: np.ndarray, center: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Merge raw [1,56,12600] and [1,56,8820] outputs in 960 x 540 coordinates."""
    return _merge(
        _decode_view(_candidates(wide, _WIDE_SIZE, 180), _WIDE, _WIDE_SIZE, False),
        _decode_view(_candidates(center, _CENTER_SIZE, 180), _CENTER, _CENTER_SIZE, False),
    )


def decode_packed(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a raw [1,56,12558] output and merge in 960 x 540 coordinates."""
    rows = _candidates(raw, _PACK_SIZE, 280)
    return _merge(_decode_view(rows, _PACK_WIDE, _PACK_SIZE, True),
                  _decode_view(rows, _PACK_CENTER, _PACK_SIZE, True))


def _cpu_options(threads, *, spin=False):
    import onnxruntime as ort

    if threads < 1:
        raise ValueError("Expected a positive thread count")
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "1" if spin else "0")
    return options


class _Runtime:
    def __init__(self, model_path, threads: int, size):
        import onnxruntime as ort

        # Replay can supply a session compiled for the local CPU. Keep the
        # same input and output validation for either way of loading a model.
        if hasattr(model_path, "get_inputs"):
            self.session = model_path
        else:
            self.session = ort.InferenceSession(
                str(model_path), _cpu_options(threads), providers=["CPUExecutionProvider"]
            )
        inp, = self.session.get_inputs()
        out, = self.session.get_outputs()
        if (tuple(inp.shape) != (1, 3, *size) or tuple(out.shape) != _output_shape(size)
                or inp.type not in _DTYPES or out.type not in _DTYPES):
            raise ValueError(f"Expected a static raw {size[0]} x {size[1]} pose model")
        self.input_name = inp.name
        self.dtype = _DTYPES[inp.type]

    def run(self, tensor):
        output, = self.session.run(None, {self.input_name: tensor})
        return output


class PoseDetector(_Runtime):
    """Single-frame ONNX Runtime CPU adapter. Reuse a session for the entire video."""

    def __init__(self, model_path: str | Path, threads: int = 1):
        super().__init__(model_path, threads, _INPUT[2:])

    def detect(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return decode(self.run(preprocess(frame, self.dtype)))


class DualPoseDetector:
    """Two CPU sessions with matching precision. Optional far-side xyxy anchor
    boxes in 960x540 coordinates enable a third pass through the wide session.
    """

    def __init__(self, wide_path: str | Path, center_path: str | Path, threads: int = 1,
                 *, far_anchors=None):
        self.far = _far_view(far_anchors) if far_anchors is not None else None
        self.wide = _Runtime(wide_path, threads, _WIDE_SIZE)
        self.center = _Runtime(center_path, threads, _CENTER_SIZE)
        if self.wide.dtype != self.center.dtype:
            raise ValueError("Both models must use the same input precision")

    def detect(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        wide, center = preprocess_dual(frame, self.wide.dtype)
        result = decode_dual(self.wide.run(wide), self.center.run(center))
        if self.far is None:
            return result
        zoom = _tensor(frame, _WIDE_SIZE, (self.far,), self.wide.dtype)
        return _merge(result, _decode_far(self.wide.run(zoom), self.far), strict=True)


class PackedPoseDetector(_Runtime):
    """One CPU session for the stacked wide and center views."""

    def __init__(self, model_path: str | Path, threads: int = 1):
        super().__init__(model_path, threads, _PACK_SIZE)

    def detect(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return decode_packed(self.run(preprocess_packed(frame, self.dtype)))
