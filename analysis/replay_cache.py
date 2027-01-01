"""Private, content-addressed replay observations. Never cache a contact decision."""

from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path

import numpy as np

from . import array_cache, devices


def _digest(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _runtime(device):
    info = array_cache.runtime_identity(device)
    if device == "cuda":
        with devices.cuda_operation("Replay CUDA dependencies"):
            info.extend([version("torch"), version("onnx")])
    else:
        try:
            info.append(version("onnx"))
        except PackageNotFoundError:
            info.append(None)
    return info


def observation_key(args, root, roster, *, cuda_ops=None):
    """Hash contents, including the roster only when it sets the far view."""
    from .contact_tracking_predict import _area_kernel

    sources = ["contact_audio", "contact_pose", "contact_tracking_predict", "contact_trajectory",
               "contact_motion", "contact_landmarks", "replay_features", "replay_cuda",
               "replay_cpu", "replay_inference", "replay_cache", "frame_pipeline", "array_cache", "devices"]
    files = [Path(__file__).with_name(name + ".py") for name in sources]
    if _area_kernel is not None:
        from . import _replay_kernels

        files.append(Path(_replay_kernels.__file__))
    if cuda_ops is not None:
        files.extend((Path(__file__).with_name("replay_cuda_ops.py"), cuda_ops))
    files += [root / name for name in ("wide.onnx", "center.onnx", "ball.onnx", "run.py",
                                       "passcpu/detect.py", "pocket/gamma.py")]
    files.append(args.video)
    if args.audio is not None:
        files.append(args.audio)
    identity = [_runtime(args.device), [_digest(path) for path in files],
                roster if len(roster["players"]) == 12 else None,
                getattr(args, "sixes_pass", "batch")]
    # Sixes already captures descriptors whether or not the classifier runs.
    if len(roster["players"]) != 12 and getattr(args, "roster_appearance", False):
        identity.append("pose-aligned-descriptors")
    return sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def save(directory, key, data):
    arrays = {k: v for k, v in data.items() if v is not None}
    if "measurements" in arrays:
        # Keep each shape separate so the file never needs pickle support.
        arrays["grid"], arrays["zones"], arrays["motion_peaks"] = arrays.pop("measurements")
        if "paths" in arrays:
            # Neither motion nor trajectory extraction needs to revisit the video.
            arrays.pop("gray", None)
    if "crops" in arrays:
        # A 20-slot frame often has only four people. Keep the exact nonzero
        # patches, independently of thresholds or future roster assignments.
        crops = arrays.pop("crops")
        mask = crops.any(axis=(2, 3, 4))
        arrays["crop_mask"] = mask
        arrays["patches"] = crops[mask]
    array_cache.save(directory, key, arrays)


def load(directory, key):
    data = array_cache.load(directory, key)
    if data is None:
        return None
    data.setdefault("landmarks", None)
    if "crop_mask" in data:
        mask = data.pop("crop_mask")
        patches = data.pop("patches")
        crops = np.zeros((*mask.shape, *patches.shape[1:]), patches.dtype)
        crops[mask] = patches
        data["crops"] = crops
    if "grid" in data:
        data["measurements"] = data.pop("grid"), data.pop("zones"), data.pop("motion_peaks")
        if "paths" in data:
            data.setdefault("gray", None)
    return data
