"""Private, content-addressed replay observations. Never cache a contact decision."""

from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import subprocess
from tempfile import NamedTemporaryFile

import cv2
import numpy as np


def _digest(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _runtime(device):
    import onnxruntime as ort

    info = [device, platform.machine(), platform.processor(), platform.python_version(),
            np.__version__, cv2.getBuildInformation(), ort.__version__, ort.get_build_info(),
            subprocess.check_output(["ffmpeg", "-version"]).decode(errors="replace")]
    if device == "cuda":
        info.extend([version("torch"), version("onnx"), os.environ.get("CUDA_VISIBLE_DEVICES"),
                     subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version",
                                              "--format=csv,noheader"]).decode()])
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
               "replay_cpu", "replay_inference", "replay_cache", "frame_pipeline"]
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
    return sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def _checksum(key, arrays):
    digest = sha256(key.encode())
    for name, value in sorted(arrays.items()):
        digest.update(repr((name, value.shape, value.dtype.str)).encode())
        if value.size:
            digest.update(memoryview(np.ascontiguousarray(value)).cast("B"))
    return digest.hexdigest()


def save(directory, key, data):
    directory.mkdir(parents=True, exist_ok=True)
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
    checksum = _checksum(key, arrays)
    temp = NamedTemporaryFile(dir=directory, delete=False)
    try:
        with temp:
            np.savez(temp, checksum=checksum, **arrays)
        os.replace(temp.name, directory / (key + ".npz"))
    finally:
        Path(temp.name).unlink(missing_ok=True)


def load(directory, key):
    path = directory / (key + ".npz")
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files if name != "checksum"}
        if _checksum(key, data) != archive["checksum"].item():
            raise ValueError("Replay observation checksum failed")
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
