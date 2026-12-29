"""Atomic, content-checked storage for research arrays. Use a separate key per input contract."""

from hashlib import sha256
import os
from pathlib import Path
import platform
import subprocess
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np


def runtime_identity(device):
    """Fingerprint the machine and the actual media and inference runtimes."""
    import cv2
    import onnxruntime as ort

    from .devices import cuda_identity

    return [device, cuda_identity() if device == "cuda" else None,
            platform.machine(), platform.processor(), platform.python_version(),
            np.__version__, cv2.getBuildInformation(), ort.__version__, ort.get_build_info(),
            *(subprocess.check_output([tool, "-version"]).decode(errors="replace")
              for tool in ("ffmpeg", "ffprobe"))]


def _checksum(key, arrays):
    digest = sha256(key.encode())
    for name, value in sorted(arrays.items()):
        digest.update(repr((name, value.shape, value.dtype.str)).encode())
        if value.size:
            digest.update(memoryview(np.ascontiguousarray(value)).cast("B"))
    return digest.hexdigest()


def _path(directory, key):
    if not key or any(c not in "-_" and not c.isalnum() for c in key):
        raise ValueError("Expected a cache key, not a path")
    return directory / (key + ".npz")


def save(directory: Path, key: str, arrays: dict[str, np.ndarray]) -> None:
    path = _path(directory, key)
    if "checksum" in arrays or any(value.dtype.hasobject for value in arrays.values()):
        raise ValueError("Cache requires non-object arrays and reserves the checksum field")
    directory.mkdir(parents=True, exist_ok=True)
    checksum = _checksum(key, arrays)
    temp = NamedTemporaryFile(dir=directory, delete=False)
    try:
        with temp:
            np.savez(temp, checksum=checksum, **arrays)
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def load(directory: Path, key: str) -> dict[str, np.ndarray] | None:
    path = _path(directory, key)
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as archive:
            data = {name: archive[name] for name in archive.files if name != "checksum"}
            if _checksum(key, data) != archive["checksum"].item():
                raise ValueError("Array cache checksum failed")
    except (BadZipFile, KeyError, EOFError, TypeError) as error:
        raise ValueError("Invalid array cache") from error
    return data
