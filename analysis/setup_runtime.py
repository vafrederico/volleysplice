"""Choose one ONNX Runtime wheel for the local analysis environment."""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import platform
import subprocess
import sys

from .devices import CudaUnavailable, cuda_identity, cuda_visible


def _installed(package):
    try:
        version(package)
        return True
    except PackageNotFoundError:
        return False


def requirements():
    # The two wheels write the same Python files. Never install one over
    # the other or uninstall a user's existing environment automatically.
    cpu, gpu = _installed("onnxruntime"), _installed("onnxruntime-gpu")
    if cpu and gpu:
        raise RuntimeError("Both ONNX Runtime wheels are installed. Use a clean virtual environment.")
    supported = (platform.system() in ("Linux", "Windows")
                 and platform.machine().lower() in ("x86_64", "amd64"))
    if not cpu and not gpu and supported and cuda_visible():
        try:
            cuda_identity()
        except CudaUnavailable:
            pass
        else:
            gpu = True
    return "requirements-cuda.txt" if gpu else "requirements.txt"


if __name__ == "__main__":
    path = Path(__file__).with_name(requirements())
    print(f"Using {path.name}", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(path)], check=True)
