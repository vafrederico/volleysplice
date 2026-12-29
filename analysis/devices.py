"""Device selection for complete runs. Never change providers partway through a recording."""

from contextlib import contextmanager, redirect_stdout
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import subprocess
import sys


def add_device_argument(parser):
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="Select the accelerator for eligible stages. Explicit CUDA requires a working GPU.")


class CudaUnavailable(RuntimeError):
    """Setup or execution failed on the accelerator, before publishing any outputs."""


def cuda_visible():
    return os.environ.get("CUDA_VISIBLE_DEVICES", "0").strip() not in ("", "-1")


def cuda_provider_available():
    import onnxruntime as ort

    return cuda_visible() and "CUDAExecutionProvider" in ort.get_available_providers()


def cuda_identity():
    """Require a driver and GPU fingerprint before reusing CUDA observations."""
    try:
        gpus = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"],
            timeout=5, text=True, stderr=subprocess.PIPE,
        ).strip()
    except (OSError, subprocess.SubprocessError) as error:
        raise CudaUnavailable("Cannot fingerprint CUDA with nvidia-smi") from error
    if not gpus:
        raise CudaUnavailable("No NVIDIA devices reported")
    libraries = {}
    for package in ("nvidia-cudnn-cu12", "nvidia-cublas-cu12", "nvidia-cuda-runtime-cu12"):
        try:
            libraries[package] = version(package)
        except PackageNotFoundError:
            pass
    return [gpus, os.environ.get("CUDA_VISIBLE_DEVICES"), os.environ.get("CUDA_DEVICE_ORDER"), libraries]


def run_with_device(requested, run, *, prefer_cuda=lambda: True):
    """Call run(resolved_device) and return its value and the device decision.

    Only an accelerator failure in auto mode can retry. The caller must
    restart from the original inputs, including a separate CPU cache lookup.
    """
    if requested not in ("auto", "cpu", "cuda"):
        raise ValueError("Expected device auto, cpu or cuda")
    if requested == "cpu":
        reason = "explicit"
    elif not cuda_provider_available():
        reason = "CUDA execution provider unavailable or disabled"
        if requested == "cuda":
            raise CudaUnavailable(reason)
    elif requested == "auto" and not prefer_cuda():
        reason = "CPU preferred for this workload"
    else:
        try:
            result = run("cuda")
        except CudaUnavailable as error:
            if requested == "cuda":
                raise
            reason = f"CUDA unavailable, retried on CPU ({error})"
        else:
            return result, dict(requestedDevice=requested, device="cuda",
                                deviceReason="explicit" if requested == "cuda" else "CUDA preferred")
    return run("cpu"), dict(requestedDevice=requested, device="cpu", deviceReason=reason)


@contextmanager
def cuda_operation(stage):
    """Limit automatic retries to provider-specific calls, never data or parity checks."""
    try:
        yield
    except CudaUnavailable:
        raise
    except Exception as error:
        # ORT's pybind exceptions do not all derive from RuntimeError.
        if (not isinstance(error, (ImportError, OSError, RuntimeError))
                and not type(error).__module__.startswith("onnxruntime.")):
            raise
        raise CudaUnavailable(f"{stage} failed ({type(error).__name__})") from error


def onnx_session(model: Path | bytes, device: str, *, capture=False):
    """A single-threaded ONNX session on a resolved device, with no implicit retry."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    source = str(model) if isinstance(model, Path) else model
    if device == "cpu":
        return ort.InferenceSession(source, sess_options=options, providers=["CPUExecutionProvider"])
    if device != "cuda":
        raise ValueError("Resolve the device before creating a session")
    provider = ("CUDAExecutionProvider", {
        "use_tf32": "0", "cudnn_conv_algo_search": "HEURISTIC", "enable_cuda_graph": str(int(capture)),
    })
    # ORT can print provider diagnostics to stdout. Preserve the CLI's JSON.
    with cuda_operation("ONNX CUDA setup"), redirect_stdout(sys.stderr):
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        session = ort.InferenceSession(source, sess_options=options, providers=[provider])
        if session.get_providers()[0] != provider[0]:
            raise CudaUnavailable("ONNX Runtime could not initialize CUDA")
        session.disable_fallback()
        return session
