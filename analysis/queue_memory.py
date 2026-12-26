"""Optional Windows physical-memory check at WSL research queue boundaries."""
import os
import subprocess


def check_windows_headroom() -> None:
    """Check immediately before launch, leaving existing workers untouched."""
    name = "VOLLEYCUT_MIN_WINDOWS_FREE_MIB"
    minimum = os.environ.get(name)
    if minimum is None:
        return
    if not minimum.isascii() or not minimum.isdecimal() or int(minimum) < 1:
        raise ValueError(f"{name} must be a positive integer in MiB")
    try:
        result = subprocess.run(
            ["powershell.exe", "-NoLogo", "-NoProfile", "-NonInteractive", "-Command",
             "$ErrorActionPreference='Stop'; (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"],
            capture_output=True, check=True, text=True, timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError("Cannot check Windows physical memory before queue launch") from error
    # Win32_OperatingSystem reports KiB. WSL MemAvailable can include memory
    # that the Windows host needs for other applications.
    kib = result.stdout.strip()
    if not kib.isascii() or not kib.isdecimal():
        raise RuntimeError("Invalid Windows physical memory sample")
    free = int(kib) // 1024
    if free < int(minimum):
        raise RuntimeError(f"Windows has {free} MiB free, below the {minimum} MiB queue floor. "
                           "Resume the queue when physical memory is available.")
