import os
import time
import cv2
import subprocess
import platform
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class CameraInfo:
    index: int
    name: str
    frame_width: int
    frame_height: int
    backend: str


def _get_macos_camera_names() -> List[str]:
    """Return an ordered list of camera names from system_profiler."""
    try:
        result = subprocess.run(
            ["system_profiler", "SPCameraDataType"],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode != 0:
            return []
        names = []
        for line in result.stdout.splitlines():
            indent = len(line) - len(line.lstrip())
            stripped = line.strip()
            if (
                stripped.endswith(":")
                and indent == 4
                and not stripped.startswith("Camera")
                and "Unique ID" not in stripped
                and "Model ID" not in stripped
            ):
                names.append(stripped.rstrip(":"))
        return names
    except Exception:
        return []


def _get_device_name_linux(index: int) -> str:
    try:
        with open(f"/sys/class/video4linux/video{index}/name") as f:
            return f.read().strip()
    except FileNotFoundError:
        pass
    try:
        result = subprocess.run(
            ["v4l2-ctl", "--device", f"/dev/video{index}", "--info"],
            capture_output=True, text=True, timeout=5
        )
        for line in result.stdout.splitlines():
            if "Card type" in line:
                return line.split(":")[-1].strip()
    except FileNotFoundError:
        pass
    return f"Camera {index}"


def _get_device_name_windows(index: int) -> str:
    try:
        result = subprocess.run(
            [
                "powershell", "-Command",
                "Get-PnpDevice -Class Camera | Select-Object -ExpandProperty FriendlyName",
            ],
            capture_output=True, text=True, timeout=5
        )
        names = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        if index < len(names):
            return names[index]
    except Exception:
        pass
    return f"Camera {index}"


def _try_open_camera(
    index: int, backend: int, warmup_frames: int = 5, frame_timeout: float = 3.0
) -> Optional[cv2.VideoCapture]:
    """Attempt to open a camera and confirm it can deliver at least one frame.

    Reads up to warmup_frames, waiting up to frame_timeout seconds total,
    to accommodate slow-initializing devices like Continuity Camera.
    """
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        return None

    start = time.monotonic()
    for _ in range(warmup_frames):
        ret, _ = cap.read()
        if ret:
            return cap
        if time.monotonic() - start > frame_timeout:
            break
        time.sleep(0.3)

    cap.release()
    return None


def discover_cameras(max_index: int = 10, verbose: bool = False) -> List[CameraInfo]:
    """Probe camera indices 0 through max_index-1 and return info for each
    that successfully opens and delivers a frame.

    Deduplicates by (name, resolution) to handle macOS exposing the same
    physical device under multiple indices.
    """
    system = platform.system()
    cameras = []
    seen = set()

    macos_names = _get_macos_camera_names() if system == "Darwin" else []

    stderr_fd = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    if not verbose:
        os.dup2(devnull, 2)

    try:
        for i in range(max_index):
            cap = None

            if system == "Darwin":
                cap = _try_open_camera(i, cv2.CAP_AVFOUNDATION)
                if cap is None:
                    cap = _try_open_camera(i, cv2.CAP_ANY)
            else:
                cap = _try_open_camera(i, cv2.CAP_ANY)

            if cap is None:
                continue

            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            backend = cap.getBackendName()
            cap.release()

            if system == "Darwin":
                name = macos_names[i] if i < len(macos_names) else f"Camera {i}"
            elif system == "Linux":
                name = _get_device_name_linux(i)
            elif system == "Windows":
                name = _get_device_name_windows(i)
            else:
                name = f"Camera {i}"

            device_key = (name, width, height)
            if device_key in seen:
                continue
            seen.add(device_key)

            cameras.append(CameraInfo(
                index=i,
                name=name,
                frame_width=width,
                frame_height=height,
                backend=backend,
            ))
    finally:
        os.dup2(stderr_fd, 2)
        os.close(stderr_fd)
        os.close(devnull)

    return cameras


def find_camera_by_name(substring: str) -> Optional[int]:
    """Return the device index of the first camera whose name contains
    the given substring (case-insensitive), or None if not found.
    """
    for cam in discover_cameras():
        if substring.lower() in cam.name.lower():
            return cam.index
    return None


if __name__ == "__main__":
    print("Discovering cameras...")
    found = discover_cameras(verbose=True)
    if not found:
        print("No cameras discovered.")
        print()
        print("Troubleshooting on macOS:")
        print("  1. Run: tccutil reset Camera")
        print("  2. Re-run this script from Terminal.app.")
        print("  3. Grant access when prompted.")
        print("  4. Check System Settings > Privacy & Security > Camera.")
    else:
        for cam in found:
            print(f"  [{cam.index}] {cam.name}  "
                  f"{cam.frame_width}x{cam.frame_height}  ({cam.backend})")
