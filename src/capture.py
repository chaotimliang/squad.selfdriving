"""Screen capture using dxcam in continuous streaming mode.

Instead of grabbing individual frames on demand, starts a background capture
thread that buffers the latest frame. `grab_full()` returns the most recent
frame instantly (~0ms) from the buffer.
"""

import numpy as np

try:
    import dxcam
except ImportError:
    dxcam = None

_camera = None
_streaming = False

TARGET_FPS = 30  # Background capture rate — 30fps is plenty for our 20Hz tick


def _get_camera():
    global _camera
    if _camera is None:
        if dxcam is None:
            raise RuntimeError("dxcam is not installed. Run: pip install dxcam")
        _camera = dxcam.create(output_color="BGR")
    return _camera


def _ensure_streaming():
    """Start the background capture thread if not already running."""
    global _streaming
    cam = _get_camera()
    if not _streaming:
        cam.start(target_fps=TARGET_FPS, video_mode=False)
        _streaming = True


def grab_full() -> np.ndarray | None:
    """Get the latest captured frame. Returns a BGR numpy array or None.

    On first call, starts the background capture stream. Subsequent calls
    return the most recent buffered frame instantly (~0ms).
    """
    _ensure_streaming()
    return _camera.get_latest_frame()


def grab_region(left: int, top: int, right: int, bottom: int) -> np.ndarray | None:
    """Get the latest frame cropped to a region."""
    frame = grab_full()
    if frame is None:
        return None
    return frame[top:bottom, left:right].copy()


def release():
    """Stop streaming and release the camera resource."""
    global _camera, _streaming
    if _camera is not None:
        if _streaming:
            try:
                _camera.stop()
            except Exception:
                pass
            _streaming = False
        del _camera
        _camera = None
