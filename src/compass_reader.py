"""Compass heading reader using frame-to-frame phase correlation.

The Squad compass bar scrolls horizontally as the player turns. By tracking
the horizontal pixel shift between consecutive frames via phase correlation,
we can compute the heading change each frame.

Absolute heading comes from map reads (icon cone detection) every ~8 seconds.
No templates, no OCR, no calibration files required.

Auto-calibration: after two map reads, we know the actual heading change AND
the accumulated pixel shift — so degrees_per_pixel is derived automatically.
"""

import math
import time

import cv2
import numpy as np

# Compass bar is at the bottom of the HUD at 1920×1080.
# Spans from roughly SE(135) to SW(225) — 90° of arc across ~748px.
DEFAULT_COMPASS_BBOX = (120, 1016, 940, 1050)

# Measured: 90° over ~748px = 0.120 deg/px
DEFAULT_DEGREES_PER_PIXEL = 0.12

MIN_PHASE_CONFIDENCE = 0.15


class CompassReader:
    """Tracks compass heading via phase correlation between frames.

    Requires periodic `set_absolute_heading()` calls (from map reads) to
    prevent drift. Auto-calibrates degrees_per_pixel from those same calls.
    """

    def __init__(self, bbox: tuple[int, int, int, int] = DEFAULT_COMPASS_BBOX,
                 degrees_per_pixel: float = DEFAULT_DEGREES_PER_PIXEL,
                 **_kwargs):
        self.bbox = bbox
        self.degrees_per_pixel = degrees_per_pixel

        self._prev_gray: np.ndarray | None = None
        self._accumulated_heading: float | None = None

        # For auto-calibration between map reads
        self._accumulated_px_shift: float = 0.0
        self._last_abs_heading: float | None = None
        self._last_abs_time: float | None = None

        self._last_valid_heading: float | None = None

    def read(self, frame: np.ndarray) -> float | None:
        """Extract heading from a live frame via phase correlation.

        Returns heading in degrees [0, 360) or None if not yet anchored.
        """
        left, top, right, bottom = self.bbox
        fh, fw = frame.shape[:2]
        if right > fw or bottom > fh:
            return self._last_valid_heading

        crop = frame[top:bottom, left:right]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

        if self._prev_gray is not None and self._accumulated_heading is not None:
            shift_px = self._phase_shift(self._prev_gray, gray)
            if shift_px is not None:
                # Rightward shift = compass moved right = player turned left = heading decreased
                delta = -shift_px * self.degrees_per_pixel
                self._accumulated_heading = (self._accumulated_heading + delta) % 360
                self._accumulated_px_shift += shift_px
                self._last_valid_heading = self._accumulated_heading

        self._prev_gray = gray.copy()
        return self._last_valid_heading

    def set_absolute_heading(self, heading: float):
        """Anchor the tracker to a known heading (called after each map read).

        Also uses consecutive calls to auto-calibrate degrees_per_pixel.
        """
        now = time.monotonic()

        # Auto-calibrate dpp from the pixel shift accumulated since last anchor
        if (self._last_abs_heading is not None
                and self._last_abs_time is not None
                and abs(self._accumulated_px_shift) > 20):  # need enough movement

            actual_delta = _normalize_angle(heading - self._last_abs_heading)
            pixel_shift = self._accumulated_px_shift

            if abs(pixel_shift) > 1e-3:
                new_dpp = abs(actual_delta / pixel_shift)
                # Sanity check: dpp should be between 0.05 and 2.0
                if 0.05 < new_dpp < 2.0:
                    # Smooth update (don't jump suddenly)
                    self.degrees_per_pixel = 0.7 * self.degrees_per_pixel + 0.3 * new_dpp

        # Reset for next calibration window
        self._accumulated_px_shift = 0.0
        self._last_abs_heading = heading
        self._last_abs_time = now

        # Set heading — discard prev frame to avoid stale shift on resume
        self._accumulated_heading = heading
        self._last_valid_heading = heading
        self._prev_gray = None

    def get_last_heading(self) -> float | None:
        return self._last_valid_heading

    @property
    def has_templates(self) -> bool:
        # Kept for compatibility — always True since no templates needed
        return True

    def _phase_shift(self, prev: np.ndarray, curr: np.ndarray) -> float | None:
        """Compute horizontal pixel shift between two compass crops."""
        if prev.shape != curr.shape:
            return None

        prev_f = np.float32(prev)
        curr_f = np.float32(curr)

        try:
            shift, confidence = cv2.phaseCorrelate(prev_f, curr_f)
        except cv2.error:
            return None

        if confidence < MIN_PHASE_CONFIDENCE:
            return None

        return shift[0]  # horizontal displacement in pixels


def _normalize_angle(angle: float) -> float:
    angle = angle % 360
    if angle > 180:
        angle -= 360
    return angle
