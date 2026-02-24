"""Heading validation and smoothing filter.

Sits between the compass reader and PID controller to reject bad readings
and smooth jitter. Uses rate limiting (reject physically impossible turns)
and exponential smoothing.
"""

import math
import time


def _normalize_angle(angle: float) -> float:
    """Normalize angle to [-180, 180]."""
    angle = angle % 360
    if angle > 180:
        angle -= 360
    return angle


class HeadingFilter:
    """Validates and smooths compass heading readings."""

    def __init__(self, max_rate: float = 90.0, alpha: float = 0.3,
                 max_consecutive_rejects: int = 3):
        """
        Args:
            max_rate: Maximum heading change in degrees/second before rejection.
                      Tanks turn ~45 deg/s; 90 gives margin for fast vehicles.
            alpha: Exponential smoothing factor (0-1). Higher = more responsive,
                   lower = smoother. 0.3 is a good balance.
            max_consecutive_rejects: After this many consecutive rejections,
                                     accept the reading (might be a real fast turn).
        """
        self.max_rate = max_rate
        self.alpha = alpha
        self.max_consecutive_rejects = max_consecutive_rejects

        self._last_heading: float | None = None
        self._last_time: float | None = None
        self._rejected_count = 0

    def update(self, raw_heading: float) -> float | None:
        """Process a raw heading reading, returning the filtered heading.

        Returns None only if no valid heading has ever been established.
        """
        now = time.monotonic()

        if self._last_heading is None:
            self._last_heading = raw_heading
            self._last_time = now
            self._rejected_count = 0
            return raw_heading

        dt = now - self._last_time
        if dt <= 0:
            return self._last_heading

        # Rate check
        delta = _normalize_angle(raw_heading - self._last_heading)
        rate = abs(delta) / dt

        if rate > self.max_rate:
            self._rejected_count += 1
            if self._rejected_count < self.max_consecutive_rejects:
                # Reject this reading, return last good heading
                return self._last_heading
            # Too many rejections — accept (vehicle probably did turn fast)
            self._rejected_count = 0
        else:
            self._rejected_count = 0

        # Exponential smoothing on the angular delta
        smoothed = self._last_heading + self.alpha * delta
        smoothed = smoothed % 360

        self._last_heading = smoothed
        self._last_time = now
        return smoothed

    @property
    def heading(self) -> float | None:
        return self._last_heading

    def reset(self):
        self._last_heading = None
        self._last_time = None
        self._rejected_count = 0
