"""Dead reckoner — estimates position between map reads.

Uses heading + assumed speed to project position forward from the last
known map fix. Drifts over time but gets reset every map read (~8s).
"""

import math
import time


class DeadReckoner:
    """Estimates player position from heading and assumed speed."""

    def __init__(self, speed: float = 12.0):
        """
        Args:
            speed: Assumed forward speed in world units per second.
                   ~12 for tanks in Squad at cruising speed.
        """
        self.speed = speed
        self._last_known_pos: tuple[float, float] | None = None
        self._last_fix_time: float | None = None
        self._heading: float | None = None

    def set_known_position(self, pos: tuple[float, float]):
        """Called when map reader provides a new absolute position fix."""
        self._last_known_pos = pos
        self._last_fix_time = time.monotonic()

    def update_heading(self, heading: float):
        """Update current heading (called every tick from compass reader)."""
        self._heading = heading

    def get_estimated_position(self) -> tuple[float, float] | None:
        """Return estimated current position based on dead reckoning.

        World coords: x increases East, y increases South.
        """
        if self._last_known_pos is None:
            return None

        if self._heading is None or self._last_fix_time is None:
            return self._last_known_pos

        dt = time.monotonic() - self._last_fix_time
        if dt <= 0:
            return self._last_known_pos

        heading_rad = math.radians(self._heading)
        # x = East component (sin of compass bearing)
        dx = self.speed * dt * math.sin(heading_rad)
        # y = South component (world y increases South, so positive cos = North movement = negative dy)
        dy = -self.speed * dt * math.cos(heading_rad)

        return (
            self._last_known_pos[0] + dx,
            self._last_known_pos[1] + dy,
        )

    @property
    def has_fix(self) -> bool:
        return self._last_known_pos is not None

    def reset(self):
        self._last_known_pos = None
        self._last_fix_time = None
        self._heading = None
