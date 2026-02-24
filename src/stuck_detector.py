import random
import time


class StuckDetector:
    """Monitors player position to detect when the vehicle is stuck."""

    def __init__(self, threshold_seconds: float = 15.0,
                 min_distance: float = 10.0,
                 max_recovery_attempts: int = 5):
        self.threshold_seconds = threshold_seconds
        self.min_distance = min_distance
        self.max_recovery_attempts = max_recovery_attempts

        self._positions: list[tuple[float, float, float]] = []  # (x, y, timestamp)
        self._stuck = False
        self._recovery_count = 0
        self._last_significant_move_time: float = time.monotonic()

    def update(self, position: tuple[float, float]):
        """Record a new position reading."""
        now = time.monotonic()
        self._positions.append((position[0], position[1], now))

        # Keep only recent readings (last 30 seconds)
        cutoff = now - 30.0
        self._positions = [(x, y, t) for x, y, t in self._positions if t > cutoff]

        # Check if we've moved enough recently
        if len(self._positions) >= 2:
            oldest_in_window = self._positions[0]
            dx = position[0] - oldest_in_window[0]
            dy = position[1] - oldest_in_window[1]
            dist = (dx ** 2 + dy ** 2) ** 0.5

            if dist > self.min_distance:
                self._last_significant_move_time = now
                self._stuck = False
                self._recovery_count = 0

        # Stuck if no significant movement within threshold
        if now - self._last_significant_move_time > self.threshold_seconds:
            self._stuck = True

    def is_stuck(self) -> bool:
        return self._stuck

    def get_recovery_direction(self) -> str:
        """Get which direction to steer during recovery. Alternates and randomizes."""
        if self._recovery_count % 2 == 0:
            direction = "left"
        else:
            direction = "right"

        # After several attempts, randomize
        if self._recovery_count > 2:
            direction = random.choice(["left", "right"])

        return direction

    def get_recovery_duration(self) -> float:
        """Get how long to reverse. Escalates with repeated stuck events."""
        base = 3.0
        escalation = min(self._recovery_count * 1.0, 5.0)
        return base + escalation

    def on_recovery_attempted(self):
        """Call after a recovery maneuver is executed."""
        self._recovery_count += 1
        self._stuck = False
        self._last_significant_move_time = time.monotonic()

    def should_give_up(self) -> bool:
        """Return True if we've exceeded max recovery attempts."""
        return self._recovery_count >= self.max_recovery_attempts

    def reset(self):
        self._positions.clear()
        self._stuck = False
        self._recovery_count = 0
        self._last_significant_move_time = time.monotonic()
