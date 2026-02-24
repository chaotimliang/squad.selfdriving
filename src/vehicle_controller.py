"""Vehicle controller — translates PID steering output into game key presses.

Uses non-blocking continuous key hold: steering keys stay pressed as long as
the error persists, only toggling on state changes. No sleep calls — the main
loop handles tick timing.
"""

import json
import time

import pydirectinput

pydirectinput.PAUSE = 0.0


class VehicleController:
    """Translates PID steering output into game key presses."""

    def __init__(self, config: dict | None = None):
        cfg = config or {}
        self.forward_key = cfg.get("forward_key", "w")
        self.reverse_key = cfg.get("reverse_key", "s")
        self.left_key = cfg.get("left_key", "a")
        self.right_key = cfg.get("right_key", "d")
        self.boost_key = cfg.get("boost_key", "lshift")

        self.steer_deadzone = cfg.get("steer_deadzone", 0.05)

        self._steering_state = "center"  # "left", "right", "center"
        self._forward_held = False
        self._boost_held = False
        self._recovering = False

    @classmethod
    def from_config_file(cls, path: str) -> "VehicleController":
        with open(path, "r") as f:
            config = json.load(f)
        return cls(config)

    def drive(self, steer: float, boost: bool = False):
        """Update steering state based on PID output. Non-blocking.

        Args:
            steer: PID output in [-1, 1]. Negative=left, positive=right.
            boost: Whether to hold the boost key.
        """
        # Ensure forward is held
        if not self._forward_held:
            pydirectinput.keyDown(self.forward_key)
            self._forward_held = True

        # Determine desired steering state
        if steer > self.steer_deadzone:
            desired = "right"
        elif steer < -self.steer_deadzone:
            desired = "left"
        else:
            desired = "center"

        # Only change keys when state changes
        if desired != self._steering_state:
            # Release old steering key
            if self._steering_state == "left":
                pydirectinput.keyUp(self.left_key)
            elif self._steering_state == "right":
                pydirectinput.keyUp(self.right_key)

            # Press new steering key
            if desired == "left":
                pydirectinput.keyDown(self.left_key)
            elif desired == "right":
                pydirectinput.keyDown(self.right_key)

            self._steering_state = desired

        # Boost
        if boost and not self._boost_held:
            pydirectinput.keyDown(self.boost_key)
            self._boost_held = True
        elif not boost and self._boost_held:
            pydirectinput.keyUp(self.boost_key)
            self._boost_held = False

    def recover(self, duration: float = 3.0, steer_direction: str = "left"):
        """Execute a recovery maneuver: reverse + steer. Blocking."""
        self._recovering = True
        self.stop()
        time.sleep(0.2)

        steer_key = self.left_key if steer_direction == "left" else self.right_key
        pydirectinput.keyDown(self.reverse_key)
        pydirectinput.keyDown(steer_key)
        time.sleep(duration)
        pydirectinput.keyUp(steer_key)
        pydirectinput.keyUp(self.reverse_key)

        time.sleep(0.3)
        self._recovering = False

    def stop(self):
        """Release all keys immediately."""
        for key in [self.forward_key, self.reverse_key, self.left_key,
                    self.right_key, self.boost_key]:
            try:
                pydirectinput.keyUp(key)
            except Exception:
                pass
        self._steering_state = "center"
        self._forward_held = False
        self._boost_held = False

    @property
    def is_recovering(self) -> bool:
        return self._recovering
