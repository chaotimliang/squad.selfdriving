import time


class PIDController:
    """PID controller for steering correction based on heading error."""

    def __init__(self, kp: float = 1.0, ki: float = 0.0, kd: float = 0.0,
                 output_min: float = -1.0, output_max: float = 1.0,
                 integral_max: float = 50.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.output_min = output_min
        self.output_max = output_max
        self.integral_max = integral_max

        self._integral = 0.0
        self._prev_error = None
        self._prev_time = None

    def update(self, error: float) -> float:
        """Compute PID output from heading error (degrees, negative=left, positive=right).

        Returns a value in [output_min, output_max] representing steer intensity.
        """
        now = time.monotonic()

        if self._prev_time is None:
            dt = 0.0
        else:
            dt = now - self._prev_time
            if dt <= 0:
                dt = 1e-6

        # Proportional
        p = self.kp * error

        # Integral with anti-windup
        if dt > 0:
            self._integral += error * dt
            self._integral = max(-self.integral_max,
                                 min(self.integral_max, self._integral))
        i = self.ki * self._integral

        # Derivative
        if self._prev_error is not None and dt > 0:
            d = self.kd * (error - self._prev_error) / dt
        else:
            d = 0.0

        self._prev_error = error
        self._prev_time = now

        output = p + i + d
        return max(self.output_min, min(self.output_max, output))

    def reset(self):
        """Reset controller state."""
        self._integral = 0.0
        self._prev_error = None
        self._prev_time = None
