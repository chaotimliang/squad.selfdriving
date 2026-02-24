"""Navigator — pure pursuit path tracking with look-ahead.

Instead of aiming at the next waypoint, projects the vehicle's position onto
the path and aims at a look-ahead point further along. This produces smooth
curves and prevents corner-cutting.
"""

import json
import math


def normalize_angle(angle: float) -> float:
    """Normalize an angle to [-180, 180]."""
    angle = angle % 360
    if angle > 180:
        angle -= 360
    return angle


def bearing_to(from_pos: tuple[float, float],
               to_pos: tuple[float, float]) -> float:
    """Calculate compass bearing from one position to another.

    Returns degrees 0-360 where 0=North, 90=East, 180=South, 270=West.
    World coords: x increases East, y increases South (derived from pixel space).
    """
    dx = to_pos[0] - from_pos[0]
    dy = -(to_pos[1] - from_pos[1])  # negate: world y increases South, but North is -y
    angle_rad = math.atan2(dx, dy)
    return math.degrees(angle_rad) % 360


def distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _project_point_on_segment(p: tuple[float, float],
                               a: tuple[float, float],
                               b: tuple[float, float]) -> tuple[tuple[float, float], float]:
    """Project point p onto line segment a-b.

    Returns (closest_point_on_segment, distance_from_p_to_closest).
    """
    ax, ay = a
    bx, by = b
    px, py = p

    abx = bx - ax
    aby = by - ay
    ab_len_sq = abx * abx + aby * aby

    if ab_len_sq < 1e-10:
        # Degenerate segment (a == b)
        return a, distance(p, a)

    # Parameter t: projection of p onto line through a-b, clamped to [0,1]
    t = ((px - ax) * abx + (py - ay) * aby) / ab_len_sq
    t = max(0.0, min(1.0, t))

    proj = (ax + t * abx, ay + t * aby)
    dist = distance(p, proj)
    return proj, dist


class Navigator:
    """Pure pursuit path tracker with waypoint management."""

    def __init__(self, waypoints: list[dict] | None = None,
                 reach_radius: float = 50.0,
                 look_ahead_distance: float = 80.0):
        self.waypoints: list[dict] = waypoints or []
        self.reach_radius = reach_radius
        self.look_ahead_distance = look_ahead_distance

        self._path_points: list[tuple[float, float]] = []
        self._closest_segment_idx = 0
        self.position: tuple[float, float] | None = None
        self.arrived = False

    @classmethod
    def empty(cls, reach_radius: float = 50.0,
              look_ahead_distance: float = 80.0) -> "Navigator":
        return cls(waypoints=[], reach_radius=reach_radius,
                   look_ahead_distance=look_ahead_distance)

    @classmethod
    def from_map_file(cls, path: str, reach_radius: float = 50.0) -> "Navigator":
        with open(path, "r") as f:
            data = json.load(f)
        waypoints = data.get("waypoints", [])
        return cls(waypoints=waypoints, reach_radius=reach_radius)

    def set_waypoints(self, waypoints: list[dict]):
        """Replace waypoints with a new set."""
        self.waypoints = waypoints
        self._path_points = [(wp["pos"][0], wp["pos"][1]) for wp in waypoints]
        self._closest_segment_idx = 0
        self.arrived = False

    def update_position(self, position: tuple[float, float]):
        """Update the current player position."""
        self.position = position

        if not self._path_points:
            return

        # Check arrival at final point
        if distance(position, self._path_points[-1]) < self.reach_radius:
            self.arrived = True

    def get_steering(self, position: tuple[float, float],
                     heading_deg: float) -> tuple[float | None, float | None, float]:
        """Pure pursuit + cross-track error for Stanley controller.

        Returns (desired_bearing, distance_to_lookahead, cross_track_error).
        cross_track_error is signed meters: positive = steer right to return to path,
        negative = steer left. Returns (None, None, 0.0) if no path.
        """
        self.position = position

        if len(self._path_points) < 2:
            if self._path_points:
                b = bearing_to(position, self._path_points[0])
                d = distance(position, self._path_points[0])
                return b, d, 0.0
            return None, None, 0.0

        # Step 1: Find closest point on path + signed cross-track error
        closest_idx, closest_point, closest_dist, cross_track = self._find_closest_on_path(position)
        self._closest_segment_idx = closest_idx

        # Step 2: Walk forward along path by look_ahead_distance
        lookahead = self._find_lookahead_point(closest_idx, closest_point)

        # Step 3: Check arrival
        if distance(position, self._path_points[-1]) < self.reach_radius:
            self.arrived = True

        if lookahead is None:
            lookahead = self._path_points[-1]

        desired_bearing = bearing_to(position, lookahead)
        la_dist = distance(position, lookahead)
        return desired_bearing, la_dist, cross_track

    def get_heading_error(self, current_heading: float) -> float | None:
        """Calculate heading error using pure pursuit.

        Returns degrees in [-180, 180]. Positive = turn right, negative = turn left.
        """
        if self.position is None:
            return None

        desired, _, _ = self.get_steering(self.position, current_heading)
        if desired is None:
            return None
        return normalize_angle(desired - current_heading)

    def get_desired_bearing(self) -> float | None:
        """Get bearing to look-ahead point (or next waypoint if no path)."""
        if self.position is None or not self._path_points:
            return None

        desired, _, _ = self.get_steering(self.position, 0)
        return desired

    def get_distance_to_waypoint(self) -> float | None:
        """Distance to the look-ahead point or nearest path point."""
        if self.position is None or not self._path_points:
            return None
        _, la_dist, _ = self.get_steering(self.position, 0)
        return la_dist

    def get_distance_to_base(self) -> float | None:
        """Distance to the final waypoint (base)."""
        if self.position is None or not self._path_points:
            return None
        return distance(self.position, self._path_points[-1])

    def get_current_waypoint_label(self) -> str:
        """Label indicating progress along path."""
        if not self.waypoints:
            return "No waypoints"
        if self.arrived:
            return "ARRIVED"
        # Show which segment we're on
        idx = min(self._closest_segment_idx, len(self.waypoints) - 1)
        total = len(self.waypoints)
        return f"seg {idx + 1}/{total}"

    def find_nearest_waypoint(self):
        """For compatibility — finds closest segment on path."""
        if not self._path_points or self.position is None:
            return
        closest_idx, _, _, _ = self._find_closest_on_path(self.position)
        self._closest_segment_idx = closest_idx

    def _find_closest_on_path(self, pos: tuple[float, float]
                               ) -> tuple[int, tuple[float, float], float, float]:
        """Find the closest point on the polyline path to pos.

        Returns (segment_idx, closest_point, distance, cross_track_error).

        cross_track_error is signed meters:
          positive = vehicle is to the RIGHT of path direction → steer right to correct
          negative = vehicle is to the LEFT of path direction → steer left to correct

        Uses 2D cross product of segment direction and vehicle-offset vector.
        World coords have y increasing South, so the sign convention matches
        compass bearing (East = positive heading = right turn).
        """
        min_dist = float("inf")
        best_idx = 0
        best_point = self._path_points[0]
        best_cross = 0.0

        start = max(0, self._closest_segment_idx - 2)

        for i in range(start, len(self._path_points) - 1):
            a = self._path_points[i]
            b = self._path_points[i + 1]
            proj, dist = _project_point_on_segment(pos, a, b)
            if dist < min_dist:
                min_dist = dist
                best_idx = i
                best_point = proj

                # Signed cross-track via 2D cross product
                seg_x = b[0] - a[0]
                seg_y = b[1] - a[1]
                seg_len = math.hypot(seg_x, seg_y)
                if seg_len > 1e-6:
                    # Vector from projection point to vehicle
                    to_veh_x = pos[0] - proj[0]
                    to_veh_y = pos[1] - proj[1]
                    # Cross product: seg × to_veh
                    # In screen/world coords (y-south):
                    # positive cross = vehicle is to the right of the segment direction
                    cross = (seg_x * to_veh_y - seg_y * to_veh_x) / seg_len
                    best_cross = cross  # positive = right of path = steer right to stay

        return best_idx, best_point, min_dist, best_cross

    def _find_lookahead_point(self, start_idx: int,
                               start_point: tuple[float, float]) -> tuple[float, float] | None:
        """Walk along path from start_point by look_ahead_distance meters."""
        remaining = self.look_ahead_distance
        current = start_point

        for i in range(start_idx, len(self._path_points) - 1):
            next_pt = self._path_points[i + 1]
            seg_dist = distance(current, next_pt)

            if seg_dist >= remaining:
                # Interpolate along this segment
                t = remaining / seg_dist
                lx = current[0] + t * (next_pt[0] - current[0])
                ly = current[1] + t * (next_pt[1] - current[1])
                return (lx, ly)

            remaining -= seg_dist
            current = next_pt

        return None  # Past end of path

    def reset(self):
        """Reset navigation state."""
        self._closest_segment_idx = 0
        self.arrived = False
        self.position = None
