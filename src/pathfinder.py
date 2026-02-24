"""Pathfinder — A* grid pathfinding with path simplification.

Finds the shortest path along drivable road cells and simplifies
it into a compact list of waypoints using Ramer-Douglas-Peucker.
"""

import heapq
import math
from collections import deque

import numpy as np

from src.road_detector import RoadMask


# 8-directional movement: (drow, dcol, cost)
_DIRECTIONS = [
    (-1, 0, 1.0),    # N
    (1, 0, 1.0),     # S
    (0, -1, 1.0),    # W
    (0, 1, 1.0),     # E
    (-1, -1, 1.414), # NW
    (-1, 1, 1.414),  # NE
    (1, -1, 1.414),  # SW
    (1, 1, 1.414),   # SE
]


class Pathfinder:
    """A* pathfinder on a RoadMask grid with path simplification."""

    def __init__(self, max_expansions: int = 200_000,
                 simplify_epsilon: float = 20.0,
                 off_road_search_radius: int = 20):
        """
        Args:
            max_expansions: Max A* node expansions before giving up.
            simplify_epsilon: RDP simplification tolerance in pixels.
            off_road_search_radius: BFS radius to find nearest road cell if start/goal is off-road.
        """
        self.max_expansions = max_expansions
        self.simplify_epsilon = simplify_epsilon
        self.off_road_search_radius = off_road_search_radius

    def find_path(self, road_mask: RoadMask,
                  start_px: tuple[float, float],
                  goal_px: tuple[float, float]) -> list[tuple[float, float]] | None:
        """Find a path from start to goal along roads.

        Args:
            road_mask: The binary road grid.
            start_px: Start position in screen pixel coords (x, y).
            goal_px: Goal position in screen pixel coords (x, y).

        Returns:
            List of screen pixel coordinates along the path (simplified),
            or None if no path found.
        """
        start_cell = road_mask.pixel_to_grid(start_px[0], start_px[1])
        goal_cell = road_mask.pixel_to_grid(goal_px[0], goal_px[1])

        # If start or goal is off-road, snap to nearest road cell
        if not road_mask.is_road(*start_cell):
            snapped = self._find_nearest_road(road_mask, start_cell)
            if snapped is None:
                return None
            start_cell = snapped

        if not road_mask.is_road(*goal_cell):
            snapped = self._find_nearest_road(road_mask, goal_cell)
            if snapped is None:
                return None
            goal_cell = snapped

        # Run A*
        grid_path = self._astar(road_mask, start_cell, goal_cell)
        if grid_path is None:
            return None

        # Convert grid path to pixel coordinates
        pixel_path = [road_mask.grid_to_pixel(r, c) for r, c in grid_path]

        # Simplify
        simplified = self.simplify_path(pixel_path, self.simplify_epsilon)

        # Ensure start and goal pixels are included
        if simplified and simplified[0] != pixel_path[0]:
            simplified.insert(0, pixel_path[0])
        if simplified and simplified[-1] != pixel_path[-1]:
            simplified.append(pixel_path[-1])

        return simplified

    def find_path_world(self, road_mask: RoadMask,
                        start_px: tuple[float, float],
                        goal_px: tuple[float, float],
                        pixel_to_world_fn) -> list[dict] | None:
        """Find path and convert to world-coordinate waypoints.

        Args:
            road_mask: The binary road grid.
            start_px: Start in screen pixels.
            goal_px: Goal in screen pixels.
            pixel_to_world_fn: Callable that converts pixel (x,y) to world (x,y).

        Returns:
            List of waypoint dicts compatible with Navigator, or None.
        """
        pixel_path = self.find_path(road_mask, start_px, goal_px)
        if pixel_path is None:
            return None

        waypoints = []
        for i, (px, py) in enumerate(pixel_path):
            world = pixel_to_world_fn(np.array([px, py]))
            waypoints.append({
                "id": i + 1,
                "pos": [round(float(world[0]), 1), round(float(world[1]), 1)],
                "label": f"Road wp {i + 1}",
            })

        return waypoints

    def _astar(self, road_mask: RoadMask,
               start: tuple[int, int],
               goal: tuple[int, int]) -> list[tuple[int, int]] | None:
        """A* search on the road grid. Returns list of (row, col) or None."""
        rows, cols = road_mask.rows, road_mask.cols

        # Heuristic: Euclidean distance
        def h(r, c):
            return math.hypot(r - goal[0], c - goal[1])

        open_set = []  # (f_score, counter, row, col)
        counter = 0
        heapq.heappush(open_set, (h(*start), counter, start[0], start[1]))
        counter += 1

        g_score = {start: 0.0}
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        closed = set()
        expansions = 0

        while open_set:
            if expansions >= self.max_expansions:
                return None

            _, _, cr, cc = heapq.heappop(open_set)
            current = (cr, cc)

            if current == goal:
                return self._reconstruct_path(came_from, current)

            if current in closed:
                continue
            closed.add(current)
            expansions += 1

            current_g = g_score[current]

            for dr, dc, cost in _DIRECTIONS:
                nr, nc = cr + dr, cc + dc
                neighbor = (nr, nc)

                if not (0 <= nr < rows and 0 <= nc < cols):
                    continue
                if neighbor in closed:
                    continue
                if not road_mask.is_road(nr, nc):
                    continue

                tentative_g = current_g + cost
                if tentative_g < g_score.get(neighbor, float("inf")):
                    g_score[neighbor] = tentative_g
                    came_from[neighbor] = current
                    f = tentative_g + h(nr, nc)
                    heapq.heappush(open_set, (f, counter, nr, nc))
                    counter += 1

        return None  # No path found

    @staticmethod
    def _reconstruct_path(came_from: dict, current: tuple[int, int]) -> list[tuple[int, int]]:
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        path.reverse()
        return path

    def _find_nearest_road(self, road_mask: RoadMask,
                           cell: tuple[int, int]) -> tuple[int, int] | None:
        """BFS outward from cell to find the nearest road cell."""
        rows, cols = road_mask.rows, road_mask.cols
        visited = {cell}
        queue = deque([(cell, 0)])

        while queue:
            (r, c), dist = queue.popleft()
            if dist > self.off_road_search_radius:
                break
            if road_mask.is_road(r, c):
                return (r, c)

            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in visited:
                        visited.add((nr, nc))
                        queue.append(((nr, nc), dist + 1))

        return None

    @staticmethod
    def simplify_path(path: list[tuple[float, float]],
                      epsilon: float) -> list[tuple[float, float]]:
        """Ramer-Douglas-Peucker path simplification."""
        if len(path) <= 2:
            return list(path)

        # Find the point farthest from the line between first and last
        start = path[0]
        end = path[-1]
        max_dist = 0.0
        max_idx = 0

        for i in range(1, len(path) - 1):
            d = _point_line_distance(path[i], start, end)
            if d > max_dist:
                max_dist = d
                max_idx = i

        if max_dist > epsilon:
            left = Pathfinder.simplify_path(path[:max_idx + 1], epsilon)
            right = Pathfinder.simplify_path(path[max_idx:], epsilon)
            return left[:-1] + right
        else:
            return [start, end]


def _point_line_distance(point: tuple[float, float],
                         line_start: tuple[float, float],
                         line_end: tuple[float, float]) -> float:
    """Perpendicular distance from a point to a line segment."""
    dx = line_end[0] - line_start[0]
    dy = line_end[1] - line_start[1]
    line_len_sq = dx * dx + dy * dy

    if line_len_sq == 0:
        return math.hypot(point[0] - line_start[0], point[1] - line_start[1])

    t = ((point[0] - line_start[0]) * dx + (point[1] - line_start[1]) * dy) / line_len_sq
    t = max(0.0, min(1.0, t))

    proj_x = line_start[0] + t * dx
    proj_y = line_start[1] + t * dy

    return math.hypot(point[0] - proj_x, point[1] - proj_y)
