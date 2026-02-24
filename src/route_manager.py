"""Route Manager — Orchestrates road detection, pathfinding, and destination selection.

Coordinates the full pipeline: detect roads, find/set destination,
compute A* path, and produce waypoints for the Navigator.
"""

import numpy as np

from src.destination_selector import DestinationSelector
from src.map_reader import MapReader
from src.pathfinder import Pathfinder
from src.road_detector import RoadDetector, RoadMask


class RouteManager:
    """Manages route computation and recomputation."""

    def __init__(self, road_detector: RoadDetector,
                 pathfinder: Pathfinder,
                 destination_selector: DestinationSelector,
                 map_reader: MapReader,
                 recompute_interval: int = 3,
                 deviation_threshold: float = 150.0,
                 fallback_waypoints: list[dict] | None = None):
        """
        Args:
            road_detector: Extracts road mask from map screenshots.
            pathfinder: A* pathfinder on road grids.
            destination_selector: Detects MAIN base or handles click-to-select.
            map_reader: For coordinate conversions.
            recompute_interval: Recompute route every N map reads.
            deviation_threshold: Force recompute if player is this far from nearest waypoint (world units).
            fallback_waypoints: Static waypoints to use if road detection/pathfinding fails.
        """
        self.road_detector = road_detector
        self.pathfinder = pathfinder
        self.dest_selector = destination_selector
        self.map_reader = map_reader
        self.recompute_interval = recompute_interval
        self.deviation_threshold = deviation_threshold
        self.fallback_waypoints = fallback_waypoints or []

        self.destination_world: tuple[float, float] | None = None
        self.destination_px: tuple[float, float] | None = None
        self._map_read_count = 0
        self._last_road_mask: RoadMask | None = None
        self._last_waypoints: list[dict] | None = None
        self._force_next = False

    def set_destination(self, world_pos: tuple[float, float]):
        """Manually set destination in world coordinates."""
        self.destination_world = world_pos
        pixel = self.map_reader.world_to_pixel(np.array(world_pos))
        self.destination_px = (float(pixel[0]), float(pixel[1]))
        self._force_next = True

    def detect_destination(self, map_frame: np.ndarray) -> bool:
        """Try to auto-detect the MAIN base from a map frame.

        Returns True if a destination was found and set.
        """
        dest = self.dest_selector.detect_main_base(map_frame)
        if dest is not None:
            self.set_destination(dest)
            return True
        return False

    def on_map_read(self, map_frame: np.ndarray,
                    player_pixel: tuple[float, float],
                    player_world: tuple[float, float]) -> list[dict] | None:
        """Called after every map read. Returns new waypoints if route recomputed.

        Args:
            map_frame: The captured map screenshot.
            player_pixel: Player position in screen pixels.
            player_world: Player position in world coordinates.

        Returns:
            New waypoint list if route was recomputed, None otherwise.
        """
        self._map_read_count += 1

        if self.destination_world is None:
            return None

        should_recompute = (
            self._force_next
            or self._map_read_count % self.recompute_interval == 0
            or self._last_waypoints is None
        )

        if not should_recompute:
            return None

        return self._compute_route(map_frame, player_pixel, player_world)

    def force_recompute(self, map_frame: np.ndarray,
                        player_pixel: tuple[float, float],
                        player_world: tuple[float, float]) -> list[dict] | None:
        """Force immediate route recomputation."""
        return self._compute_route(map_frame, player_pixel, player_world)

    def on_stuck_recovery(self):
        """Call after a stuck recovery maneuver — force recompute on next map read."""
        self._force_next = True

    def _compute_route(self, map_frame: np.ndarray,
                       player_pixel: tuple[float, float],
                       player_world: tuple[float, float]) -> list[dict] | None:
        """Run the full road detection + pathfinding pipeline."""
        self._force_next = False

        if self.destination_px is None:
            return None

        # Step 1: Detect roads
        road_mask = self.road_detector.detect(map_frame, player_pixel)
        if road_mask is None or road_mask.grid.sum() == 0:
            print("Road detection failed — using fallback waypoints.")
            self._last_waypoints = self.fallback_waypoints
            return self.fallback_waypoints if self.fallback_waypoints else None

        self._last_road_mask = road_mask

        # Step 2: Find path
        waypoints = self.pathfinder.find_path_world(
            road_mask,
            start_px=player_pixel,
            goal_px=self.destination_px,
            pixel_to_world_fn=self.map_reader.pixel_to_world,
        )

        if waypoints is None:
            # Try again with extra dilation
            print("No path found — retrying with wider roads...")
            wider_detector = RoadDetector(
                hsv_ranges=[{"low": r["low"].tolist(), "high": r["high"].tolist(), "label": r["label"]}
                            for r in self.road_detector.hsv_ranges],
                road_mask_file=None,  # drawn mask already loaded in original detector
                grid_cell_size=self.road_detector.grid_cell_size,
                road_threshold=self.road_detector.road_threshold,
                dilation_iterations=self.road_detector.dilation_iterations + 2,
                map_origin_px=self.road_detector.map_origin_px,
                map_end_px=self.road_detector.map_end_px,
            )
            # Copy the drawn mask to the wider detector so it's used with extra dilation
            wider_detector._drawn_mask = self.road_detector._drawn_mask
            wider_mask = wider_detector.detect(map_frame, player_pixel)
            if wider_mask is not None:
                waypoints = self.pathfinder.find_path_world(
                    wider_mask,
                    start_px=player_pixel,
                    goal_px=self.destination_px,
                    pixel_to_world_fn=self.map_reader.pixel_to_world,
                )

        if waypoints is None:
            print("Pathfinding failed — using fallback waypoints.")
            self._last_waypoints = self.fallback_waypoints
            return self.fallback_waypoints if self.fallback_waypoints else None

        # Stability check: only update if route changed significantly
        if self._last_waypoints and not self._route_changed_significantly(waypoints):
            return None

        self._last_waypoints = waypoints
        print(f"Route computed: {len(waypoints)} waypoints.")
        return waypoints

    def _route_changed_significantly(self, new_waypoints: list[dict],
                                     threshold: float = 100.0) -> bool:
        """Check if the new route differs enough from the current one to warrant updating."""
        if not self._last_waypoints:
            return True

        if abs(len(new_waypoints) - len(self._last_waypoints)) > 3:
            return True

        # Compare total path deviation at sampled points
        old_positions = [(wp["pos"][0], wp["pos"][1]) for wp in self._last_waypoints]
        new_positions = [(wp["pos"][0], wp["pos"][1]) for wp in new_waypoints]

        # Sample a few points from the new path and check distance to old path
        sample_count = min(5, len(new_positions))
        step = max(1, len(new_positions) // sample_count)
        total_deviation = 0.0

        for i in range(0, len(new_positions), step):
            np_pos = new_positions[i]
            min_dist = float("inf")
            for op_pos in old_positions:
                d = ((np_pos[0] - op_pos[0]) ** 2 + (np_pos[1] - op_pos[1]) ** 2) ** 0.5
                min_dist = min(min_dist, d)
            total_deviation += min_dist

        avg_deviation = total_deviation / max(sample_count, 1)
        return avg_deviation > threshold

    def reset(self):
        """Reset all route state."""
        self.destination_world = None
        self.destination_px = None
        self._map_read_count = 0
        self._last_road_mask = None
        self._last_waypoints = None
        self._force_next = False
