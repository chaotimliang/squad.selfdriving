"""Road Detector — Extracts a drivable road mask from Squad map screenshots.

Applies HSV color filtering to detect paved, dirt, and track roads,
then downsamples to a binary grid for pathfinding.
"""

import os
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class RoadMask:
    """Binary grid representing drivable road cells, plus coordinate conversion."""

    grid: np.ndarray  # 2D uint8 array, 1=road 0=off-road
    grid_cell_size: int  # pixels per grid cell
    crop_origin_px: tuple[int, int]  # top-left of cropped map region in screen coords
    crop_width: int  # width of cropped map in pixels
    crop_height: int  # height of cropped map in pixels

    @property
    def rows(self) -> int:
        return self.grid.shape[0]

    @property
    def cols(self) -> int:
        return self.grid.shape[1]

    def pixel_to_grid(self, px: float, py: float) -> tuple[int, int]:
        """Convert screen pixel coords to grid cell (row, col)."""
        local_x = px - self.crop_origin_px[0]
        local_y = py - self.crop_origin_px[1]
        col = int(local_x / self.grid_cell_size)
        row = int(local_y / self.grid_cell_size)
        col = max(0, min(col, self.cols - 1))
        row = max(0, min(row, self.rows - 1))
        return row, col

    def grid_to_pixel(self, row: int, col: int) -> tuple[float, float]:
        """Convert grid cell (row, col) to screen pixel coords (center of cell)."""
        px = self.crop_origin_px[0] + (col + 0.5) * self.grid_cell_size
        py = self.crop_origin_px[1] + (row + 0.5) * self.grid_cell_size
        return px, py

    def is_road(self, row: int, col: int) -> bool:
        if 0 <= row < self.rows and 0 <= col < self.cols:
            return self.grid[row, col] == 1
        return False


class RoadDetector:
    """Detects drivable roads from a Squad map screenshot.

    Supports two modes:
      1. **Drawn mask** — a pre-drawn road mask image (from road_drawer tool).
      2. **HSV ranges** — automatic color filtering (from road_calibrator tool).

    Drawn masks take priority when both are available.
    """

    def __init__(self, hsv_ranges: list[dict] | None = None,
                 road_mask_file: str | None = None,
                 grid_cell_size: int = 4,
                 road_threshold: float = 0.25,
                 dilation_iterations: int = 1,
                 map_origin_px: tuple[int, int] = (100, 100),
                 map_end_px: tuple[int, int] = (1820, 980)):
        """
        Args:
            hsv_ranges: List of dicts with "low"/"high" HSV arrays (optional).
            road_mask_file: Path to a pre-drawn road mask PNG (optional, takes priority).
            grid_cell_size: Pixels per grid cell for downsampling.
            road_threshold: Fraction of pixels in a cell that must be road to mark it drivable.
            dilation_iterations: How many times to dilate the road mask (widens narrow roads).
            map_origin_px: Top-left pixel of the map grid area on screen.
            map_end_px: Bottom-right pixel of the map grid area on screen.
        """
        self.hsv_ranges = []
        for r in (hsv_ranges or []):
            self.hsv_ranges.append({
                "low": np.array(r["low"], dtype=np.uint8),
                "high": np.array(r["high"], dtype=np.uint8),
                "label": r.get("label", "road"),
            })

        # Load pre-drawn mask if provided
        self._drawn_mask: np.ndarray | None = None
        if road_mask_file and os.path.exists(road_mask_file):
            self._drawn_mask = cv2.imread(road_mask_file, cv2.IMREAD_GRAYSCALE)
            if self._drawn_mask is not None:
                print(f"[RoadDetector] Loaded drawn road mask: {road_mask_file}")

        self.grid_cell_size = grid_cell_size
        self.road_threshold = road_threshold
        self.dilation_iterations = dilation_iterations
        self.map_origin_px = map_origin_px
        self.map_end_px = map_end_px

    @property
    def has_source(self) -> bool:
        """True if either a drawn mask or HSV ranges are configured."""
        return self._drawn_mask is not None or len(self.hsv_ranges) > 0

    def detect(self, map_frame: np.ndarray,
               player_pixel: tuple[float, float] | None = None) -> RoadMask | None:
        """Extract a road mask from a full-screen map screenshot.

        Args:
            map_frame: Full screen BGR image (1920x1080).
            player_pixel: Player icon position in screen pixels (to exclude from mask).

        Returns:
            RoadMask with the binary drivable grid, or None if no source configured.
        """
        if not self.has_source:
            return None

        # Crop dimensions
        ox, oy = self.map_origin_px
        ex, ey = self.map_end_px
        crop_h = ey - oy
        crop_w = ex - ox

        if self._drawn_mask is not None:
            # Use the pre-drawn mask (resize to match crop if needed)
            mask = self._drawn_mask
            if mask.shape[:2] != (crop_h, crop_w):
                mask = cv2.resize(mask, (crop_w, crop_h), interpolation=cv2.INTER_NEAREST)
            # Threshold to binary (in case of JPEG artifacts)
            _, combined = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        else:
            # HSV-based detection
            crop = map_frame[oy:ey, ox:ex]
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

            combined = np.zeros((crop_h, crop_w), dtype=np.uint8)
            for r in self.hsv_ranges:
                m = cv2.inRange(hsv, r["low"], r["high"])
                combined = cv2.bitwise_or(combined, m)

            # Morphological cleanup (only for HSV mode — drawn masks are already clean)
            kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel_close)
            combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel_open)

        # Exclude player icon region
        if player_pixel is not None:
            local_x = int(player_pixel[0] - ox)
            local_y = int(player_pixel[1] - oy)
            if 0 <= local_x < crop_w and 0 <= local_y < crop_h:
                cv2.circle(combined, (local_x, local_y), 40, 0, -1)

        # Optional dilation to widen narrow roads
        if self.dilation_iterations > 0:
            kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            combined = cv2.dilate(combined, kernel_dilate,
                                  iterations=self.dilation_iterations)

        # Downsample to grid
        grid = self._downsample(combined, crop_h, crop_w)

        return RoadMask(
            grid=grid,
            grid_cell_size=self.grid_cell_size,
            crop_origin_px=(ox, oy),
            crop_width=crop_w,
            crop_height=crop_h,
        )

    def _downsample(self, mask: np.ndarray, height: int, width: int) -> np.ndarray:
        """Downsample a binary mask to a coarser grid.

        Each grid cell is marked as road if the fraction of road pixels
        in the corresponding block exceeds road_threshold.
        """
        cs = self.grid_cell_size
        grid_rows = height // cs
        grid_cols = width // cs

        # Trim mask to exact multiple of cell size
        trimmed = mask[:grid_rows * cs, :grid_cols * cs]

        # Reshape into blocks and compute mean per block
        blocks = trimmed.reshape(grid_rows, cs, grid_cols, cs)
        # mask values are 0 or 255, normalize to 0-1
        block_means = blocks.mean(axis=(1, 3)) / 255.0

        # Threshold
        grid = (block_means >= self.road_threshold).astype(np.uint8)
        return grid
