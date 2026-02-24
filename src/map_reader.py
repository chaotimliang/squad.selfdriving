import math
import time

import cv2
import numpy as np
import pydirectinput


def _focus_game_window(title: str = "SquadGame") -> bool:
    """Bring the game window to the foreground so key presses reach it.

    Returns True if the window was found and focused, False otherwise.
    """
    try:
        import win32con
        import win32gui
        hwnd = win32gui.FindWindow(None, title)
        if hwnd:
            win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
            win32gui.SetForegroundWindow(hwnd)
            time.sleep(0.2)
            return True
    except Exception:
        pass
    return False


def detect_map_bounds(
    frame: np.ndarray,
    approx_origin: tuple,
    approx_end: tuple,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Detect the exact pixel bounds of the Squad M map by scanning for the dark UI frame.

    Squad's M map is surrounded by a dark (~0-30 brightness) border.  Scanning
    inward/outward from the approximate stored bounds finds the exact edge where
    map content (terrain) begins, giving pixel-perfect bounds independent of
    map texture.  Works on all maps including low-texture ones like Jensen's Range.

    Args:
        frame: Full-screen BGR screenshot captured with the M map open.
        approx_origin: Approximate (x, y) of the map top-left corner.
        approx_end: Approximate (x, y) of the map bottom-right corner.

    Returns:
        ((left, top), (right, bottom)) in screen pixels.
        Falls back to approx values if the dark frame edge is not found.
    """
    ax, ay = int(approx_origin[0]), int(approx_origin[1])
    ex, ey = int(approx_end[0]), int(approx_end[1])
    fh, fw = frame.shape[:2]
    ax = max(0, min(ax, fw)); ex = max(0, min(ex, fw))
    ay = max(0, min(ay, fh)); ey = max(0, min(ey, fh))

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # --- Dark border scan ---
    mid_y = (ay + ey) // 2
    mid_x = (ax + ex) // 2

    DARK = 30
    MARGIN = 120

    left = ax
    for x in range(ax, max(0, ax - MARGIN), -1):
        if gray[mid_y, x] < DARK:
            left = x + 1
            break

    right = ex
    for x in range(ex, min(fw - 1, ex + MARGIN)):
        if gray[mid_y, x] < DARK:
            right = x - 1
            break

    top = ay
    for y in range(ay, max(0, ay - MARGIN), -1):
        if gray[y, mid_x] < DARK:
            top = y + 1
            break

    bottom = ey
    for y in range(ey, min(fh - 1, ey + MARGIN)):
        if gray[y, mid_x] < DARK:
            bottom = y - 1
            break

    return (left, top), (right, bottom)


# Calibration: pixel coordinates of two known map corners at 1080p
# These need to be set during calibration on Jensen's Range.
# map_origin_px = pixel coords of the top-left map grid corner
# map_end_px = pixel coords of the bottom-right map grid corner
# map_origin_world = corresponding world/grid coordinates
# map_end_world = corresponding world/grid coordinates
DEFAULT_CALIBRATION = {
    "map_origin_px": (100, 100),
    "map_end_px": (1820, 980),
    "map_origin_world": (0, 0),
    "map_end_world": (4000, 4000),
}

# HSV range for the player icon (yellow vehicle icon on Squad map)
# Yellow in OpenCV HSV: H ~20-35, high S and V
PLAYER_ICON_HSV_LOW = np.array([20, 120, 150])
PLAYER_ICON_HSV_HIGH = np.array([35, 255, 255])

# Contour area bounds (in pixels) for the player icon
MIN_ICON_AREA = 80   # cone+icon together need some size to be distinguishable
MAX_ICON_AREA = 8000


class MapReader:
    """Opens the in-game map, detects player position and heading."""

    def __init__(self, calibration: dict | None = None,
                 map_key: str = "m",
                 map_open_delay: float = 0.4,
                 map_close_delay: float = 0.2):
        cal = calibration or DEFAULT_CALIBRATION
        self.map_origin_px = np.array(cal["map_origin_px"], dtype=float)
        self.map_end_px = np.array(cal["map_end_px"], dtype=float)
        self.map_origin_world = np.array(cal["map_origin_world"], dtype=float)
        self.map_end_world = np.array(cal["map_end_world"], dtype=float)

        self.map_key = map_key
        self.map_open_delay = map_open_delay
        self.map_close_delay = map_close_delay

        self.last_position: tuple[float, float] | None = None
        self.last_heading: float | None = None
        self.last_read_time: float = 0
        self.last_frame: np.ndarray | None = None
        self.last_pixel_pos: tuple[float, float] | None = None

    def open_map_and_read(self, capture_func) -> tuple[tuple[float, float] | None, float | None]:
        """Open the map, capture a screenshot, detect position/heading, close map.

        Args:
            capture_func: Callable that returns a BGR numpy array (full screen).

        Returns:
            (position, heading) where position is (x, y) in screen pixel coords
            and heading is degrees 0-360, or (None, None) on failure.
        """
        # Ensure the game window has focus so the key press reaches it.
        # This matters when the road drawer (Tkinter) was just closed and
        # the game window may not be the active window.
        _focus_game_window()

        # Open map
        pydirectinput.press(self.map_key)
        time.sleep(self.map_open_delay)

        # Capture the map screen
        frame = capture_func()

        # Close map immediately to minimize disruption
        pydirectinput.press(self.map_key)
        time.sleep(self.map_close_delay)

        if frame is None:
            self.last_frame = None
            return None, None

        self.last_frame = frame
        self.last_read_time = time.monotonic()
        return self._detect(frame)

    def read_from_frame(self, frame: np.ndarray,
                        center_screen: tuple[int, int] | None = None,
                        radius_px: int | None = None,
                        ) -> tuple[tuple[float, float] | None, float | None]:
        """Detect position and heading from an already-captured map screenshot.

        Args:
            center_screen: If provided, only consider blobs within radius_px of this
                           screen coordinate (use after right-click centering).
            radius_px: Search radius in screen pixels. Default: 15% of map width.
        """
        self.last_read_time = time.monotonic()
        return self._detect(frame, center_screen=center_screen, radius_px=radius_px)

    def _detect(self, frame: np.ndarray,
                center_screen: tuple[int, int] | None = None,
                radius_px: int | None = None,
                ) -> tuple[tuple[float, float] | None, float | None]:
        """Detect the player icon position and facing direction.

        The Squad vehicle icon is a yellow square with a visibility cone
        extending in the facing direction. We detect the yellow parts,
        then find the compact icon (position) and cone tip (heading).
        """
        # Restrict detection to the M map region so we don't pick up yellow
        # HUD elements (compass markers, objective icons, etc.) elsewhere.
        ox = int(self.map_origin_px[0])
        oy = int(self.map_origin_px[1])
        ex = int(self.map_end_px[0])
        ey = int(self.map_end_px[1])
        fh, fw = frame.shape[:2]
        ox = max(0, min(ox, fw))
        oy = max(0, min(oy, fh))
        ex = max(0, min(ex, fw))
        ey = max(0, min(ey, fh))
        roi = frame[oy:ey, ox:ex]

        # Convert to HSV for color-based detection
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        # Mask for the yellow player icon
        mask = cv2.inRange(hsv, PLAYER_ICON_HSV_LOW, PLAYER_ICON_HSV_HIGH)

        # Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            self._save_debug(roi, mask, [])
            return None, None

        # Filter contours by area
        candidates = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if MIN_ICON_AREA <= area <= MAX_ICON_AREA:
                candidates.append((cnt, area))

        if not candidates:
            # Save all raw contours (grey, unfiltered) so we can see what was found
            raw = [(cnt, cv2.contourArea(cnt)) for cnt in contours]
            self._save_debug(roi, mask, raw)
            print(f"  [map] {len(contours)} contour(s) found but none in "
                  f"area [{MIN_ICON_AREA}–{MAX_ICON_AREA}]: "
                  f"{sorted([int(cv2.contourArea(c)) for c in contours], reverse=True)[:5]}")
            return None, None

        # If a center constraint is provided (e.g. after right-clicking to center
        # on player), discard candidates far from the expected center screen pos.
        # center_screen is in full-screen coords; convert to ROI-relative coords.
        if center_screen is not None:
            center_rx = center_screen[0] - ox  # ROI-relative x
            center_ry = center_screen[1] - oy  # ROI-relative y
            r = radius_px if radius_px is not None else int((ex - ox) * 0.15)
            r_sq = r * r
            filtered = []
            for cnt, area in candidates:
                m = cv2.moments(cnt)
                if m["m00"] == 0:
                    continue
                ccx = m["m10"] / m["m00"]
                ccy = m["m01"] / m["m00"]
                if (ccx - center_rx) ** 2 + (ccy - center_ry) ** 2 <= r_sq:
                    filtered.append((cnt, area))
            if filtered:
                candidates = filtered
            # If nothing passes the filter, fall through with all candidates
            # (better to detect something than nothing).

        # The player vehicle icon has a visibility cone attached, making the
        # combined shape elongated. FOBs/supply/flag icons are compact circles.
        # First pass: require cone elongation (aspect >= threshold).
        # Second pass (fallback): pick most compact if no elongated shape found.
        MIN_CONE_ASPECT = 1.2

        best_icon = None
        best_score = 0.0
        best_fallback = None
        best_fallback_solidity = 0.0
        largest = None
        largest_area = 0
        aspect_ratios = []  # for diagnostics

        for cnt, area in candidates:
            # Track largest for cone heading detection (unfiltered)
            if area > largest_area:
                largest_area = area
                largest = cnt

            x, y, w, h = cv2.boundingRect(cnt)
            longer = max(w, h)
            shorter = min(w, h)
            aspect = longer / max(shorter, 1)
            aspect_ratios.append(round(aspect, 2))

            if aspect >= MIN_CONE_ASPECT:
                # Prefer larger and more elongated (stronger cone signal)
                score = aspect * area
                if score > best_score:
                    best_score = score
                    best_icon = cnt
            else:
                # Fallback candidate: most compact (highest solidity)
                hull = cv2.convexHull(cnt)
                hull_area = cv2.contourArea(hull)
                solidity = area / hull_area if hull_area > 0 else 0
                if solidity > best_fallback_solidity:
                    best_fallback_solidity = solidity
                    best_fallback = cnt

        if best_icon is None:
            if best_fallback is not None:
                print(f"  [map] No cone found (aspects={aspect_ratios}), "
                      f"using most compact fallback")
                best_icon = best_fallback
                largest = best_fallback  # heading detection from same blob

        # Always save a debug image so the caller can verify what was detected.
        # Saved to debug_map_detection.png in the working directory.
        self._save_debug(roi, mask, candidates, selected=best_icon)

        if best_icon is None:
            return None, None

        # Position from the compact icon's centroid.
        # Centroid is in ROI-relative coords — add map origin to get full-screen coords.
        moments = cv2.moments(best_icon)
        if moments["m00"] == 0:
            return None, None

        raw_cx = moments["m10"] / moments["m00"]
        raw_cy = moments["m01"] / moments["m00"]

        # The combined vehicle+cone blob's centroid is pulled toward the cone tip.
        # Correct for this bias by finding the tip and stepping back along the cone axis.
        # CONE_BIAS is the fraction of the centroid-to-tip distance to subtract.
        # 0.25 works well for typical Squad vehicle icons (cone ≈ 30-40% of total area).
        CONE_BIAS = 0.25
        tip = None
        max_dist = 0.0
        for pt in best_icon:
            px, py = pt[0]
            d = math.hypot(px - raw_cx, py - raw_cy)
            if d > max_dist:
                max_dist = d
                tip = (px, py)
        if tip is not None and max_dist > 1.0:
            # Vector from centroid to cone tip (ROI-relative)
            dx = tip[0] - raw_cx
            dy = tip[1] - raw_cy
            raw_cx -= dx * CONE_BIAS
            raw_cy -= dy * CONE_BIAS

        cx = raw_cx + ox
        cy = raw_cy + oy
        self.last_pixel_pos = (cx, cy)
        # Position returned in full-screen pixel coordinates.
        # No world-coordinate conversion — screen pixels are the navigation space.
        self.last_position = (cx, cy)

        # Get heading from the cone shape. Use best_icon (the selected, filtered contour)
        # so position and heading detection always come from the same blob.
        # Using 'largest' here could pick a different contour (e.g. a FOB icon with
        # larger area), giving a completely wrong heading.
        heading = self._detect_cone_heading(best_icon, raw_cx, raw_cy)
        if heading is not None:
            self.last_heading = heading

        return self.last_position, self.last_heading

    def _detect_cone_heading(self, contour: np.ndarray,
                              icon_cx: float, icon_cy: float) -> float | None:
        """Detect facing direction from the visibility cone.

        The cone extends from the player icon in the facing direction.
        We find the point on the contour farthest from the icon center —
        this is the tip of the visibility cone.

        Args:
            contour: The contour that includes the cone shape.
            icon_cx: X pixel coordinate of the icon center.
            icon_cy: Y pixel coordinate of the icon center.
        """
        if len(contour) < 5:
            return None

        # Find the point farthest from the icon center (cone tip)
        max_dist = 0
        tip = None
        for point in contour:
            px, py = point[0]
            dist = math.hypot(px - icon_cx, py - icon_cy)
            if dist > max_dist:
                max_dist = dist
                tip = (px, py)

        if tip is None:
            return None

        # Heading from icon center to cone tip
        # Screen coords: y increases downward, so negate dy
        dx = tip[0] - icon_cx
        dy = -(tip[1] - icon_cy)

        # Convert to compass bearing: 0=North, 90=East, 180=South, 270=West
        angle_rad = math.atan2(dx, dy)
        heading = math.degrees(angle_rad) % 360

        return heading

    def _save_debug(self, roi: np.ndarray, mask: np.ndarray,
                    candidates: list, selected: np.ndarray | None = None) -> None:
        """Save debug_map_detection.png showing the M map ROI, yellow mask,
        and all candidate contours so the caller can verify detection.
        selected contour is drawn in green; others in red."""
        try:
            debug = roi.copy()
            # Overlay the yellow mask as a semi-transparent blue tint
            mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            mask_bgr[:, :, 0] = 0   # zero red
            mask_bgr[:, :, 2] = 0   # zero green → only blue channel from mask
            debug = cv2.addWeighted(debug, 0.8, mask_bgr, 0.4, 0)
            # Draw all candidate contours in red
            for cnt, _ in candidates:
                cv2.drawContours(debug, [cnt], -1, (0, 0, 255), 2)
            # Draw selected icon in green (on top)
            if selected is not None:
                cv2.drawContours(debug, [selected], -1, (0, 255, 0), 2)
            cv2.imwrite("debug_map_detection.png", debug)
        except Exception:
            pass  # never crash the autopilot over a debug save

    def pixel_to_world(self, pixel: np.ndarray) -> np.ndarray:
        """Convert pixel coordinates on the map to world coordinates."""
        px_range = self.map_end_px - self.map_origin_px
        world_range = self.map_end_world - self.map_origin_world

        normalized = (pixel - self.map_origin_px) / px_range
        world = self.map_origin_world + normalized * world_range

        return world

    def world_to_pixel(self, world: np.ndarray) -> np.ndarray:
        """Convert world coordinates to pixel coordinates on the map."""
        world_range = self.map_end_world - self.map_origin_world
        px_range = self.map_end_px - self.map_origin_px

        normalized = (world - self.map_origin_world) / world_range
        pixel = self.map_origin_px + normalized * px_range

        return pixel
