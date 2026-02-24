"""Squad Autopilot — Unified draw + drive tool.

Flow:
    1. Start the program
    2. Open your map in Squad (press M)
    3. Press [ to capture the map and open the road drawer
    4. Draw your path, then click Save & Quit
    5. Autopilot starts driving along your path
    6. Press ] to stop at any time

Hotkeys:
    [ = Capture map + draw path (when stopped) / resume driving (when paused)
    ] = Stop driving + release all keys
"""

import argparse
import json
import math
import os
import re
import sys
import time

import cv2
import keyboard
import numpy as np
import pydirectinput
import pytesseract

from src.capture import grab_full, release as release_capture
from src.compass_reader import CompassReader
from src.dead_reckoner import DeadReckoner
from src.heading_filter import HeadingFilter
from src.map_aligner import MapAligner, load_reference_image
from src.map_reader import MapReader, detect_map_bounds
from src.navigator import Navigator, bearing_to, distance, normalize_angle
from src.pid import PIDController
from src.stuck_detector import StuckDetector
from src.vehicle_controller import VehicleController

sys.path.insert(0, ".")


def polylines_to_waypoints(polylines):
    """Convert road polylines to navigation waypoints.

    Points are in reference image pixel space (saved by the road drawer with
    waypoint_space=ref_image).  Returns a flat list of waypoint dicts.
    """
    waypoints = []
    wp_id = 1
    for poly in polylines:
        for pt in poly.get("points", []):
            waypoints.append({
                "id": wp_id,
                "pos": [round(float(pt[0]), 1), round(float(pt[1]), 1)],
                "label": f"wp {wp_id}",
            })
            wp_id += 1
    return waypoints


def _save_debug_ref_pos(ref_image: np.ndarray, player_ref_pos: tuple,
                        path: str = "debug_ref_pos.png") -> None:
    """Save a 512px thumbnail of the reference map with a crosshair at player_ref_pos.

    Opens immediately after _capture_and_draw() to confirm whether the ref_px
    coordinate conversion landed at the correct map location.
    """
    try:
        h, w = ref_image.shape[:2]
        scale = 512 / max(w, h)
        thumb = cv2.resize(ref_image, (int(w * scale), int(h * scale)),
                           interpolation=cv2.INTER_AREA)
        px = int(player_ref_pos[0] * scale)
        py = int(player_ref_pos[1] * scale)
        cv2.circle(thumb, (px, py), 5, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.imwrite(path, thumb)
        print(f"  [debug] ref position saved → {path}")
    except Exception as e:
        print(f"  [debug] ref pos save failed: {e}")


def _ocr_grid_position(frame: np.ndarray) -> str | None:
    """OCR the 'Player Position: G9 - 3 - 4' text from the top of the map UI.

    Returns a compact grid code like 'G9-3-4', or None if not found.
    """
    try:
        # The player position text sits in the dark header strip above the map.
        # Crop a generous band across the full top of the screen.
        h, w = frame.shape[:2]
        strip = frame[0:90, w // 4: 3 * w // 4]
        gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
        # Enhance contrast for dark-background white text
        _, thresh = cv2.threshold(gray, 0, 255,
                                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        text = pytesseract.image_to_string(
            thresh,
            config="--psm 7 -c tessedit_char_whitelist="
                   "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 :-",
        )
        m = re.search(
            r'[Pp]layer\s+[Pp]osition[:\s]+([A-Z])(\d+)\s*[-–]\s*(\d)\s*[-–]\s*(\d)',
            text)
        if m:
            return f"{m[1]}{m[2]}-{m[3]}-{m[4]}"
    except Exception:
        pass
    return None


def _grid_code_to_ref_bbox(code: str, ref_w: int, ref_h: int,
                            grid_cols: int = 16, grid_rows: int = 16,
                            squadmc_bounds: list | None = None,
                            ) -> tuple[float, float, float, float] | None:
    """Convert a grid code like 'G9-3-4' to a ref_px bounding box.

    Returns (x_min, y_min, x_max, y_max) in reference image pixels,
    or None if parsing fails.

    Squad's keypad sub-grid layout (same as a telephone keypad):
        7 8 9   (top row)
        4 5 6   (middle)
        1 2 3   (bottom row)
    """
    try:
        parts = code.split("-")
        col_letter = parts[0][0].upper()    # e.g. 'G'
        row_num = int(parts[0][1:])         # e.g. 9
        sub1 = int(parts[1])               # e.g. 3
        sub2 = int(parts[2])               # e.g. 4

        col_idx = ord(col_letter) - ord('A')   # 0-based

        if squadmc_bounds:
            # squadmc_bounds = [max_lng_lu, max_lat_lu]; 300 lu per keypad cell
            cell_w = 300 * ref_w / squadmc_bounds[0]
            cell_h = 300 * ref_h / squadmc_bounds[1]
        else:
            cell_w = ref_w / grid_cols
            cell_h = ref_h / grid_rows

        # Main cell origin
        x0 = col_idx * cell_w
        y0 = (row_num - 1) * cell_h

        # Sub-keypad 1 offset (3×3 within main cell)
        sub_w1 = cell_w / 3
        sub_h1 = cell_h / 3
        sub1_col = (sub1 - 1) % 3           # 0,1,2 (left→right)
        sub1_row = 2 - (sub1 - 1) // 3     # 0=bottom,1=mid,2=top → invert for y
        x0 += sub1_col * sub_w1
        y0 += (2 - sub1_row) * sub_h1      # flip to screen coords (y down)

        # Sub-keypad 2 offset (3×3 within sub1 cell)
        sub_w2 = sub_w1 / 3
        sub_h2 = sub_h1 / 3
        sub2_col = (sub2 - 1) % 3
        sub2_row = 2 - (sub2 - 1) // 3
        x0 += sub2_col * sub_w2
        y0 += (2 - sub2_row) * sub_h2

        return x0, y0, x0 + sub_w2, y0 + sub_h2
    except (IndexError, ValueError):
        return None


# ---------------------------------------------------------------------------
# TraceViewToggle OCR — primary position source
# Enable in Squad console: TraceViewToggle
# Renders: Loc:  V(X=55183.85, Y=-34700.45, Z=397.54) on the game view.
# UE4 X increases East, UE4 Y increases North.
# Per-map origin loaded from map config "ue4_origin": [west_cm, north_cm]
# Per-map extent loaded from map config "squadmc_bounds": [lng_lu, lat_lu]
# ---------------------------------------------------------------------------
_TV_UE4_WEST  = -108450.0   # cm  — Jensen's Range default (override via map config)
_TV_UE4_NORTH =  144750.0   # cm  — Jensen's Range default (override via map config)
_TV_SQUAD_LNG =    1509.0   # lu  — Jensen's Range default (override via map config)
_TV_SQUAD_LAT =    1511.0   # lu  — Jensen's Range default (override via map config)
_TV_LU_CM     =     150.0   # 1 landscape unit = 150 cm (constant across all Squad maps)

_TV_BBOX = (750, 360, 1300, 460)   # default screen crop (tune via settings.json)
_TV_RE   = re.compile(
    r'V\s*\(\s*X\s*=\s*(-?[\d.]+)\s*,\s*Y\s*=\s*(-?[\d.]+)', re.I)


def _ocr_traceview(frame: np.ndarray,
                   bbox: tuple = _TV_BBOX) -> tuple[float, float] | None:
    """OCR the TraceViewToggle overlay → (UE4_X_cm, UE4_Y_cm) rounded to 100 cm.

    BMP2 is ~700 cm wide, so tens/hundredths cm are irrelevant noise.
    Returns None if the overlay text is not found or Tesseract is unavailable.
    """
    try:
        x1, y1, x2, y2 = bbox
        crop = frame[y1:y2, x1:x2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        text = pytesseract.image_to_string(gray, config="--psm 6")
        m = _TV_RE.search(text)
        if m:
            x = round(float(m.group(1)) / 100) * 100
            y = round(float(m.group(2)) / 100) * 100
            return x, y
    except Exception:
        pass
    return None


def _ue4_to_ref(ue4_x_cm: float, ue4_y_cm: float,
                ref_w: int = 4096, ref_h: int = 4096,
                ue4_west: float = _TV_UE4_WEST,
                ue4_north: float = _TV_UE4_NORTH,
                squad_lng: float = _TV_SQUAD_LNG,
                squad_lat: float = _TV_SQUAD_LAT) -> tuple[float, float]:
    """Convert TraceViewToggle V(X=..., Y=...) → ref_image pixels.

    UE4 X increases East, UE4 Y increases North.
    Origin and extent are per-map; defaults are Jensen's Range values.
    Validated: X=55183, Y=-34700 → ref(2961, 3241) ≈ 72% E, 79% S ✓
    """
    lng = (ue4_x_cm - ue4_west)  / _TV_LU_CM   # East from west edge (lu)
    lat = (ue4_north - ue4_y_cm) / _TV_LU_CM   # South from north edge (lu)
    return lng / squad_lng * ref_w, lat / squad_lat * ref_h


# ---------------------------------------------------------------------------
# Speedometer OCR — always-visible HUD; replaces hardcoded speed estimate
# ---------------------------------------------------------------------------
_SPD_BBOX = (860, 940, 1060, 990)   # default screen crop (tune via settings.json)
_SPD_RE   = re.compile(r'\b(\d{1,3})\b')
# Unit conversion: 1509 lu * 1.5 m/lu = 2263.5 m across 4096 ref_px → 0.553 m/px
# 1 km/h = 0.2778 m/s → 0.2778 / 0.553 = 0.503 ref_px/s per km/h
_SPD_KMH_TO_REF_PX_S = 0.503


def _ocr_speedometer(frame: np.ndarray,
                     bbox: tuple = _SPD_BBOX) -> float | None:
    """OCR the speedometer → speed in ref_px/s, or None if unreadable."""
    try:
        x1, y1, x2, y2 = bbox
        crop = frame[y1:y2, x1:x2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        text = pytesseract.image_to_string(
            gray, config="--psm 8 -c tessedit_char_whitelist=0123456789")
        m = _SPD_RE.search(text)
        if m:
            return int(m.group(1)) * _SPD_KMH_TO_REF_PX_S
    except Exception:
        pass
    return None


class Autopilot:
    def __init__(self, map_config_path: str, vehicle_config_path: str,
                 settings_path: str = "config/settings.json"):
        self.map_config_path = map_config_path
        self._settings_path = settings_path

        with open(settings_path, "r") as f:
            self.settings = json.load(f)
        with open(vehicle_config_path, "r") as f:
            vehicle_config = json.load(f)
        with open(map_config_path, "r") as f:
            self.map_config = json.load(f)

        # Set Tesseract executable path (required on Windows when not in PATH)
        tess_cmd = self.settings.get(
            "tesseract_cmd",
            r"C:\Program Files\Tesseract-OCR\tesseract.exe")
        pytesseract.pytesseract.tesseract_cmd = tess_cmd

        self.calibration = self.settings.get("map_calibration", {})

        # Reference map image (reference mode — fully-zoomed-out linear transform)
        ref_image_path = self.map_config.get("map_image")
        self._reference_image: np.ndarray | None = None
        self._reference_mode = False
        if ref_image_path:
            img = load_reference_image(ref_image_path)
            if img is not None:
                self._reference_image = img
                self._reference_mode = True
                h, w = img.shape[:2]
                print(f"Reference map loaded: {ref_image_path} ({w}×{h}px)")
            else:
                print(f"WARNING: could not load reference map: {ref_image_path}")

        # PID
        pid_cfg = vehicle_config.get("pid", {})
        self.pid = PIDController(
            kp=pid_cfg.get("kp", 0.02),
            ki=pid_cfg.get("ki", 0.001),
            kd=pid_cfg.get("kd", 0.005),
        )

        # Compass — phase correlation
        compass_bbox = tuple(self.settings.get("compass_bbox", [120, 1016, 940, 1050]))
        dpp = self.settings.get("compass_degrees_per_pixel", 0.12)
        self.compass = CompassReader(
            bbox=compass_bbox,
            degrees_per_pixel=dpp,
        )

        # Heading filter
        self.heading_filter = HeadingFilter(max_rate=90.0, alpha=0.3)

        # Map reader
        self.map_reader = MapReader(calibration=self.calibration)

        # Navigator — pure pursuit
        reach_radius = vehicle_config.get("waypoint_reach_radius", 50.0)
        look_ahead = vehicle_config.get("look_ahead_distance", 80.0)
        self.navigator = Navigator.empty(
            reach_radius=reach_radius,
            look_ahead_distance=look_ahead,
        )

        # Vehicle controller (non-blocking)
        self.controller = VehicleController(vehicle_config)

        # Dead reckoner
        self._est_speed = vehicle_config.get("estimated_speed", 12.0)
        self.dead_reckoner = DeadReckoner(speed=self._est_speed)

        # Stuck detector
        stuck_threshold = vehicle_config.get("stuck_threshold_seconds", 15.0)
        self.stuck_detector = StuckDetector(threshold_seconds=stuck_threshold)

        # Stanley controller cross-track gain
        self._cross_track_k = vehicle_config.get("cross_track_k", 1.5)

        # Auto-detected map frame bounds (updated each map open)
        self._map_bounds: tuple | None = None

        # MapAligner kept as None — position now sourced from TraceViewToggle / OCR grid.
        # _screen_to_ref_linear() checks self._map_aligner is not None before using it,
        # so leaving it None safely falls through to the linear transform.
        self._map_aligner: MapAligner | None = None
        self._aligner_origin: tuple[int, int] = (0, 0)

        # Per-map UE4 coordinate origin and extent (loaded from map config)
        _origin = self.map_config.get("ue4_origin", [_TV_UE4_WEST, _TV_UE4_NORTH])
        self._ue4_west: float = _origin[0]
        self._ue4_north: float = _origin[1]
        _bounds = self.map_config.get("squadmc_bounds", [_TV_SQUAD_LNG, _TV_SQUAD_LAT])
        self._squad_lng: float = float(_bounds[0])
        self._squad_lat: float = float(_bounds[1])

        # TraceViewToggle + speedometer OCR bounding boxes (overridable via settings.json)
        tv_cfg = self.settings.get("traceview", {})
        self._tv_bbox: tuple = tuple(tv_cfg.get("bbox", list(_TV_BBOX)))
        spd_cfg = self.settings.get("speedometer", {})
        self._spd_bbox: tuple = tuple(spd_cfg.get("bbox", list(_SPD_BBOX)))

        # State
        self.active = False
        self.running = True
        self.map_interval = self.settings.get("map_read_interval", 5.0)
        self.tick_rate = 30.0
        self._last_map_read = 0.0
        self._current_heading: float | None = None
        self._tick_count = 0
        self._prev_map_pos: tuple[float, float] | None = None  # for motion heading
        self._path_direction_checked = False  # True after first motion-heading direction check

    def start(self):
        print("=== Squad Autopilot ===")
        print("[  = Capture map & draw path (or resume)")
        print("]  = Stop")
        print(f"Compass: phase correlation | bbox={self.compass.bbox} | dpp={self.compass.degrees_per_pixel:.3f}")
        print()

        keyboard.on_press_key("[", lambda _: self._on_start_key())
        keyboard.on_press_key("]", lambda _: self._stop_autopilot())

        if self._reference_image is not None:
            print("Open your M map in Squad (fully zoomed out), then press [.")
        else:
            print("WARNING: no reference map loaded — road drawer unavailable.")

        try:
            while self.running:
                if self.active:
                    self._tick()
                else:
                    time.sleep(0.1)
        except KeyboardInterrupt:
            pass
        finally:
            self._shutdown()

    def _screen_to_ref_linear(self, screen_x: float, screen_y: float) -> tuple[float, float] | None:
        """Convert screen pixel → reference image pixel.

        Uses the MapAligner transform when calibrated (most accurate — auto-detected from
        live map frame via template matching).  Falls back to a linear transform using
        auto-detected or stored bounds.
        """
        if self._reference_image is None:
            return None
        if self._map_aligner is not None and self._map_aligner.calibrated:
            ox, oy = self._aligner_origin
            return self._map_aligner.screen_to_ref(screen_x, screen_y, ox, oy)
        # Linear fallback (used if aligner hasn't calibrated yet)
        if self._map_bounds is not None:
            (ox, oy), (ex, ey) = self._map_bounds
        else:
            cal = self.calibration
            ox, oy = cal.get("map_origin_px", [994, 226])
            ex, ey = cal.get("map_end_px", [1912, 1030])
        ref_h, ref_w = self._reference_image.shape[:2]
        ref_x = (screen_x - ox) * ref_w / (ex - ox)
        ref_y = (screen_y - oy) * ref_h / (ey - oy)
        return ref_x, ref_y

    def _on_start_key(self):
        if self.active:
            return
        self._capture_and_draw()

    def _capture_and_draw(self):
        """Open the road drawer on the reference map image."""
        if self._reference_image is None:
            print("No reference map loaded — cannot open road drawer.")
            return

        # Detect player position from current frame (M map should be open).
        # Right-click the map center — Squad auto-centers the view on the player,
        # so the player icon lands near the center of the display area.
        player_ref_pos = None
        tv_coords = None
        ocr_grid_code = None
        cal = self.calibration
        approx_origin = cal.get("map_origin_px", [937, 213])
        approx_end = cal.get("map_end_px", [1855, 1017])
        frame = grab_full()
        if frame is not None:
            # 1. TraceViewToggle — may be visible even under map overlay
            tv = _ocr_traceview(frame, self._tv_bbox)
            if tv:
                tv_coords = tv
                player_ref_pos = _ue4_to_ref(
                    tv[0], tv[1],
                    ue4_west=self._ue4_west, ue4_north=self._ue4_north,
                    squad_lng=self._squad_lng, squad_lat=self._squad_lat)
                print(f"  [pos:tv] ue4=({tv[0]:.0f},{tv[1]:.0f})"
                      f" → ref=({player_ref_pos[0]:.0f},{player_ref_pos[1]:.0f})")

            # 2. OCR grid (primary when TraceView unavailable)
            if player_ref_pos is None and self._reference_image is not None:
                ocr_grid_code = _ocr_grid_position(frame)
                if ocr_grid_code:
                    rh, rw = self._reference_image.shape[:2]
                    bbox = _grid_code_to_ref_bbox(
                        ocr_grid_code, rw, rh,
                        self.map_config.get("grid_cols", 16),
                        self.map_config.get("grid_rows", 16),
                        self.map_config.get("squadmc_bounds"))
                    if bbox:
                        player_ref_pos = ((bbox[0] + bbox[2]) / 2,
                                          (bbox[1] + bbox[3]) / 2)
                        print(f"  [pos:grid] {ocr_grid_code}"
                              f" → ref=({player_ref_pos[0]:.0f},{player_ref_pos[1]:.0f})")
                    else:
                        print(f"  [pos:grid] {ocr_grid_code} (bbox parse failed)")

            # 3. Icon + linear fallback
            if player_ref_pos is None:
                bounds = detect_map_bounds(frame, approx_origin, approx_end)
                (left, top), (right, bottom) = bounds
                if right > left + 100 and bottom > top + 100:
                    self._map_bounds = bounds
                pos_screen, _ = self.map_reader.read_from_frame(frame)
                if pos_screen is not None:
                    player_ref_pos = self._screen_to_ref_linear(
                        pos_screen[0], pos_screen[1])
                    bounds_str = (f"({left},{top})-({right},{bottom})"
                                  if self._map_bounds else "fallback")
                    print(f"  [pos:linear] icon screen=({pos_screen[0]:.0f},{pos_screen[1]:.0f})"
                          f" bounds={bounds_str}"
                          + (f" → ref=({player_ref_pos[0]:.0f},{player_ref_pos[1]:.0f})"
                             if player_ref_pos else " → ref=?"))

            if player_ref_pos and self._reference_image is not None:
                _save_debug_ref_pos(self._reference_image, player_ref_pos)

        if player_ref_pos:
            print(f"Player detected at ref ({int(player_ref_pos[0])}, "
                  f"{int(player_ref_pos[1])}).")
            # Seed navigator + dead reckoner immediately so autopilot has a position
            # even if the first periodic _read_map() fails (e.g. window focus not yet back).
            self.navigator.update_position(player_ref_pos)
            self.dead_reckoner.set_known_position(player_ref_pos)
            self._last_map_read = time.monotonic()  # defer first auto-read by map_interval
        else:
            print("Player position not detected (open M map before pressing [).")

        print("Opening road drawer on reference map...")
        print("  Draw your path, then click 'Save & Quit'.")
        print("  Autopilot will start automatically after saving.")

        existing_roads = None
        road_width = 20
        polys = self.map_config.get("road_polylines", [])
        if polys:
            existing_roads = [p["points"] for p in polys]
            road_width = polys[0].get("width", 20)

        from tools.road_drawer import RoadEditor
        RoadEditor(self._reference_image, self.map_config_path,
                   existing_roads, road_width,
                   player_pos_ref=player_ref_pos,
                   bearing=self._current_heading,
                   ue4_coords=tv_coords,
                   grid_code=ocr_grid_code,
                   squadmc_bounds=self.map_config.get("squadmc_bounds"))

        # Reload map config (user may have drawn new roads)
        with open(self.map_config_path, "r") as f:
            self.map_config = json.load(f)

        polylines = self.map_config.get("road_polylines", [])
        waypoints = polylines_to_waypoints(polylines)

        if not waypoints:
            print("No path drawn. Draw a path first.")
            return

        print(f"Path loaded: {len(waypoints)} waypoints.")

        self.navigator.set_waypoints(waypoints)
        self._resume_driving()

    def _resume_driving(self):
        """Start/resume the autopilot."""
        self.active = True
        self.pid.reset()
        self.stuck_detector.reset()
        self.dead_reckoner.reset()
        self.heading_filter.reset()
        self._tick_count = 0
        self._prev_map_pos = None  # reset so first fix always uses cone heading

        # Read map to get initial position — skip if already seeded from _capture_and_draw()
        if self.navigator.position is None:
            print("Reading initial position...")
            self._read_map()
        else:
            print(f"Using captured position ({self.navigator.position[0]:.0f},"
                  f" {self.navigator.position[1]:.0f}).")

        self._path_direction_checked = False

        self.navigator.find_nearest_waypoint()
        if self.navigator.waypoints:
            pos = self.navigator.position
            if pos:
                print(f"  Player pos (px): ({pos[0]:.0f}, {pos[1]:.0f})")

            dist = self.navigator.get_distance_to_base()
            seg = self.navigator.get_current_waypoint_label()
            print(f"Autopilot ON — {len(self.navigator.waypoints)} waypoints.")
            print("  Path direction will be verified once motion is detected.")
            wps = self.navigator._path_points
            if len(wps) >= 2:
                p0, pn = wps[0], wps[-1]
                path_bearing = bearing_to(p0, pn)
                print(f"  Path: ({p0[0]:.0f},{p0[1]:.0f}) → ({pn[0]:.0f},{pn[1]:.0f})"
                      f"  bearing {path_bearing:.0f}°")
                if self._reference_image is not None:
                    rh, rw = self._reference_image.shape[:2]
                    outside = any(not (0 <= x <= rw and 0 <= y <= rh) for x, y in [p0, pn])
                    if outside:
                        print(f"  WARNING: waypoints outside reference image bounds "
                              f"(0,0)–({rw},{rh}) — redraw the path.")
            print(f"  Starting at: {seg}, {dist:.0f}px to destination"
                  if dist else f"  Starting at: {seg}")
        else:
            print("No waypoints. Press [ to capture and draw.")
            self.active = False

    def _stop_autopilot(self):
        if not self.active:
            return
        self.active = False
        self.controller.stop()
        self.pid.reset()
        print("Autopilot OFF — press [ to recapture & redraw")

    def _tick(self):
        tick_start = time.monotonic()
        self._tick_count += 1

        # 1. Capture frame
        frame = grab_full()

        # 2. Read compass heading every tick (template matching is fast)
        if frame is not None:
            raw_heading = self.compass.read(frame)
            if raw_heading is not None:
                filtered = self.heading_filter.update(raw_heading)
                if filtered is not None:
                    self._current_heading = filtered
                    self.dead_reckoner.update_heading(filtered)

        # 3. Periodic map read for absolute position fix
        now = tick_start
        if now - self._last_map_read >= self.map_interval:
            self._read_map()

        # 4. Get estimated position (dead reckoning between map fixes)
        estimated_pos = self.dead_reckoner.get_estimated_position()

        # 5. Check if arrived
        if self.navigator.arrived:
            print("ARRIVED at destination!")
            self._stop_autopilot()
            return

        # 6. Check stuck
        if self.stuck_detector.is_stuck():
            if self.stuck_detector.should_give_up():
                print("Too many recovery attempts. Stopping.")
                self._stop_autopilot()
                return
            direction = self.stuck_detector.get_recovery_direction()
            duration = self.stuck_detector.get_recovery_duration()
            print(f"Stuck! Recovering: reverse + {direction} for {duration:.1f}s")
            self.controller.recover(duration=duration, steer_direction=direction)
            self.stuck_detector.on_recovery_attempted()
            self.pid.reset()
            return

        # 7. Pure pursuit + Stanley controller (cross-track correction)
        if estimated_pos is not None and self._current_heading is not None:
            desired, la_dist, cte = self.navigator.get_steering(
                estimated_pos, self._current_heading
            )
            if desired is not None:
                heading_error = normalize_angle(desired - self._current_heading)
                # Stanley term: lateral restoring force even when heading is correct.
                # cte > 0 = vehicle is RIGHT of path → need to steer LEFT → subtract.
                # Clamp CTE to ±10m so a large startup offset doesn't cause a huge kick.
                cte_clamped = max(-10.0, min(10.0, cte))
                stanley_term = math.degrees(
                    math.atan2(self._cross_track_k * cte_clamped, self._est_speed)
                )
                total_error = heading_error - stanley_term
                steer = self.pid.update(total_error)

                # Debug output every 20 ticks (~1s at 30Hz)
                if self._tick_count % 20 == 0:
                    seg = self.navigator.get_current_waypoint_label()
                    dist_base = self.navigator.get_distance_to_base()
                    print(f"  Hdg:{self._current_heading:.0f} "
                          f"Brg:{desired:.0f} Err:{heading_error:+.1f} "
                          f"CTE:{cte:+.1f}m St:{stanley_term:+.1f} "
                          f"Steer:{steer:+.3f} LA:{la_dist:.0f}m "
                          f"Base:{dist_base:.0f}m {seg}")

                self.controller.drive(steer, boost=False)
            else:
                self.controller.drive(0.0)
        else:
            # No heading or position — drive straight
            if self._tick_count % 20 == 0:
                hdg = f"Hdg:{self._current_heading:.0f}" if self._current_heading else "No hdg"
                pos = "has pos" if estimated_pos else "no pos"
                print(f"  Waiting for data... {hdg}, {pos}")
            self.controller.drive(0.0)

        # 8. Maintain tick rate
        elapsed = time.monotonic() - tick_start
        target_dt = 1.0 / self.tick_rate
        if elapsed < target_dt:
            time.sleep(target_dt - elapsed)

    def _read_map(self):
        print("Reading map...", end=" ", flush=True)
        pos = None
        t_pos = None

        # 1. TraceViewToggle + speedometer from game view (before map opens)
        t_pos = time.time()
        game_frame = grab_full()
        if game_frame is not None:
            tv = _ocr_traceview(game_frame, self._tv_bbox)
            if tv:
                pos = _ue4_to_ref(
                    tv[0], tv[1],
                    ue4_west=self._ue4_west, ue4_north=self._ue4_north,
                    squad_lng=self._squad_lng, squad_lat=self._squad_lat)
                print(f"[pos:tv ({pos[0]:.0f},{pos[1]:.0f})]", end=" ")
            spd = _ocr_speedometer(game_frame, self._spd_bbox)
            if spd is not None:
                self.dead_reckoner.speed = spd
                print(f"[spd {spd / _SPD_KMH_TO_REF_PX_S:.0f}km/h]", end=" ")

        # 2. Open map for heading + grid/linear fallback
        pos_screen, heading = self.map_reader.open_map_and_read(grab_full)
        t_map = time.time()

        # Auto-detect map frame bounds
        if self.map_reader.last_frame is not None and self._reference_mode:
            cal = self.calibration
            approx_origin = cal.get("map_origin_px", [937, 213])
            approx_end = cal.get("map_end_px", [1855, 1017])
            bounds = detect_map_bounds(
                self.map_reader.last_frame, approx_origin, approx_end)
            (left, top), (right, bottom) = bounds
            if right > left + 100 and bottom > top + 100:
                self._map_bounds = bounds
                print(f"[bounds:({left},{top})-({right},{bottom})]", end=" ")
            else:
                print("[bounds:fallback]", end=" ")

        # 3. Grid fallback if TraceView failed
        if pos is None and self.map_reader.last_frame is not None:
            t_pos = t_map
            grid_code = _ocr_grid_position(self.map_reader.last_frame)
            if grid_code and self._reference_image is not None:
                rh, rw = self._reference_image.shape[:2]
                bbox = _grid_code_to_ref_bbox(
                    grid_code, rw, rh,
                    self.map_config.get("grid_cols", 16),
                    self.map_config.get("grid_rows", 16),
                    self.map_config.get("squadmc_bounds"))
                if bbox:
                    pos = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
                    print(f"[pos:grid {grid_code}]", end=" ")

        # 4. Linear fallback
        if pos is None and pos_screen is not None and self._reference_mode:
            t_pos = t_map
            ref_pos = self._screen_to_ref_linear(pos_screen[0], pos_screen[1])
            if ref_pos is not None:
                pos = ref_pos
                print(f"[pos:linear ({pos[0]:.0f},{pos[1]:.0f})]", end=" ")

        # 5. Forward-project position to compensate for measurement latency.
        #    The vehicle moved between t_pos (TraceView capture) and t_map (map read).
        if pos is not None and heading is not None and t_pos is not None:
            elapsed = t_map - t_pos
            if elapsed > 0.05:
                heading_rad = math.radians(heading)
                dx = math.sin(heading_rad) * self.dead_reckoner.speed * elapsed
                dy = -math.cos(heading_rad) * self.dead_reckoner.speed * elapsed
                pos = (pos[0] + dx, pos[1] + dy)
                print(f"[proj Δt={elapsed:.2f}s Δ=({dx:.1f},{dy:.1f})]", end=" ")

        if pos is not None:
            self.navigator.update_position(pos)
            self.dead_reckoner.set_known_position(pos)
            self.stuck_detector.update(pos)

            # Prefer motion-derived heading over cone detection:
            # bearing between consecutive position fixes is immune to character
            # model offset (e.g. left-hand drive truck off-center character).
            heading_anchored = False
            if self._prev_map_pos is not None:
                moved = distance(self._prev_map_pos, pos)
                if moved > 8.0:  # 8 screen pixels — enough to get a reliable bearing
                    motion_heading = bearing_to(self._prev_map_pos, pos)
                    self.compass.set_absolute_heading(motion_heading)
                    filtered = self.heading_filter.update(motion_heading)
                    if filtered is not None:
                        self._current_heading = filtered
                        self.dead_reckoner.update_heading(filtered)
                    print(f"Pos: ({pos[0]:.0f}, {pos[1]:.0f}) "
                          f"MotHdg:{motion_heading:.0f} dpp:{self.compass.degrees_per_pixel:.3f}",
                          end="")
                    heading_anchored = True

                    # First-motion path direction check — much more reliable than
                    # cone heading because it uses actual GPS-derived bearing.
                    if not self._path_direction_checked:
                        self._path_direction_checked = True
                        pts = self.navigator._path_points
                        seg_idx = min(self.navigator._closest_segment_idx, len(pts) - 2)
                        if len(pts) >= 2 and seg_idx >= 0:
                            seg_bearing = bearing_to(pts[seg_idx], pts[seg_idx + 1])
                            diff = abs(normalize_angle(motion_heading - seg_bearing))
                            if diff > 90:
                                # Vehicle is moving opposite to path direction — reverse
                                rev = [{**wp, "id": i + 1, "label": f"wp {i + 1}"}
                                       for i, wp in enumerate(reversed(self.navigator.waypoints))]
                                self.navigator.set_waypoints(rev)
                                self.navigator.find_nearest_waypoint()
                                self.pid.reset()
                                print(f" [AUTO-REVERSED: mot {motion_heading:.0f}° "
                                      f"vs seg {seg_bearing:.0f}°]", end="")

            if not heading_anchored and heading is not None:
                # Fallback: cone heading (first fix, or vehicle stationary)
                self.compass.set_absolute_heading(heading)
                filtered = self.heading_filter.update(heading)
                if filtered is not None:
                    self._current_heading = filtered
                    self.dead_reckoner.update_heading(filtered)
                label = "1stHdg" if self._prev_map_pos is None else "ConeHdg"
                print(f"Pos: ({pos[0]:.0f}, {pos[1]:.0f}) "
                      f"{label}:{heading:.0f} dpp:{self.compass.degrees_per_pixel:.3f}",
                      end="")
            elif not heading_anchored:
                print(f"Pos: ({pos[0]:.0f}, {pos[1]:.0f})", end="")

            self._prev_map_pos = pos
        else:
            print("No position", end="")
            # Still anchor compass from cone heading even without a position fix
            if heading is not None:
                self.compass.set_absolute_heading(heading)
                filtered = self.heading_filter.update(heading)
                if filtered is not None:
                    self._current_heading = filtered
                    self.dead_reckoner.update_heading(filtered)
                print(f" Hdg:{heading:.0f}(cone) dpp:{self.compass.degrees_per_pixel:.3f}",
                      end="")

        dist = self.navigator.get_distance_to_base()
        if dist is not None:
            seg = self.navigator.get_current_waypoint_label()
            print(f" | {seg} ({dist:.0f}m to base)", end="")

        print()
        self._last_map_read = time.monotonic()

    def _shutdown(self):
        self.controller.stop()
        release_capture()
        keyboard.unhook_all()
        print("Shutdown complete.")


def main():
    parser = argparse.ArgumentParser(description="Squad Autopilot")
    parser.add_argument("--map", "-m", default="config/maps/jensens_range.json",
                        help="Path to map config JSON")
    parser.add_argument("--vehicle", "-v", default="config/vehicles/tank_jensens.json",
                        help="Path to vehicle config JSON")
    parser.add_argument("--settings", "-s", default="config/settings.json",
                        help="Path to global settings JSON")
    args = parser.parse_args()

    autopilot = Autopilot(
        map_config_path=args.map,
        vehicle_config_path=args.vehicle,
        settings_path=args.settings,
    )
    autopilot.start()


if __name__ == "__main__":
    main()
