# Squad Autopilot

Autonomous vehicle navigation for the game [Squad](https://joinsquad.com/). Captures the in-game map, lets you draw a route, then drives the vehicle along it using computer vision and a PID/pure-pursuit control loop.

## How it works

### 1. Sensor stream
The program continuously reads the screen to extract:
- **Bearing** — heading angle via phase correlation on the compass region (no template matching needed)
- **Trace coordinates** — player position read from the in-game trace/minimap overlay
- **Speed** — read via OCR from the in-game speedometer HUD

### 2. Waypoint plotting (GUI)
Press `[` to open the interactive road drawer. The in-game map is captured and transformed into a corrected top-down view. You then click to place waypoints along your desired route. The transformation step exists to compensate for **map inaccuracy** — Squad's in-game map is not pixel-perfect to world coordinates, so a calibration step (see below) is required to align screen pixels to real grid positions.

Once done, click **Save & Quit**. The waypoints are saved and the autopilot starts.

### 3. Control loop
With waypoints loaded, the system runs a continuous loop:
1. Read current **bearing**, **speed**, and **trace coordinates** from the screen.
2. Determine the next target waypoint using a **pure pursuit** look-ahead.
3. Compute the **azimuth** (bearing delta) to that waypoint.
4. Detect hard turns and **slow down** proactively before tight corners.
5. Output steering corrections via PID and hold the appropriate keys.
6. Advance to the next waypoint when within the configured reach radius.

Press `]` to stop at any time. If the vehicle gets stuck, an automatic recovery maneuver (reverse + steer) is triggered. **Note: stuck recovery has not been tested on a calibrated map** and may behave unexpectedly.

### Map calibration requirement
Accurate waypoint placement depends on the **Squad game SDK** (or pre-recorded calibration data) to map pixel positions on the in-game map to real world grid coordinates. Without calibration the transformed map will be misaligned, causing the vehicle to miss waypoints. Use `tools/compass_calibrator.py` and provide calibration reference points in `config/maps/<name>.json` before using a new map.

## Prerequisites

- Python 3.10+
- [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) installed and accessible (path set in `config/settings.json`)
- Squad running at **1920x1080** (configurable)

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.main
```

## Project layout

```
src/
  main.py               # Entry point and main loop
  capture.py            # DirectX screen capture
  map_reader.py         # Detects map bounds from in-game UI
  map_aligner.py        # Aligns live map to reference image
  compass_reader.py     # Heading from phase correlation
  navigator.py          # Pure pursuit path tracker
  pathfinder.py         # A* + RDP path simplification
  road_detector.py      # Map image -> binary road mask
  vehicle_controller.py # Translates steering to key presses
  pid.py                # PID controller
  dead_reckoner.py      # Position estimation (heading + speed)
  stuck_detector.py     # Stuck detection and recovery
  overlay.py            # Debug visualization

config/
  settings.json         # Global settings (resolution, calibration, OCR path)
  maps/                 # Per-map configs (black_coast.json, jensens_range.json, …)
  vehicles/             # Vehicle profiles (tank_default.json, …)

tools/
  road_drawer.py        # Interactive path drawing tool
  compass_calibrator.py # Calibrate degrees-per-pixel for compass
  road_calibrator.py    # Calibrate road detection HSV thresholds
  waypoint_recorder.py  # Record waypoints manually

maps/                   # Map screenshots and reference images
templates/              # Overlay and compass templates
```

## Configuration

| File | Purpose |
|------|---------|
| `config/settings.json` | Resolution, compass bbox, OCR path, UI element positions |
| `config/maps/<name>.json` | Road mask, waypoint polylines, HSV color ranges |
| `config/vehicles/<name>.json` | PID tuning, key bindings, look-ahead distance (speed is read live via OCR) |

### Adding a new map

1. Copy an existing file from `config/maps/` and update the map name and calibration points.
2. Run `tools/road_drawer.py` to draw the road network and save waypoints.
3. Optionally run `tools/road_calibrator.py` to tune HSV detection for that map.

### Adding a new vehicle

1. Copy `config/vehicles/tank_default.json` and tune the PID constants and key bindings.
2. Reference the new profile in `config/settings.json`.

## Dependencies

| Package | Use |
|---------|-----|
| `dxcam` | Fast DirectX screen capture |
| `opencv-python` | Image processing, feature matching |
| `numpy` | Numerical operations |
| `Pillow` | Image I/O |
| `pydirectinput` | Non-blocking game input |
| `keyboard` | Global hotkeys |
| `pytesseract` | OCR for grid position text |

## Notes

- Run from the repository root via `python -m src.main` so the `src` package resolves correctly.
- The system requires Squad to be the foreground window for screen capture and input to work.
- Compass calibration (degrees-per-pixel) self-calibrates from successive map reads; use `tools/compass_calibrator.py` for manual tuning.
