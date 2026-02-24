"""Compass calibrator — captures cardinal marker templates and measures degrees_per_pixel.

Usage:
    python -m tools.compass_calibrator --image path/to/screenshot.jpg
    python -m tools.compass_calibrator --live   (captures from screen)

Workflow:
    1. Shows the compass bar region cropped from the screenshot
    2. Click to select bounding box around each cardinal marker (N, NE, E, etc.)
    3. Saves each template to config/templates/compass/{N,NE,E,...}.png
    4. Auto-calculates degrees_per_pixel from marker positions
    5. Updates config/settings.json with the calibrated value
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CARDINALS = {
    "N": 0, "NE": 45, "E": 90, "SE": 135,
    "S": 180, "SW": 225, "W": 270, "NW": 315,
}

TEMPLATE_DIR = "config/templates/compass"
SETTINGS_PATH = "config/settings.json"


class CompassCalibrator:
    def __init__(self, image: np.ndarray, compass_bbox: tuple[int, int, int, int]):
        self.full_image = image
        self.bbox = compass_bbox
        left, top, right, bottom = compass_bbox
        self.compass_crop = image[top:bottom, left:right].copy()
        self.templates: dict[str, tuple[np.ndarray, float]] = {}  # name -> (image, center_x)
        self._roi_start = None
        self._roi_end = None
        self._drawing = False
        self._current_cardinal = None

    def run(self):
        os.makedirs(TEMPLATE_DIR, exist_ok=True)

        # Show larger version for easier selection
        scale = 3
        display = cv2.resize(self.compass_crop, None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_NEAREST)

        cardinals_to_capture = list(CARDINALS.keys())
        print("\n=== Compass Calibrator ===")
        print("For each cardinal marker shown in the compass bar:")
        print("  1. Draw a tight bounding box around the letter(s)")
        print("  2. Press ENTER to confirm, or ESC to skip")
        print()

        for name in cardinals_to_capture:
            self._current_cardinal = name
            print(f"Select '{name}' marker (or press ESC to skip)...")

            self._roi_start = None
            self._roi_end = None
            self._drawing = False

            window_name = f"Select {name} - Draw box, ENTER=confirm, ESC=skip"
            cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback(window_name, self._mouse_callback, param=scale)

            while True:
                show = display.copy()
                if self._roi_start and self._roi_end:
                    cv2.rectangle(show, self._roi_start, self._roi_end, (0, 255, 0), 2)
                cv2.imshow(window_name, show)

                key = cv2.waitKey(30) & 0xFF
                if key == 27:  # ESC — skip
                    print(f"  Skipped {name}")
                    break
                elif key == 13:  # ENTER — confirm
                    if self._roi_start and self._roi_end:
                        self._save_template(name, scale)
                        break

            cv2.destroyWindow(window_name)

        cv2.destroyAllWindows()

        # Calculate degrees_per_pixel
        dpp = self._calculate_degrees_per_pixel()
        if dpp is not None:
            print(f"\nCalibrated degrees_per_pixel = {dpp:.4f}")
            self._update_settings(dpp)
        else:
            print("\nCould not calibrate degrees_per_pixel (need at least 2 templates).")
            print("You can set it manually in config/settings.json")

        print(f"\nTemplates saved to {TEMPLATE_DIR}/")
        print("Done!")

    def _mouse_callback(self, event, x, y, flags, param):
        scale = param
        if event == cv2.EVENT_LBUTTONDOWN:
            self._roi_start = (x, y)
            self._drawing = True
        elif event == cv2.EVENT_MOUSEMOVE and self._drawing:
            self._roi_end = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            self._roi_end = (x, y)
            self._drawing = False

    def _save_template(self, name: str, scale: int):
        # Convert scaled coordinates back to original
        x1 = min(self._roi_start[0], self._roi_end[0]) // scale
        y1 = min(self._roi_start[1], self._roi_end[1]) // scale
        x2 = max(self._roi_start[0], self._roi_end[0]) // scale
        y2 = max(self._roi_start[1], self._roi_end[1]) // scale

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(self.compass_crop.shape[1], x2)
        y2 = min(self.compass_crop.shape[0], y2)

        if x2 - x1 < 3 or y2 - y1 < 3:
            print(f"  Selection too small for {name}, skipping")
            return

        template = self.compass_crop[y1:y2, x1:x2]
        gray_template = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)

        path = os.path.join(TEMPLATE_DIR, f"{name}.png")
        cv2.imwrite(path, gray_template)

        center_x = (x1 + x2) / 2.0
        self.templates[name] = (gray_template, center_x)
        print(f"  Saved {name} template ({x2-x1}x{y2-y1}px) at center_x={center_x:.1f}")

    def _calculate_degrees_per_pixel(self) -> float | None:
        if len(self.templates) < 2:
            return None

        # Use all pairs and average
        items = [(name, CARDINALS[name], center_x)
                 for name, (_, center_x) in self.templates.items()]

        dpp_estimates = []
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                _, bearing_a, px_a = items[i]
                _, bearing_b, px_b = items[j]

                pixel_dist = abs(px_a - px_b)
                if pixel_dist < 5:
                    continue

                degree_diff = abs(bearing_a - bearing_b)
                if degree_diff > 180:
                    degree_diff = 360 - degree_diff

                dpp_estimates.append(degree_diff / pixel_dist)

        if not dpp_estimates:
            return None

        return sum(dpp_estimates) / len(dpp_estimates)

    def _update_settings(self, dpp: float):
        try:
            with open(SETTINGS_PATH, "r") as f:
                settings = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            settings = {}

        settings["compass_degrees_per_pixel"] = round(dpp, 4)
        settings["compass_template_dir"] = TEMPLATE_DIR

        with open(SETTINGS_PATH, "w") as f:
            json.dump(settings, f, indent=2)

        print(f"Updated {SETTINGS_PATH} with compass_degrees_per_pixel={dpp:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Compass Calibrator")
    parser.add_argument("--image", "-i", help="Path to a screenshot with visible compass bar")
    parser.add_argument("--live", action="store_true", help="Capture from screen (requires dxcam)")
    parser.add_argument("--bbox", nargs=4, type=int, default=[860, 12, 1060, 52],
                        help="Compass bounding box: left top right bottom")
    args = parser.parse_args()

    bbox = tuple(args.bbox)

    if args.image:
        image = cv2.imread(args.image)
        if image is None:
            print(f"Failed to load image: {args.image}")
            sys.exit(1)
    elif args.live:
        from src.capture import grab_full
        print("Capturing screen...")
        image = grab_full()
        if image is None:
            print("Failed to capture screen")
            sys.exit(1)
    else:
        print("Provide --image or --live")
        sys.exit(1)

    calibrator = CompassCalibrator(image, bbox)
    calibrator.run()


if __name__ == "__main__":
    main()
