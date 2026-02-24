"""Road Calibrator — Interactive tool to find HSV ranges for road detection.

Usage:
    # Capture live from game (opens map briefly):
    python -m tools.road_calibrator --output config/maps/black_coast.json

    # Use a saved screenshot:
    python -m tools.road_calibrator --image map_capture.png --output config/maps/black_coast.json

Controls:
    - Adjust HSV trackbars to highlight roads
    - Click on the map to print the HSV value at that pixel
    - Use the buttons (trackbars) at the bottom to Add/Undo/Save
"""

import argparse
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, ".")


def load_map_frame(image_path: str | None) -> np.ndarray:
    """Load a map frame from file or capture live from the game."""
    if image_path:
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"Error: Could not load image '{image_path}'")
            sys.exit(1)
        return frame

    # Live capture from game
    from src.capture import grab_full
    import keyboard

    print()
    print("=== Live Capture Mode ===")
    print("1. Open your map in Squad (press M in-game)")
    print("2. Press F11 to capture the screen")
    print()
    print("Waiting for F11...")

    keyboard.wait("f11")

    frame = grab_full()

    if frame is None:
        print("Error: Could not capture screen.")
        sys.exit(1)

    # Save the capture for future offline use
    cv2.imwrite("map_capture.png", frame)
    print("Captured! Saved to map_capture.png.")
    return frame


def main():
    parser = argparse.ArgumentParser(description="Road HSV Calibrator for Squad Autopilot")
    parser.add_argument("--image", "-i", help="Path to a saved map screenshot (optional)")
    parser.add_argument("--output", "-o", required=True, help="Map config JSON to save ranges to")
    parser.add_argument("--settings", "-s", default="config/settings.json",
                        help="Path to settings JSON (for map calibration)")
    args = parser.parse_args()

    # Load map region from settings
    try:
        with open(args.settings, "r") as f:
            settings = json.load(f)
        cal = settings.get("map_calibration", {})
        origin = cal.get("map_origin_px", [430, 55])
        end = cal.get("map_end_px", [1920, 775])
    except (FileNotFoundError, json.JSONDecodeError):
        origin = [430, 55]
        end = [1920, 775]

    frame = load_map_frame(args.image)

    # Crop sidebar off but show the full map area
    ox, oy = origin
    ex, ey = end
    # Clamp to frame dimensions
    fh, fw = frame.shape[:2]
    ex = min(ex, fw)
    ey = min(ey, fh)
    crop = frame[oy:ey, ox:ex]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    print(f"Map region: ({ox},{oy}) to ({ex},{ey}) = {ex-ox}x{ey-oy} px")

    saved_ranges: list[dict] = []
    clicked_hsv = [None]

    # Mouse callback to show HSV on click
    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if 0 <= y < hsv.shape[0] and 0 <= x < hsv.shape[1]:
                h, s, v = hsv[y, x]
                clicked_hsv[0] = (int(h), int(s), int(v))
                print(f"  Clicked pixel HSV: H={h}, S={s}, V={v}")

    window = "Road Calibrator"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 1280, 720)
    cv2.setMouseCallback(window, on_mouse)

    # HSV trackbars — start narrowed so the map is visible
    cv2.createTrackbar("H Low", window, 0, 179, lambda x: None)
    cv2.createTrackbar("H High", window, 0, 179, lambda x: None)
    cv2.createTrackbar("S Low", window, 0, 255, lambda x: None)
    cv2.createTrackbar("S High", window, 0, 255, lambda x: None)
    cv2.createTrackbar("V Low", window, 0, 255, lambda x: None)
    cv2.createTrackbar("V High", window, 0, 255, lambda x: None)

    # Action "buttons" as trackbars: slide to 1 to trigger action
    cv2.createTrackbar("-- Add Range --", window, 0, 1, lambda x: None)
    cv2.createTrackbar("-- Undo Last --", window, 0, 1, lambda x: None)
    cv2.createTrackbar("-- Save+Quit --", window, 0, 1, lambda x: None)

    print()
    print("=== Road Calibrator ===")
    print("1. Click on the map to see HSV values of a pixel")
    print("2. Adjust H/S/V Low and High sliders to highlight roads in red")
    print("3. Slide '-- Add Range --' to 1 to lock in the current range")
    print("4. Repeat for different road types")
    print("5. Slide '-- Save+Quit --' to 1 to save and exit")
    print()

    while True:
        # Read trackbar values
        h_lo = cv2.getTrackbarPos("H Low", window)
        h_hi = cv2.getTrackbarPos("H High", window)
        s_lo = cv2.getTrackbarPos("S Low", window)
        s_hi = cv2.getTrackbarPos("S High", window)
        v_lo = cv2.getTrackbarPos("V Low", window)
        v_hi = cv2.getTrackbarPos("V High", window)

        # Check action buttons
        add_btn = cv2.getTrackbarPos("-- Add Range --", window)
        undo_btn = cv2.getTrackbarPos("-- Undo Last --", window)
        save_btn = cv2.getTrackbarPos("-- Save+Quit --", window)

        # Handle Add
        if add_btn == 1:
            cv2.setTrackbarPos("-- Add Range --", window, 0)
            label = f"range_{len(saved_ranges) + 1}"
            new_range = {
                "label": label,
                "low": [int(h_lo), int(s_lo), int(v_lo)],
                "high": [int(h_hi), int(s_hi), int(v_hi)],
            }
            saved_ranges.append(new_range)
            print(f"  Added range '{label}': low={new_range['low']}, high={new_range['high']}")

        # Handle Undo
        if undo_btn == 1:
            cv2.setTrackbarPos("-- Undo Last --", window, 0)
            if saved_ranges:
                removed = saved_ranges.pop()
                print(f"  Removed range '{removed['label']}'")
            else:
                print("  No ranges to undo.")

        # Handle Save
        if save_btn == 1:
            cv2.setTrackbarPos("-- Save+Quit --", window, 0)
            if not saved_ranges:
                print("No ranges to save. Add ranges first.")
            else:
                try:
                    with open(args.output, "r") as f:
                        config = json.load(f)
                except (FileNotFoundError, json.JSONDecodeError):
                    config = {}

                config["road_hsv_ranges"] = saved_ranges

                with open(args.output, "w") as f:
                    json.dump(config, f, indent=2)

                print(f"\nSaved {len(saved_ranges)} range(s) to {args.output}")
                break

        low = np.array([h_lo, s_lo, v_lo], dtype=np.uint8)
        high = np.array([h_hi, s_hi, v_hi], dtype=np.uint8)

        # Current trackbar mask
        current_mask = cv2.inRange(hsv, low, high)

        # Combine with all saved ranges
        combined_mask = current_mask.copy()
        for r in saved_ranges:
            m = cv2.inRange(hsv, np.array(r["low"]), np.array(r["high"]))
            combined_mask = cv2.bitwise_or(combined_mask, m)

        # Create semi-transparent overlay so the map is always visible
        display = crop.copy()
        overlay = crop.copy()

        # Saved ranges in blue (semi-transparent)
        for r in saved_ranges:
            m = cv2.inRange(hsv, np.array(r["low"]), np.array(r["high"]))
            overlay[m > 0] = (255, 150, 50)  # blue tint

        # Current trackbar in red (semi-transparent)
        overlay[current_mask > 0] = (0, 0, 255)  # red

        # Blend: 60% overlay, 40% original
        cv2.addWeighted(overlay, 0.6, display, 0.4, 0, display)

        # Show pixel count
        road_pixels = np.count_nonzero(combined_mask)
        total_pixels = combined_mask.size
        pct = road_pixels / total_pixels * 100

        info = f"Road: {road_pixels:,} px ({pct:.1f}%) | Saved ranges: {len(saved_ranges)}"
        cv2.putText(display, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2)

        cv2.imshow(window, display)

        key = cv2.waitKey(30) & 0xFF
        if key == 27:  # ESC to quit without saving
            print("Quit without saving.")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
