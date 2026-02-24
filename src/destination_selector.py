"""Destination Selector — Detects MAIN base and allows click-to-set destination.

Auto-detects the MAIN base on the Squad map via OCR, or lets the user
click on a map screenshot to manually pick a destination.
"""

import re

import cv2
import numpy as np

try:
    import pytesseract
except ImportError:
    pytesseract = None

from src.map_reader import MapReader


class DestinationSelector:
    """Finds the MAIN base or lets the user click a destination on the map."""

    def __init__(self, map_reader: MapReader,
                 search_text: str = "MAIN"):
        """
        Args:
            map_reader: MapReader instance for coordinate conversion.
            search_text: Text to search for on the map (default "MAIN").
        """
        self.map_reader = map_reader
        self.search_text = search_text.upper()

    def detect_main_base(self, map_frame: np.ndarray) -> tuple[float, float] | None:
        """Try to find MAIN base position from map screenshot via OCR.

        Returns:
            World coordinates (x, y) of the MAIN base, or None if not found.
        """
        if pytesseract is None:
            return None

        # Run OCR with bounding box data
        try:
            data = pytesseract.image_to_data(
                map_frame, output_type=pytesseract.Output.DICT,
                config="--psm 11"
            )
        except Exception:
            return None

        # Search for "MAIN" text (allow common OCR errors)
        pattern = re.compile(r"MA[I1|l]N", re.IGNORECASE)

        best_conf = -1
        best_pixel = None

        for i, text in enumerate(data["text"]):
            text = text.strip()
            if not text:
                continue

            if pattern.search(text):
                conf = int(data["conf"][i]) if data["conf"][i] != "-1" else 0
                if conf > best_conf:
                    best_conf = conf
                    # Center of the bounding box
                    x = data["left"][i] + data["width"][i] / 2
                    # Position slightly above the text (the base icon is above "MAIN")
                    y = data["top"][i] - data["height"][i]
                    best_pixel = (x, y)

        if best_pixel is None:
            return None

        # Convert pixel to world coordinates
        world = self.map_reader.pixel_to_world(np.array(best_pixel))
        return (float(world[0]), float(world[1]))

    def click_to_select(self, map_frame: np.ndarray) -> tuple[float, float] | None:
        """Show map in an OpenCV window and let user click to set destination.

        Returns:
            World coordinates (x, y) of clicked position, or None if cancelled.
        """
        clicked = [None]  # mutable container for callback

        def on_mouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                clicked[0] = (float(x), float(y))

        window = "Click your destination (ESC=cancel)"
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, 1280, 720)
        cv2.setMouseCallback(window, on_mouse)

        # Draw crosshair guide
        display = map_frame.copy()
        cv2.putText(display, "Click on your destination. Press ESC to cancel.",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow(window, display)

        while True:
            key = cv2.waitKey(50) & 0xFF
            if key == 27:  # ESC
                cv2.destroyWindow(window)
                return None
            if clicked[0] is not None:
                break

        cv2.destroyWindow(window)

        px, py = clicked[0]
        world = self.map_reader.pixel_to_world(np.array([px, py]))
        return (float(world[0]), float(world[1]))

    def click_to_select_pixel(self, map_frame: np.ndarray) -> tuple[float, float] | None:
        """Like click_to_select but returns pixel coordinates instead of world."""
        clicked = [None]

        def on_mouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                clicked[0] = (float(x), float(y))

        window = "Click your destination (ESC=cancel)"
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, 1280, 720)
        cv2.setMouseCallback(window, on_mouse)

        display = map_frame.copy()
        cv2.putText(display, "Click on your destination. Press ESC to cancel.",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow(window, display)

        while True:
            key = cv2.waitKey(50) & 0xFF
            if key == 27:
                cv2.destroyWindow(window)
                return None
            if clicked[0] is not None:
                break

        cv2.destroyWindow(window)
        return clicked[0]
