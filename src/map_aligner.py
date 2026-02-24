"""MapAligner — align the in-game M map screenshot with a reference map image.

Supports reference images up to 4096×4096 by working at a reduced resolution
for template matching, then converting results back to original pixel coords.

Coordinate convention
---------------------
Let `scale` be reference-pixels-per-M-map-ROI-pixel (inverse of display scale):

    roi_px = (ref_px / ref_to_roi_scale) + offset
    ref_px = (roi_px - offset) * ref_to_roi_scale

where `ref_to_roi_scale = match_ref_size / roi_size` at the best match.
"""

import cv2
import numpy as np

# Internal resolution used for template matching.
# High enough for good accuracy, low enough to be fast at 4096×4096 sources.
_MATCH_MAX_DIM = 1024


def load_reference_image(path: str) -> np.ndarray | None:
    """Load a reference map image (webp / png / jpg / etc.)."""
    img = cv2.imread(path)
    if img is not None:
        return img
    try:
        from PIL import Image
        img_pil = Image.open(path).convert("RGB")
        return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def _enhance(gray: np.ndarray) -> np.ndarray:
    """Laplacian edge enhancement — helps matching on low-texture terrain."""
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    lap = np.uint8(np.clip(np.abs(lap), 0, 255))
    return cv2.addWeighted(gray, 0.6, lap, 0.4, 0)


class MapAligner:
    """Finds the transform between M map screen pixels and reference image pixels.

    The reference map (e.g. 4096×4096 Squad map export) is pre-downsampled to
    _MATCH_MAX_DIM for fast template matching.  All returned coordinates are in
    the ORIGINAL reference resolution.

    Usage
    -----
        aligner = MapAligner(ref_bgr)
        ok = aligner.calibrate(mmap_roi_bgr)
        if ok:
            ref_pos = aligner.screen_to_ref(sx, sy, mmap_ox, mmap_oy)
    """

    def __init__(self, reference: np.ndarray):
        self.reference = reference
        self._ref_h, self._ref_w = reference.shape[:2]

        # Build the downsampled matching version
        long_side = max(self._ref_w, self._ref_h)
        self._match_factor = min(1.0, _MATCH_MAX_DIM / long_side)
        mw = max(1, int(self._ref_w * self._match_factor))
        mh = max(1, int(self._ref_h * self._match_factor))
        ref_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
        match_gray = cv2.resize(ref_gray, (mw, mh), interpolation=cv2.INTER_AREA)
        self._match_ref = _enhance(match_gray)   # (mh, mw) enhanced gray
        self._match_w = mw
        self._match_h = mh

        # Calibration results (in ORIGINAL reference pixel space)
        # ref_px = (roi_px - offset) * ref_to_roi_scale
        self._ref_to_roi_scale: float | None = None   # ref_px / roi_px ratio
        self._offset: tuple[float, float] | None = None  # ROI px where ref (0,0) lands
        self._calibrated = False
        self._last_match_score: float = 0.0

    @property
    def calibrated(self) -> bool:
        return self._calibrated

    @property
    def last_match_score(self) -> float:
        return self._last_match_score

    def calibrate(self, mmap_roi: np.ndarray,
                  min_score: float = 0.12) -> bool:
        """Find how the reference map is displayed inside mmap_roi.

        Searches across scales.  The found transform is stored and used by
        screen_to_ref().  Returns True on success.
        """
        roi_gray = cv2.cvtColor(mmap_roi, cv2.COLOR_BGR2GRAY)
        roi_enh = _enhance(roi_gray)
        roi_h, roi_w = roi_enh.shape

        best_val = -1.0
        best_match_scale = 1.0  # match_ref_px * match_scale = roi_px
        best_offset = (0.0, 0.0)

        # Scale search: how large the match_ref appears inside the ROI.
        # scale < 1  → reference fits entirely in the ROI (common default zoom)
        # scale > 1  → only a part of the reference is visible (zoomed in)
        for scale in np.concatenate([
            np.arange(0.10, 1.00, 0.03),   # zoom-out range (fine steps)
            np.arange(1.00, 4.00, 0.10),   # zoom-in range
        ]):
            tw = int(self._match_w * scale)
            th = int(self._match_h * scale)
            if tw < 16 or th < 16:
                continue

            if tw <= roi_w and th <= roi_h:
                # ---- zoom-out: reference template fits inside ROI ----
                tmpl = cv2.resize(self._match_ref, (tw, th),
                                  interpolation=cv2.INTER_LINEAR)
                result = cv2.matchTemplate(roi_enh, tmpl, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(result)
                if max_val > best_val:
                    best_val = max_val
                    best_match_scale = scale
                    # match_ref top-left sits at (loc_x, loc_y) in the ROI
                    best_offset = (float(max_loc[0]), float(max_loc[1]))

            else:
                # ---- zoom-in: ROI is a sub-region of the scaled reference ----
                ref_scaled = cv2.resize(self._match_ref, (tw, th),
                                        interpolation=cv2.INTER_LINEAR)
                if roi_w > tw or roi_h > th:
                    continue
                result = cv2.matchTemplate(ref_scaled, roi_enh, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(result)
                if max_val > best_val:
                    best_val = max_val
                    best_match_scale = scale
                    # ROI starts at (loc_x, loc_y) in scaled_ref.
                    # ref_scaled[loc] = roi[0]
                    # roi_px = ref_scaled_px - loc = match_ref_px * scale - loc
                    # match_ref top-left in roi coords = -loc
                    best_offset = (-float(max_loc[0]), -float(max_loc[1]))

        # ---- Refinement pass: finer steps around the coarse best scale ----
        is_zoom_in = best_match_scale > 1.0
        step = 0.01 if is_zoom_in else 0.005
        refine_range = np.arange(
            max(0.10, best_match_scale - 0.06),
            best_match_scale + 0.06,
            step,
        )
        for scale in refine_range:
            tw = int(self._match_w * scale)
            th = int(self._match_h * scale)
            if tw < 16 or th < 16:
                continue
            if tw <= roi_w and th <= roi_h:
                tmpl = cv2.resize(self._match_ref, (tw, th),
                                  interpolation=cv2.INTER_LINEAR)
                result = cv2.matchTemplate(roi_enh, tmpl, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(result)
                if max_val > best_val:
                    best_val = max_val
                    best_match_scale = scale
                    best_offset = (float(max_loc[0]), float(max_loc[1]))
            else:
                ref_scaled = cv2.resize(self._match_ref, (tw, th),
                                        interpolation=cv2.INTER_LINEAR)
                if roi_w > tw or roi_h > th:
                    continue
                result = cv2.matchTemplate(ref_scaled, roi_enh, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(result)
                if max_val > best_val:
                    best_val = max_val
                    best_match_scale = scale
                    best_offset = (-float(max_loc[0]), -float(max_loc[1]))

        self._last_match_score = best_val
        if best_val < min_score:
            self._calibrated = False
            return False

        # Convert from match_ref space → original reference space.
        # match_ref_px = original_ref_px * match_factor
        # roi_px = match_ref_px * match_scale + offset_in_match
        # roi_px = original_ref_px * (match_factor * match_scale) + offset
        # So:
        #   roi_px = ref_px * roi_per_ref + offset
        #   ref_px = (roi_px - offset) / roi_per_ref
        roi_per_ref = self._match_factor * best_match_scale
        # offset is in roi_px already (unchanged)
        self._ref_to_roi_scale = roi_per_ref  # roi_px = ref_px * this
        self._offset = best_offset
        self._calibrated = True
        return True

    def screen_to_ref(self, screen_x: float, screen_y: float,
                      mmap_ox: int, mmap_oy: int) -> tuple[float, float] | None:
        """Convert a full-screen pixel coordinate → original reference image pixel.

        Args:
            screen_x, screen_y: Full-screen pixel (as returned by map_reader).
            mmap_ox, mmap_oy:   Top-left of the M map ROI in screen pixels.
        """
        if not self._calibrated:
            return None
        roi_x = screen_x - mmap_ox
        roi_y = screen_y - mmap_oy
        ref_x = (roi_x - self._offset[0]) / self._ref_to_roi_scale
        ref_y = (roi_y - self._offset[1]) / self._ref_to_roi_scale
        return ref_x, ref_y

    def ref_to_roi(self, ref_x: float, ref_y: float) -> tuple[float, float]:
        """Convert original reference pixel → M map ROI pixel."""
        if not self._calibrated:
            return ref_x, ref_y
        roi_x = ref_x * self._ref_to_roi_scale + self._offset[0]
        roi_y = ref_y * self._ref_to_roi_scale + self._offset[1]
        return roi_x, roi_y

    def ref_to_screen(self, ref_x: float, ref_y: float,
                      mmap_ox: int, mmap_oy: int) -> tuple[float, float]:
        """Convert original reference pixel → full-screen pixel."""
        roi_x, roi_y = self.ref_to_roi(ref_x, ref_y)
        return roi_x + mmap_ox, roi_y + mmap_oy

    def debug_overlay(self, mmap_roi: np.ndarray) -> np.ndarray:
        """Draw reference boundary + match info on the ROI for inspection."""
        out = mmap_roi.copy()
        if not self._calibrated:
            cv2.putText(out, "NOT CALIBRATED", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            return out
        corners_ref = [(0, 0), (self._ref_w, 0),
                       (self._ref_w, self._ref_h), (0, self._ref_h)]
        corners_roi = [self.ref_to_roi(rx, ry) for rx, ry in corners_ref]
        pts = np.array(corners_roi, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
        info = (f"score={self._last_match_score:.2f}  "
                f"roi_per_ref={self._ref_to_roi_scale:.4f}  "
                f"offset=({self._offset[0]:.0f},{self._offset[1]:.0f})")
        cv2.putText(out, info, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        return out
