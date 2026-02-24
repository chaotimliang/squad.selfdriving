"""Road Editor — Draw & adjust road polylines on the reference map image.

Usage:
    python -m tools.road_drawer --output config/maps/jensens_range.json

Controls:
    - Mouse wheel: Zoom in/out (anchored to cursor position)
    - Middle-click + drag: Pan the view
    - Left-click on empty area: Start a new road, keep clicking to add points
    - Double-click or Enter: Finish current road
    - Left-click + drag a vertex (circle): Move it
    - Right-click a vertex: Delete it (removes road if < 2 points left)
    - Right-click a line segment: Delete that road
    - Escape: Cancel road being drawn / deselect
"""

import copy
import json
import math
import os
import sys
import tkinter as tk

import cv2
import numpy as np
from PIL import Image, ImageTk

sys.path.insert(0, ".")

# Colors
_ROAD = "#00cc00"
_ROAD_DIM = "#008800"
_VERTEX = "#ffff00"
_VERTEX_SEL = "#ff4444"
_DRAW = "#00ffaa"
_VR = 5  # vertex handle radius on screen (canvas pixels)


class RoadEditor:
    """Polyline editor for defining roads on the reference map image.

    Always operates in reference image pixel coordinates — waypoints are
    saved directly in ref_px space and tagged with
    ``"waypoint_space": "ref_image"`` in the output JSON.
    """

    def __init__(self, ref_bgr: np.ndarray, output_path: str,
                 existing_roads: list | None = None, road_width: int = 12,
                 player_pos_ref: tuple | None = None,
                 bearing: float | None = None,
                 ue4_coords: tuple | None = None,
                 grid_code: str | None = None,
                 squadmc_bounds: list | None = None):
        self.output_path = output_path
        self.road_width = road_width
        self._player_pos_ref = player_pos_ref  # (rx, ry) in ref_px, or None
        self._bearing = bearing                 # compass heading in degrees, or None
        self._ue4_coords = ue4_coords           # (X_cm, Y_cm) from TraceViewToggle, or None
        self._grid_code = grid_code             # e.g. "D02-3-4", or None
        self._squadmc_bounds = squadmc_bounds   # [max_lng_lu, max_lat_lu], or None

        # Reference image
        rgb = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB)
        self.map_image = Image.fromarray(rgb)
        self.img_w, self.img_h = self.map_image.size

        # Road data: list of polylines, each is list of [x, y] in ref_px
        self.roads: list[list[list[int]]] = existing_roads or []

        # HSV for color sampling / auto-detect (full ref image)
        self._hsv = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2HSV)

        # Editing state
        self._placing = False
        self._sampling = False
        self._sampled_colors: list[tuple[int, int, int]] = []
        self._current_pts: list[list[int]] = []
        self._sel_road: int | None = None
        self._sel_vert: int | None = None
        self._dragging = False

        # Pan state
        self._pan_anchor: tuple | None = None

        # Undo / redo
        self._undo_stack: list[list] = []
        self._redo_stack: list[list] = []
        self._push_undo()

        # Build window
        self.root = tk.Tk()
        self.root.title("Road Editor")
        self.root.configure(bg="#2b2b2b")
        self.root.resizable(False, False)

        # Canvas dimensions (screen-filling)
        scr_w = self.root.winfo_screenwidth() - 60
        scr_h = self.root.winfo_screenheight() - 140
        self._canvas_w = min(scr_w, 1400)
        self._canvas_h = min(scr_h, 900)

        # Viewport: zoom + pan — start with full image visible and centred
        self._zoom_fit = min(self._canvas_w / self.img_w,
                             self._canvas_h / self.img_h)
        self._zoom = self._zoom_fit
        self._zoom_min = self._zoom_fit * 0.5
        self._zoom_max = 8.0
        self._pan_x = (self._canvas_w - self.img_w * self._zoom) / 2
        self._pan_y = (self._canvas_h - self.img_h * self._zoom) / 2

        self._build_toolbar()
        self._build_canvas()
        self._redraw_all()

        print(f"Road Editor: {self.img_w}×{self.img_h}px reference image.")
        print("  Scroll to zoom · Middle-drag to pan · Click to draw roads")
        print(f"  Loaded {len(self.roads)} existing road(s).")
        if self._player_pos_ref is not None:
            print(f"  ⊕ Yellow crosshair = your position "
                  f"({int(self._player_pos_ref[0])}, {int(self._player_pos_ref[1])}).")
        self.root.mainloop()

    # ---- coordinate helpers --------------------------------------------

    def _ref_to_canvas(self, rx: float, ry: float) -> tuple[float, float]:
        """Reference image pixel → canvas pixel."""
        return rx * self._zoom + self._pan_x, ry * self._zoom + self._pan_y

    def _canvas_to_ref(self, cx: float, cy: float) -> tuple[int, int]:
        """Canvas pixel → reference image pixel (clamped to image bounds)."""
        rx = int((cx - self._pan_x) / self._zoom)
        ry = int((cy - self._pan_y) / self._zoom)
        rx = max(0, min(rx, self.img_w - 1))
        ry = max(0, min(ry, self.img_h - 1))
        return rx, ry

    # ---- UI construction -----------------------------------------------

    def _build_toolbar(self):
        bar = tk.Frame(self.root, bg="#3c3c3c", padx=10, pady=6)
        bar.pack(fill=tk.X)
        b = dict(font=("Segoe UI", 10), padx=10, pady=3, relief="flat",
                 cursor="hand2", bd=0)

        self._sample_btn = tk.Button(bar, text="1. Sample", command=self._toggle_sample,
                                     bg="#445577", fg="white", **b)
        self._sample_btn.pack(side=tk.LEFT, padx=2)

        self._samples_lbl = tk.Label(bar, text="0", width=2,
                                     fg="#88bbff", bg="#3c3c3c",
                                     font=("Consolas", 11, "bold"))
        self._samples_lbl.pack(side=tk.LEFT)

        tk.Button(bar, text="2. Detect", command=self._auto_detect,
                  bg="#445577", fg="white", **b).pack(side=tk.LEFT, padx=2)

        tk.Frame(bar, width=6, bg="#3c3c3c").pack(side=tk.LEFT)

        tk.Label(bar, text="Tol:", fg="white", bg="#3c3c3c",
                 font=("Segoe UI", 10)).pack(side=tk.LEFT, padx=(0, 2))
        tk.Button(bar, text="\u2212", command=self._tol_down,
                  bg="#555", fg="white", width=2, **b).pack(side=tk.LEFT)
        self._tolerance = 25
        self._tol_lbl = tk.Label(bar, text=str(self._tolerance), width=3,
                                 fg="#88bbff", bg="#3c3c3c",
                                 font=("Consolas", 11, "bold"))
        self._tol_lbl.pack(side=tk.LEFT)
        tk.Button(bar, text="+", command=self._tol_up,
                  bg="#555", fg="white", width=2, **b).pack(side=tk.LEFT)

        tk.Frame(bar, width=6, bg="#3c3c3c").pack(side=tk.LEFT)

        tk.Label(bar, text="Min:", fg="white", bg="#3c3c3c",
                 font=("Segoe UI", 10)).pack(side=tk.LEFT, padx=(0, 2))
        tk.Button(bar, text="\u2212", command=self._minlen_down,
                  bg="#555", fg="white", width=2, **b).pack(side=tk.LEFT)
        self._min_road_len = 150
        self._minlen_lbl = tk.Label(bar, text=str(self._min_road_len), width=4,
                                    fg="#88bbff", bg="#3c3c3c",
                                    font=("Consolas", 11, "bold"))
        self._minlen_lbl.pack(side=tk.LEFT)
        tk.Button(bar, text="+", command=self._minlen_up,
                  bg="#555", fg="white", width=2, **b).pack(side=tk.LEFT)

        tk.Frame(bar, width=6, bg="#3c3c3c").pack(side=tk.LEFT)

        tk.Label(bar, text="Width:", fg="white", bg="#3c3c3c",
                 font=("Segoe UI", 10)).pack(side=tk.LEFT, padx=(0, 4))
        tk.Button(bar, text="\u2212", command=self._w_down,
                  bg="#555", fg="white", width=2, **b).pack(side=tk.LEFT)
        self._wlbl = tk.Label(bar, text=str(self.road_width), width=3,
                              fg="#00ff00", bg="#3c3c3c",
                              font=("Consolas", 12, "bold"))
        self._wlbl.pack(side=tk.LEFT)
        tk.Button(bar, text="+", command=self._w_up,
                  bg="#555", fg="white", width=2, **b).pack(side=tk.LEFT)

        tk.Frame(bar, width=14, bg="#3c3c3c").pack(side=tk.LEFT)

        tk.Button(bar, text="Undo", command=self._undo,
                  bg="#555", fg="white", **b).pack(side=tk.LEFT, padx=2)
        tk.Button(bar, text="Redo", command=self._redo,
                  bg="#555", fg="white", **b).pack(side=tk.LEFT, padx=2)
        tk.Button(bar, text="Clear All", command=self._clear,
                  bg="#774444", fg="white", **b).pack(side=tk.LEFT, padx=2)

        tk.Button(bar, text="Save & Quit", command=self._save,
                  bg="#447744", fg="white", **b).pack(side=tk.RIGHT, padx=2)

        self._status = tk.Label(bar, text="Click 'Sample' then click on roads",
                                fg="#aaa", bg="#3c3c3c", font=("Segoe UI", 9))
        self._status.pack(side=tk.RIGHT, padx=16)

    def _build_canvas(self):
        self.cv = tk.Canvas(self.root, width=self._canvas_w, height=self._canvas_h,
                            bg="black", highlightthickness=0, cursor="crosshair")
        self.cv.pack()
        self.cv.bind("<ButtonPress-1>", self._on_lmb)
        self.cv.bind("<B1-Motion>", self._on_drag)
        self.cv.bind("<ButtonRelease-1>", self._on_release)
        self.cv.bind("<ButtonPress-3>", self._on_rmb)
        self.cv.bind("<Double-Button-1>", self._on_dblclick)
        self.cv.bind("<Motion>", self._on_motion)
        self.cv.bind("<MouseWheel>", self._on_scroll)
        self.cv.bind("<ButtonPress-2>", self._on_middle_press)
        self.cv.bind("<B2-Motion>", self._on_middle_drag)
        self.root.bind("<Escape>", self._on_esc)
        self.root.bind("<Return>", self._on_enter)

    # ---- background image ----------------------------------------------

    def _draw_bg(self):
        """Render the visible portion of the reference image into the canvas."""
        x0 = max(0, int(-self._pan_x / self._zoom))
        y0 = max(0, int(-self._pan_y / self._zoom))
        x1 = min(self.img_w, int((self._canvas_w - self._pan_x) / self._zoom) + 1)
        y1 = min(self.img_h, int((self._canvas_h - self._pan_y) / self._zoom) + 1)

        if x1 <= x0 or y1 <= y0:
            self.cv.delete("bg")
            return

        crop = self.map_image.crop((x0, y0, x1, y1))
        out_w = max(1, int((x1 - x0) * self._zoom))
        out_h = max(1, int((y1 - y0) * self._zoom))
        resample = Image.BILINEAR if self._zoom < 2.0 else Image.NEAREST
        resized = crop.resize((out_w, out_h), resample)

        cx0 = int(self._pan_x + x0 * self._zoom)
        cy0 = int(self._pan_y + y0 * self._zoom)

        self._bg_photo = ImageTk.PhotoImage(resized)
        self.cv.delete("bg")
        self.cv.create_image(cx0, cy0, anchor=tk.NW, image=self._bg_photo, tags="bg")
        self.cv.tag_lower("bg")

    def _redraw_all(self):
        """Full redraw: background image + roads (call on pan/zoom)."""
        self._draw_bg()
        self._redraw()

    # ---- road rendering ------------------------------------------------

    def _redraw(self):
        """Redraw roads and player marker only (no background update)."""
        self.cv.delete("road")
        self.cv.delete("vert")
        self.cv.delete("draw")
        self.cv.delete("player")
        self.cv.delete("grid")
        self.cv.delete("info")

        # SquadMC keypad grid overlay (faint dashed lines + cell labels)
        if self._squadmc_bounds:
            max_lng, max_lat = self._squadmc_bounds
            n_cols = int(max_lng / 300)
            n_rows = int(max_lat / 300)
            cell_w_ref = 300 * self.img_w / max_lng
            cell_h_ref = 300 * self.img_h / max_lat
            _, cy_top = self._ref_to_canvas(0, 0)
            _, cy_bot = self._ref_to_canvas(0, self.img_h)
            cx_left, _ = self._ref_to_canvas(0, 0)
            cx_right, _ = self._ref_to_canvas(self.img_w, 0)
            for ci in range(n_cols + 1):
                cx, _ = self._ref_to_canvas(ci * cell_w_ref, 0)
                self.cv.create_line(cx, cy_top, cx, cy_bot,
                                    fill="#444466", width=1, dash=(4, 4), tags="grid")
            for ri in range(n_rows + 1):
                _, cy = self._ref_to_canvas(0, ri * cell_h_ref)
                self.cv.create_line(cx_left, cy, cx_right, cy,
                                    fill="#444466", width=1, dash=(4, 4), tags="grid")
            for ci in range(n_cols):
                for ri in range(n_rows):
                    lx, ly = self._ref_to_canvas(
                        (ci + 0.5) * cell_w_ref, (ri + 0.5) * cell_h_ref)
                    self.cv.create_text(lx, ly,
                                        text=f"{chr(ord('A') + ci)}{ri + 1}",
                                        fill="#555588", font=("Consolas", 9),
                                        tags="grid")

        # Player position crosshair (auto-detected, not draggable)
        if self._player_pos_ref is not None:
            px, py = self._ref_to_canvas(self._player_pos_ref[0],
                                          self._player_pos_ref[1])
            r, arm = 10, 20
            self.cv.create_oval(px - r, py - r, px + r, py + r,
                                outline="#ffff00", width=2, tags="player")
            self.cv.create_oval(px - 2, py - 2, px + 2, py + 2,
                                fill="#ffff00", outline="", tags="player")
            self.cv.create_line(px - arm, py, px + arm, py,
                                fill="#ffff00", width=1, tags="player")
            self.cv.create_line(px, py - arm, px, py + arm,
                                fill="#ffff00", width=1, tags="player")

            # Bearing arrow (orange) pointing in compass heading direction
            if self._bearing is not None:
                hr = math.radians(self._bearing)
                arrow_len = 50  # canvas pixels
                ex = px + math.sin(hr) * arrow_len
                ey = py - math.cos(hr) * arrow_len
                self.cv.create_line(px, py, ex, ey,
                                    fill="#ff8800", width=2,
                                    arrow=tk.LAST, arrowshape=(10, 12, 4),
                                    tags="player")

        # Debug info panel — fixed canvas-space, bottom-left
        lines = []
        if self._ue4_coords:
            lines.append(
                f"Trace  X={self._ue4_coords[0]:.0f}  Y={self._ue4_coords[1]:.0f} cm")
        if self._grid_code:
            lines.append(f"Grid   {self._grid_code}")
        if self._bearing is not None:
            lines.append(f"Bear   {self._bearing:.1f}°")
        if self._player_pos_ref:
            lines.append(
                f"Ref    ({self._player_pos_ref[0]:.0f}, {self._player_pos_ref[1]:.0f}) px")
        if lines:
            x, y = 10, self._canvas_h - 10
            for line in reversed(lines):
                self.cv.create_text(x, y, text=line, anchor=tk.SW,
                                    fill="#00ff88", font=("Consolas", 10, "bold"),
                                    tags="info")
                y -= 16

        line_w = max(1, int(self.road_width * self._zoom * 0.7))

        for ri, road in enumerate(self.roads):
            if len(road) < 2:
                continue
            flat = []
            for pt in road:
                cx, cy = self._ref_to_canvas(pt[0], pt[1])
                flat.extend([cx, cy])
            self.cv.create_line(*flat, fill=_ROAD, width=line_w,
                                capstyle=tk.ROUND, joinstyle=tk.ROUND,
                                stipple="gray50", tags="road")
            for vi, pt in enumerate(road):
                cx, cy = self._ref_to_canvas(pt[0], pt[1])
                col = _VERTEX_SEL if (ri == self._sel_road
                                      and vi == self._sel_vert) else _VERTEX
                self.cv.create_oval(cx - _VR, cy - _VR, cx + _VR, cy + _VR,
                                    fill=col, outline="black", tags="vert")

        # Road currently being drawn
        if self._placing and self._current_pts:
            for i in range(len(self._current_pts) - 1):
                x1, y1 = self._ref_to_canvas(*self._current_pts[i])
                x2, y2 = self._ref_to_canvas(*self._current_pts[i + 1])
                self.cv.create_line(x1, y1, x2, y2, fill=_DRAW, width=2,
                                    dash=(6, 4), tags="draw")
            for pt in self._current_pts:
                cx, cy = self._ref_to_canvas(*pt)
                self.cv.create_oval(cx - _VR, cy - _VR, cx + _VR, cy + _VR,
                                    fill=_DRAW, outline="black", tags="draw")

    # ---- hit testing ---------------------------------------------------

    def _hit_vertex(self, cx, cy, thresh=12):
        """Return (road_idx, vert_idx) of nearest vertex, or (None, None)."""
        best, br, bv = thresh, None, None
        for ri, road in enumerate(self.roads):
            for vi, pt in enumerate(road):
                vx, vy = self._ref_to_canvas(pt[0], pt[1])
                d = ((vx - cx) ** 2 + (vy - cy) ** 2) ** 0.5
                if d < best:
                    best, br, bv = d, ri, vi
        return br, bv

    def _hit_segment(self, cx, cy, thresh=15):
        """Return road_idx of the nearest line segment, or None."""
        best, br = thresh, None
        for ri, road in enumerate(self.roads):
            for i in range(len(road) - 1):
                x1, y1 = self._ref_to_canvas(*road[i])
                x2, y2 = self._ref_to_canvas(*road[i + 1])
                d = _pt_seg_dist(cx, cy, x1, y1, x2, y2)
                if d < best:
                    best, br = d, ri
        return br

    # ---- mouse events --------------------------------------------------

    def _on_lmb(self, event):
        cx, cy = event.x, event.y

        if self._sampling:
            ix, iy = self._canvas_to_ref(cx, cy)
            h, s, v = self._hsv[iy, ix]
            self._sampled_colors.append((int(h), int(s), int(v)))
            n = len(self._sampled_colors)
            self._samples_lbl.config(text=str(n))
            self._status.config(
                text=f"Sampled #{n}: H={h} S={s} V={v} — "
                     f"click more roads or click '2. Detect'")
            self.cv.create_oval(cx - 4, cy - 4, cx + 4, cy + 4,
                                fill="#ff00ff", outline="white", tags="sample")
            return

        ri, vi = self._hit_vertex(cx, cy)
        if ri is not None:
            self._sel_road, self._sel_vert = ri, vi
            self._dragging = False
            self._redraw()
            self._status.config(text="Vertex selected — drag to move, right-click to delete")
            return

        if self._placing:
            ix, iy = self._canvas_to_ref(cx, cy)
            self._current_pts.append([ix, iy])
            self._redraw()
            return

        self._placing = True
        self._sel_road = self._sel_vert = None
        ix, iy = self._canvas_to_ref(cx, cy)
        self._current_pts = [[ix, iy]]
        self._redraw()
        self._status.config(text="Click to add points — double-click or Enter to finish")

    def _on_drag(self, event):
        if self._sel_road is not None and self._sel_vert is not None:
            self._dragging = True
            ix, iy = self._canvas_to_ref(event.x, event.y)
            self.roads[self._sel_road][self._sel_vert] = [ix, iy]
            self._redraw()

    def _on_release(self, event):
        if self._dragging:
            self._dragging = False
            self._push_undo()

    def _on_dblclick(self, event):
        if self._placing and len(self._current_pts) >= 2:
            self._finish_road()

    def _on_rmb(self, event):
        cx, cy = event.x, event.y

        ri, vi = self._hit_vertex(cx, cy)
        if ri is not None:
            if len(self.roads[ri]) <= 2:
                self.roads.pop(ri)
            else:
                self.roads[ri].pop(vi)
            self._sel_road = self._sel_vert = None
            self._push_undo()
            self._redraw()
            self._status.config(text=f"{len(self.roads)} road(s)")
            return

        ri = self._hit_segment(cx, cy)
        if ri is not None:
            self.roads.pop(ri)
            self._sel_road = self._sel_vert = None
            self._push_undo()
            self._redraw()
            self._status.config(text=f"{len(self.roads)} road(s)")
            return

        if self._placing:
            self._placing = False
            self._current_pts = []
            self._redraw()
            self._status.config(text="Cancelled")

    def _on_motion(self, event):
        if self._placing and self._current_pts:
            self._redraw()
            lx, ly = self._ref_to_canvas(*self._current_pts[-1])
            self.cv.create_line(lx, ly, event.x, event.y,
                                fill=_DRAW, width=1, dash=(4, 4), tags="draw")

    def _on_scroll(self, event):
        """Zoom in/out anchored to cursor position."""
        factor = 1.15 if event.delta > 0 else 1.0 / 1.15
        new_zoom = max(self._zoom_min, min(self._zoom_max, self._zoom * factor))
        if new_zoom == self._zoom:
            return
        # Keep the ref_px under the cursor stationary
        rx = (event.x - self._pan_x) / self._zoom
        ry = (event.y - self._pan_y) / self._zoom
        self._zoom = new_zoom
        self._pan_x = event.x - rx * self._zoom
        self._pan_y = event.y - ry * self._zoom
        self._redraw_all()

    def _on_middle_press(self, event):
        self._pan_anchor = (event.x - self._pan_x, event.y - self._pan_y)

    def _on_middle_drag(self, event):
        if self._pan_anchor is not None:
            self._pan_x = event.x - self._pan_anchor[0]
            self._pan_y = event.y - self._pan_anchor[1]
            self._redraw_all()

    def _on_esc(self, _event):
        if self._sampling:
            self._toggle_sample()
        elif self._placing:
            self._placing = False
            self._current_pts = []
            self._redraw()
            self._status.config(text="Cancelled")
        else:
            self._sel_road = self._sel_vert = None
            self._redraw()

    def _on_enter(self, _event):
        if self._placing and len(self._current_pts) >= 2:
            self._finish_road()

    def _finish_road(self):
        self.roads.append(self._current_pts[:])
        self._placing = False
        self._current_pts = []
        self._push_undo()
        self._redraw()
        self._status.config(text=f"Road added — {len(self.roads)} total")

    # ---- road width ----------------------------------------------------

    def _w_down(self):
        self.road_width = max(4, self.road_width - 2)
        self._wlbl.config(text=str(self.road_width))
        self._redraw()

    def _w_up(self):
        self.road_width = min(60, self.road_width + 2)
        self._wlbl.config(text=str(self.road_width))
        self._redraw()

    # ---- undo / redo ---------------------------------------------------

    def _push_undo(self):
        self._undo_stack.append(copy.deepcopy(self.roads))
        self._redo_stack.clear()
        if len(self._undo_stack) > 40:
            self._undo_stack.pop(0)

    def _undo(self):
        if len(self._undo_stack) > 1:
            self._redo_stack.append(self._undo_stack.pop())
            self.roads = copy.deepcopy(self._undo_stack[-1])
            self._sel_road = self._sel_vert = None
            self._redraw()

    def _redo(self):
        if self._redo_stack:
            state = self._redo_stack.pop()
            self._undo_stack.append(state)
            self.roads = copy.deepcopy(state)
            self._sel_road = self._sel_vert = None
            self._redraw()

    def _clear(self):
        self.roads = []
        self._sel_road = self._sel_vert = None
        self._placing = False
        self._current_pts = []
        self._push_undo()
        self._redraw()
        self._status.config(text="Cleared")

    # ---- sampling mode -------------------------------------------------

    def _toggle_sample(self):
        self._sampling = not self._sampling
        if self._sampling:
            self._placing = False
            self._current_pts = []
            self._sample_btn.config(bg="#cc6600", text="Sampling...")
            self.cv.config(cursor="target")
            self._status.config(
                text="Click on roads to sample their color. "
                     "Click different road types for variety.")
        else:
            self._sample_btn.config(bg="#445577", text="1. Sample")
            self.cv.config(cursor="crosshair")
            self.cv.delete("sample")
            self._redraw()
            n = len(self._sampled_colors)
            self._status.config(text=f"{n} color(s) sampled — click '2. Detect'")

    # ---- tolerance / min length ----------------------------------------

    def _tol_down(self):
        self._tolerance = max(5, self._tolerance - 5)
        self._tol_lbl.config(text=str(self._tolerance))

    def _tol_up(self):
        self._tolerance = min(80, self._tolerance + 5)
        self._tol_lbl.config(text=str(self._tolerance))

    def _minlen_down(self):
        self._min_road_len = max(30, self._min_road_len - 30)
        self._minlen_lbl.config(text=str(self._min_road_len))

    def _minlen_up(self):
        self._min_road_len = min(600, self._min_road_len + 30)
        self._minlen_lbl.config(text=str(self._min_road_len))

    # ---- auto-detect ---------------------------------------------------

    def _auto_detect(self):
        if self._sampling:
            self._toggle_sample()

        if not self._sampled_colors:
            self._status.config(
                text="Click '1. Sample' first, then click on a few roads")
            return

        self._status.config(text="Detecting roads from sampled colors...")
        self.root.update()

        tol = self._tolerance
        combined = np.zeros((self.img_h, self.img_w), dtype=np.uint8)
        for h, s, v in self._sampled_colors:
            lo = np.array([max(0, h - tol // 2), max(0, s - tol), max(0, v - tol)],
                          dtype=np.uint8)
            hi = np.array([min(179, h + tol // 2), min(255, s + tol), min(255, v + tol)],
                          dtype=np.uint8)
            m = cv2.inRange(self._hsv, lo, hi)
            combined = cv2.bitwise_or(combined, m)

        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, k_open)
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, k_close)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            combined, connectivity=8)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] < 300:
                combined[labels == i] = 0

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            combined, connectivity=8)
        for i in range(1, num_labels):
            w = stats[i, cv2.CC_STAT_WIDTH]
            h = stats[i, cv2.CC_STAT_HEIGHT]
            area = stats[i, cv2.CC_STAT_AREA]
            solidity = area / max(w * h, 1)
            aspect = max(w, h) / max(min(w, h), 1)
            if solidity > 0.5 and aspect < 2.5:
                combined[labels == i] = 0

        skeleton = _skeletonize(combined)
        new_roads = _trace_skeleton_to_polylines(
            skeleton,
            min_length=self._min_road_len,
            simplify_epsilon=12,
        )

        if new_roads:
            self.roads.extend(new_roads)
            self._push_undo()
            self._redraw()
            self._status.config(
                text=f"Detected {len(new_roads)} road(s) — "
                     f"right-click to delete bad ones, adjust Tol/Min and re-detect")
        else:
            self._status.config(
                text="No roads found — try lower Tol or Min, or sample more colors")

    # ---- save ----------------------------------------------------------

    def _save(self):
        if not self.roads:
            self._status.config(text="No roads to save")
            return

        # Generate road mask
        mask = np.zeros((self.img_h, self.img_w), dtype=np.uint8)
        for road in self.roads:
            if len(road) < 2:
                continue
            pts = np.array(road, dtype=np.int32)
            cv2.polylines(mask, [pts], isClosed=False, color=255,
                          thickness=self.road_width)

        mask_name = os.path.splitext(os.path.basename(self.output_path))[0] + "_roads.png"
        mask_path = os.path.join(os.path.dirname(self.output_path), mask_name)
        cv2.imwrite(mask_path, mask)

        try:
            with open(self.output_path, "r") as f:
                config = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            config = {}

        config["waypoint_space"] = "ref_image"
        config["road_mask_file"] = mask_name
        config["road_polylines"] = [
            {"points": road, "width": self.road_width}
            for road in self.roads if len(road) >= 2
        ]

        # Generate route_segments: bearing + distance between consecutive points
        segments = []
        for road in self.roads:
            for i in range(len(road) - 1):
                x1, y1 = road[i]
                x2, y2 = road[i + 1]
                dx, dy = x2 - x1, y2 - y1
                bearing = math.degrees(math.atan2(dx, -dy)) % 360
                dist = math.hypot(dx, dy)
                segments.append({
                    "bearing": round(bearing, 1),
                    "distance_ref_px": round(dist, 1),
                })
        config["route_segments"] = segments

        with open(self.output_path, "w") as f:
            json.dump(config, f, indent=2)

        rpx = np.count_nonzero(mask)
        pct = rpx / mask.size * 100
        n = sum(1 for r in self.roads if len(r) >= 2)
        print(f"\nSaved {n} road(s) to {mask_path}")
        print(f"  Road coverage: {rpx:,} px ({pct:.1f}%)")
        print(f"  Route segments: {len(segments)}")
        print(f"  Config updated: {self.output_path}")

        self.root.destroy()


# ---- helpers -----------------------------------------------------------

def _pt_seg_dist(px, py, x1, y1, x2, y2):
    """Distance from point to line segment."""
    dx, dy = x2 - x1, y2 - y1
    if dx == 0 and dy == 0:
        return ((px - x1) ** 2 + (py - y1) ** 2) ** 0.5
    t = max(0, min(1, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)))
    return ((px - x1 - t * dx) ** 2 + (py - y1 - t * dy) ** 2) ** 0.5


def _skeletonize(mask):
    """Morphological thinning to 1-pixel wide skeleton."""
    skel = np.zeros_like(mask)
    elem = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    img = mask.copy()
    while True:
        eroded = cv2.erode(img, elem)
        temp = cv2.dilate(eroded, elem)
        temp = cv2.subtract(img, temp)
        skel = cv2.bitwise_or(skel, temp)
        img = eroded
        if cv2.countNonZero(img) == 0:
            break
    return skel


def _neighbor_count(skel, y, x):
    """Count 8-connected neighbors of a skeleton pixel."""
    h, w = skel.shape
    count = 0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and skel[ny, nx] > 0:
                count += 1
    return count


def _trace_skeleton_to_polylines(skeleton, min_length=100, simplify_epsilon=10):
    """Trace a skeleton image into polylines by following connected paths."""
    h, w = skeleton.shape
    visited = np.zeros_like(skeleton, dtype=bool)

    ys, xs = np.nonzero(skeleton)
    endpoints = []
    junctions = []
    for x, y in zip(xs, ys):
        nc = _neighbor_count(skeleton, y, x)
        if nc == 1:
            endpoints.append((x, y))
        elif nc >= 3:
            junctions.append((x, y))

    polylines = []

    def _trace_from(start_x, start_y):
        path = [(start_x, start_y)]
        visited[start_y, start_x] = True
        x, y = start_x, start_y
        while True:
            found = False
            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1),
                           (-1, -1), (-1, 1), (1, -1), (1, 1)]:
                nx, ny = x + dx, y + dy
                if (0 <= nx < w and 0 <= ny < h
                        and skeleton[ny, nx] > 0 and not visited[ny, nx]):
                    visited[ny, nx] = True
                    path.append((nx, ny))
                    x, y = nx, ny
                    found = True
                    break
            if not found:
                break
        return path

    for ex, ey in endpoints:
        if visited[ey, ex]:
            continue
        path = _trace_from(ex, ey)
        if len(path) >= min_length:
            polylines.append(path)

    for x, y in zip(xs, ys):
        if visited[y, x]:
            continue
        path = _trace_from(x, y)
        if len(path) >= min_length:
            polylines.append(path)

    result = []
    for path in polylines:
        pts = np.array(path, dtype=np.int32).reshape(-1, 1, 2)
        approx = cv2.approxPolyDP(pts, simplify_epsilon, closed=False)
        if len(approx) >= 2:
            simplified = [[int(p[0][0]), int(p[0][1])] for p in approx]
            result.append(simplified)

    return result


# ---- entry point -------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Road Editor for Squad Autopilot")
    parser.add_argument("--output", "-o", required=True, help="Map config JSON to update")
    args = parser.parse_args()

    try:
        with open(args.output, "r") as f:
            config = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        config = {}

    ref_image_path = config.get("map_image")
    if not ref_image_path:
        print(f"Error: '{args.output}' has no 'map_image' field.")
        sys.exit(1)

    ref_bgr = cv2.imread(ref_image_path)
    if ref_bgr is None:
        print(f"Error: could not load reference image: {ref_image_path}")
        sys.exit(1)

    existing_roads = None
    road_width = 12
    polys = config.get("road_polylines", [])
    if polys:
        existing_roads = [p["points"] for p in polys]
        road_width = polys[0].get("width", 12)
        print(f"Loaded {len(existing_roads)} existing road(s)")

    RoadEditor(ref_bgr, args.output, existing_roads, road_width)


if __name__ == "__main__":
    main()
