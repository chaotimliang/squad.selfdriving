import threading
import tkinter as tk

# Win32 constants for transparent click-through window
try:
    import ctypes
    GWL_EXSTYLE = -20
    WS_EX_LAYERED = 0x80000
    WS_EX_TRANSPARENT = 0x20
    WS_EX_TOPMOST = 0x8
    _win32_available = True
except Exception:
    _win32_available = False


class Overlay:
    """Transparent always-on-top HUD overlay for autopilot status."""

    def __init__(self, x: int = 10, y: int = 400, width: int = 300, height: int = 300):
        self.x = x
        self.y = y
        self.width = width
        self.height = height

        self._root: tk.Tk | None = None
        self._label: tk.Label | None = None
        self._thread: threading.Thread | None = None
        self._running = False
        self._text = "Autopilot: OFF"

    def start(self):
        """Start the overlay in a separate thread."""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        """Stop and destroy the overlay."""
        self._running = False
        if self._root:
            try:
                self._root.after(0, self._root.destroy)
            except Exception:
                pass

    def update(self, active: bool, heading: float | None = None,
               target_bearing: float | None = None,
               heading_error: float | None = None,
               waypoint_label: str = "",
               dist_to_waypoint: float | None = None,
               dist_to_base: float | None = None,
               stuck: bool = False,
               recovering: bool = False,
               waypoint_count: int = 0,
               destination: tuple[float, float] | None = None):
        """Update the displayed information."""
        lines = []
        status = "ON" if active else "OFF"
        lines.append(f"Autopilot: {status}")
        if destination is not None:
            lines.append(f"Dest:      ({destination[0]:.0f}, {destination[1]:.0f})")
        lines.append(f"Heading:   {heading:.0f} deg" if heading is not None else "Heading:   ---")
        lines.append(f"Target:    {target_bearing:.0f} deg" if target_bearing is not None else "Target:    ---")
        lines.append(f"Error:     {heading_error:+.1f} deg" if heading_error is not None else "Error:     ---")
        lines.append(f"Waypoint:  {waypoint_label}")
        if waypoint_count > 0:
            lines.append(f"Route:     {waypoint_count} waypoints")
        if dist_to_waypoint is not None:
            lines.append(f"WP Dist:   {dist_to_waypoint:.0f}m")
        if dist_to_base is not None:
            lines.append(f"Base Dist: {dist_to_base:.0f}m")
        if stuck:
            lines.append("!! STUCK !!")
        if recovering:
            lines.append(">> RECOVERING <<")

        self._text = "\n".join(lines)

    def _run(self):
        """Main overlay thread."""
        self._root = tk.Tk()
        self._root.title("Squad Autopilot")
        self._root.geometry(f"{self.width}x{self.height}+{self.x}+{self.y}")
        self._root.overrideredirect(True)
        self._root.attributes("-topmost", True)
        self._root.attributes("-alpha", 0.7)
        self._root.configure(bg="black")

        # Make the window click-through on Windows
        if _win32_available:
            self._root.update_idletasks()
            hwnd = ctypes.windll.user32.GetParent(self._root.winfo_id())
            style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            style |= WS_EX_LAYERED | WS_EX_TRANSPARENT
            ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)

        self._label = tk.Label(
            self._root,
            text=self._text,
            font=("Consolas", 11),
            fg="#00ff00",
            bg="black",
            justify=tk.LEFT,
            anchor="nw",
            padx=8,
            pady=8,
        )
        self._label.pack(fill=tk.BOTH, expand=True)

        self._refresh()
        self._root.mainloop()

    def _refresh(self):
        """Periodically refresh the overlay text."""
        if not self._running:
            return
        if self._label:
            self._label.config(text=self._text)
        if self._root:
            self._root.after(100, self._refresh)
