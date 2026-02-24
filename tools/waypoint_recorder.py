"""Waypoint Recorder — Drive a route manually and record waypoints.

Usage:
    python -m tools.waypoint_recorder --output config/maps/jensens_range.json

Controls:
    F9  = Record a waypoint at current position (opens map briefly)
    F10 = Save all waypoints to file and exit
    F11 = Undo last waypoint

Run this while driving the route you want the autopilot to follow.
It will open the map briefly each time to read your position.
"""

import argparse
import json
import sys
import time

import keyboard

sys.path.insert(0, ".")
from src.capture import grab_full
from src.map_reader import MapReader


def main():
    parser = argparse.ArgumentParser(description="Record waypoints for Squad Autopilot")
    parser.add_argument("--output", "-o", required=True, help="Output JSON file path")
    parser.add_argument("--map-name", "-m", default="Unknown Map", help="Map name")
    args = parser.parse_args()

    map_reader = MapReader()
    waypoints: list[dict] = []
    wp_id = 1
    running = True

    print("=== Squad Waypoint Recorder ===")
    print(f"Output: {args.output}")
    print(f"Map: {args.map_name}")
    print()
    print("Controls:")
    print("  F9  = Record waypoint at current position")
    print("  F10 = Save and exit")
    print("  F11 = Undo last waypoint")
    print()
    print("Drive to your starting position and press F9 to begin recording.")
    print()

    def record_waypoint():
        nonlocal wp_id
        print("Reading map...", end=" ", flush=True)
        pos, heading = map_reader.open_map_and_read(grab_full)
        if pos is None:
            print("FAILED - could not detect position. Try again.")
            return

        label = f"Waypoint {wp_id}"
        waypoint = {
            "id": wp_id,
            "pos": [round(pos[0], 1), round(pos[1], 1)],
            "label": label,
        }
        waypoints.append(waypoint)
        print(f"OK - #{wp_id} at ({pos[0]:.1f}, {pos[1]:.1f})")
        wp_id += 1

    def undo_waypoint():
        nonlocal wp_id
        if waypoints:
            removed = waypoints.pop()
            wp_id -= 1
            print(f"Removed waypoint #{removed['id']}")
        else:
            print("No waypoints to undo.")

    def save_and_exit():
        nonlocal running
        if not waypoints:
            print("No waypoints recorded. Exiting without saving.")
            running = False
            return

        data = {
            "map_name": args.map_name,
            "base_position": waypoints[-1]["pos"],
            "waypoints": waypoints,
        }

        with open(args.output, "w") as f:
            json.dump(data, f, indent=2)

        print(f"\nSaved {len(waypoints)} waypoints to {args.output}")
        running = False

    keyboard.add_hotkey("f9", record_waypoint, suppress=True)
    keyboard.add_hotkey("f10", save_and_exit, suppress=True)
    keyboard.add_hotkey("f11", undo_waypoint, suppress=True)

    while running:
        time.sleep(0.1)

    print("Done.")


if __name__ == "__main__":
    main()
