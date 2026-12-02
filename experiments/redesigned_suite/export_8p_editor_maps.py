#!/usr/bin/env python3
"""Windows GUI Automation Script: Batch Export 8-Player Maps from Age of Empires II: DE Scenario Editor.

Purpose:
  Automates clicking through the commercial Age of Empires II: Definitive Edition Scenario Editor
  on Windows to generate genuine 8-player (Giant 240x240 or Ludicrous/Large 220x220) random maps
  and save them as `.aoe2scenario` files so `tools/import_scenarios.py` can extract authentic
  8-player terrain, starting positions, trees, mines, animals, relics, and walls.

Requirements (Windows):
  pip install pyautogui pillow

Quick Start:
  1. Launch Age of Empires II: Definitive Edition in Windowed or Borderless Fullscreen mode
     and navigate to: Main Menu -> Editors -> Scenario Editor -> Map tab.
  2. Set Map Size to "Giant (8 players)" (or "Normal/Large" as desired) and Players = 8.
  3. Run calibration ONCE to record exact button coordinates for your screen resolution/DPI:
       python export_8p_editor_maps.py --calibrate
  4. Test with a dry run (moves mouse without clicking):
       python export_8p_editor_maps.py --dry-run --maps arabia oasis --seeds 1
  5. Run the real batch export:
       python export_8p_editor_maps.py --seeds 3

Safety:
  - PyAutoGUI failsafe is ENABLED: slam the mouse pointer to the top-left corner (0, 0)
    at any time to abort immediately.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

try:
    import pyautogui
except ImportError:
    print("ERROR: pyautogui is not installed. Run: pip install pyautogui pillow", file=sys.stderr)
    sys.exit(1)

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.25

CONFIG_PATH = Path(__file__).with_name("editor_8p_ui_coords.json")

# Priority 12-map 8-player set covering open land, closed/walled, hybrid water, island,
# central-gold, and nomad archetypes (all present in our 138-map 1p/2p Scenario Editor cache).
DEFAULT_8P_MAPS = [
    "arabia",
    "arena",
    "black_forest",
    "city_of_lakes",
    "fortress",
    "gold_rush",
    "islands",
    "meadow",
    "migration",
    "nomad",
    "oasis",
    "scandinavia",
]

CALIBRATION_STEPS = [
    ("map_tab", "Top toolbar -> 'Map' tab"),
    ("map_style_dropdown", "Map tab -> 'Map Style' dropdown (select 'Random Map')"),
    ("map_type_dropdown", "Map tab -> 'Map Type / Location' dropdown"),
    ("map_size_dropdown", "Map tab -> 'Map Size' dropdown (verify 'Giant (8 player)' / 240x240)"),
    ("players_dropdown", "Players tab or Map panel -> 'Number of Players = 8'"),
    ("generate_map_btn", "Map tab -> 'Generate Map' button"),
    ("menu_btn", "Top-right Menu / Gear button (or use Ctrl+S shortcut)"),
    ("save_as_btn", "Menu -> 'Save As' button"),
    ("filename_box", "Save Scenario dialog -> Filename text input box"),
    ("save_confirm_btn", "Save Scenario dialog -> 'Save' / 'OK' button"),
    ("overwrite_yes_btn", "Optional Overwrite confirmation -> 'Yes' button (click safe neutral spot if unused)"),
]


def calibrate():
    print("\n=== Age of Empires II: DE Scenario Editor Coordinate Calibration ===")
    print("Keep AoE II: DE Scenario Editor open on your primary monitor.")
    print("For each UI element below, hover your mouse over it and press ENTER in this terminal.\n")
    coords = {}
    for key, desc in CALIBRATION_STEPS:
        input(f"  Hover over [{desc}] and press ENTER... ")
        x, y = pyautogui.position()
        coords[key] = [int(x), int(y)]
        print(f"    Recorded {key} = ({x}, {y})")
    CONFIG_PATH.write_text(json.dumps({"screen_size": list(pyautogui.size()), "coords": coords}, indent=2))
    print(f"\nSaved calibration to: {CONFIG_PATH}\n")


def click_or_move(pt, dry_run: bool, label: str, sleep_s: float = 0.6):
    x, y = pt
    print(f"    -> {'[DRY-RUN MOVE]' if dry_run else '[CLICK]'} {label} at ({x}, {y})")
    if dry_run:
        pyautogui.moveTo(x, y, duration=0.2)
    else:
        pyautogui.click(x, y)
    time.sleep(sleep_s)


def export_batch(maps: list[str], seeds: int, prefix: str, gen_wait: float, dry_run: bool, use_ctrl_s: bool):
    if not CONFIG_PATH.exists():
        print(f"ERROR: Missing calibration file {CONFIG_PATH}. Run with --calibrate first.", file=sys.stderr)
        sys.exit(1)

    cfg = json.loads(CONFIG_PATH.read_text())
    c = cfg["coords"]
    print(f"\nStarting 8-player Scenario Editor batch export ({len(maps)} maps x {seeds} seeds = {len(maps)*seeds} files)")
    print("Switch focus to the AoE II: DE Scenario Editor window within 5 seconds! (Top-left corner = emergency abort)")
    time.sleep(5.0)

    total = len(maps) * seeds
    idx = 0
    for map_name in maps:
        display_query = map_name.replace("_", " ")
        print(f"\n=== Map: {map_name} ('{display_query}') ===")
        # Select Map tab and pick map from Map Type dropdown by typing its name
        click_or_move(c["map_tab"], dry_run, "Map tab", 0.5)
        click_or_move(c["map_type_dropdown"], dry_run, "Map Type dropdown", 0.5)
        if not dry_run:
            pyautogui.write(display_query, interval=0.04)
            time.sleep(0.3)
            pyautogui.press("enter")
            time.sleep(0.5)

        for seed_i in range(seeds):
            idx += 1
            fname = f"{prefix}_{map_name}_seed{seed_i}"
            print(f"  [{idx}/{total}] Generating & saving: {fname}.aoe2scenario")
            click_or_move(c["generate_map_btn"], dry_run, "Generate Map", gen_wait)

            if use_ctrl_s:
                print("    -> Pressing Ctrl+S to open Save dialog")
                if not dry_run:
                    pyautogui.hotkey("ctrl", "s")
                    time.sleep(0.8)
            else:
                click_or_move(c["menu_btn"], dry_run, "Menu", 0.6)
                click_or_move(c["save_as_btn"], dry_run, "Save As", 0.8)

            click_or_move(c["filename_box"], dry_run, "Filename input", 0.4)
            if not dry_run:
                pyautogui.hotkey("ctrl", "a")
                pyautogui.press("backspace")
                pyautogui.write(fname, interval=0.03)
                time.sleep(0.3)

            click_or_move(c["save_confirm_btn"], dry_run, "Save Confirm", 1.2)
            # Dismiss potential overwrite dialog gracefully if filename already existed
            if not dry_run:
                pyautogui.press("enter")
                time.sleep(0.6)

    print("\nBatch export complete! Check your AoE II: DE scenario folder:")
    print(r"  C:\Users\<YOU>\Games\Age of Empires 2 DE\<STEAM_ID>\resources\_common\scenario")


def main():
    ap = argparse.ArgumentParser(description="Batch export 8-player maps from AoE II: DE Scenario Editor on Windows.")
    ap.add_argument("--calibrate", action="store_true", help="Interactively record Scenario Editor button coordinates.")
    ap.add_argument("--maps", nargs="+", default=DEFAULT_8P_MAPS, help="List of canonical map names to export.")
    ap.add_argument("--seeds", type=int, default=3, help="Number of random seeds to generate per map (default: 3).")
    ap.add_argument("--prefix", default="8p", help="Output filename prefix (default: 8p -> 8p_<map>_seed<k>.aoe2scenario).")
    ap.add_argument("--gen-wait", type=float, default=2.8, help="Seconds to wait after clicking Generate Map (default: 2.8).")
    ap.add_argument("--use-ctrl-s", action="store_true", help="Use Ctrl+S instead of clicking Menu -> Save As.")
    ap.add_argument("--dry-run", action="store_true", help="Move mouse without clicking or typing to verify calibration.")
    args = ap.parse_args()

    if args.calibrate:
        calibrate()
    else:
        export_batch(args.maps, args.seeds, args.prefix, args.gen_wait, args.dry_run, args.use_ctrl_s)


if __name__ == "__main__":
    main()
