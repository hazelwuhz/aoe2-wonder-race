#!/usr/bin/env python3
"""Windows GUI Automation: Export 8-Player Tiny (120x120) Maps in Reverse Alphabetical Order (Seed 0).

Run this directly in your own Windows PowerShell / Terminal while Age of Empires II: DE
is open in Editors -> Scenario Editor -> Map tab (set Map Size = Tiny (2 player), Players = 8):

  1. Calibrate once (30s):
       python experiments/redesigned_suite/export_8p_tiny_reverse.py --calibrate
  2. Export all 138 playable maps in reverse alphabetical order (seed 0, auto-resumes):
       python experiments/redesigned_suite/export_8p_tiny_reverse.py

Safety: Move mouse to top-left corner (0, 0) at any time to abort immediately.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

# Ensure consistent physical pixel coordinates regardless of Windows DPI scaling
try:
    ctypes.windll.user32.SetProcessDPIAware()
except Exception:
    pass

import pyautogui
try:
    import pydirectinput as pdi
    pdi.FAILSAFE = True
    pdi.PAUSE = 0.05
except ImportError:
    pdi = None

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.15

REPO = Path(r"C:\Users\hongz\.gemini\antigravity\scratch\aoe2-wonder-race-main")
AOE_BASE = Path(r"C:\Users\hongz\Games\Age of Empires 2 DE")
SCEN_DIR = Path(r"C:\Users\hongz\Games\Age of Empires 2 DE\76561198973821197\resources\_common\scenario")
CONFIG_PATH = Path(__file__).with_name("editor_8p_tiny_coords.json")


def all_scen_dirs() -> list[Path]:
    dirs = [p / "resources" / "_common" / "scenario" for p in sorted(AOE_BASE.iterdir()) if p.is_dir() and p.name != "0"]
    dirs = [d for d in dirs if d.is_dir()]
    for sub in ("scenarios_8p_tiny", "scenarios_1v1_tiny"):
        arch = REPO / "experiments" / "redesigned_suite" / sub
        if arch.is_dir():
            dirs.append(arch)
    return dirs or [SCEN_DIR]


def find_scenario_file(filename: str) -> Path | None:
    for d in all_scen_dirs():
        p = d / filename
        if p.is_file() and p.stat().st_size > 1024:
            return p
    return None

# All 138 playable maps (excluding 5 broken br_* Battle Royale maps), in REVERSE alphabetical order
BROKEN = {"br_battle_on_ice", "br_el_dorado", "br_fall_of_axum", "br_fall_of_rome", "br_majapahit_empire"}


def load_maps_reverse() -> list[str]:
    sys.path.insert(0, str(REPO / "tools"))
    import import_scenarios as imp  # type: ignore
    return [m for m in reversed(imp.MAPS) if m not in BROKEN]


CALIBRATION_STEPS = [
    ("map_tab", "Top toolbar -> 'Map' tab"),
    ("map_type_dropdown", "Map tab -> 'Random Map location' dropdown"),
    ("generate_map_btn", "Map tab -> 'Generate Map' button"),
    ("menu_btn", "Top-right red 'Menu' button"),
    ("save_as_btn", "Menu popup -> 'Save As' button"),
    ("filename_box", "Save dialog -> Filename text box"),
    ("save_confirm_btn", "Save dialog -> 'Save' / 'OK' button"),
]


def calibrate(force_all: bool = False) -> None:
    print("\n=== AoE2:DE Scenario Editor Calibration (8 Players, Tiny Map) ===")
    coords = {}
    if CONFIG_PATH.is_file() and not force_all:
        coords = json.loads(CONFIG_PATH.read_text()).get("coords", {})
    missing = [(k, d) for k, d in CALIBRATION_STEPS if k not in coords]
    if not missing:
        print(f"All {len(CALIBRATION_STEPS)} coordinates are already calibrated in {CONFIG_PATH}!")
        return
    print(f"Keeping {len(coords)} already-calibrated buttons; only asking for {len(missing)} missing button(s):")
    for key, desc in missing:
        input(f"  Hover mouse over [{desc}] and press ENTER... ")
        x, y = pyautogui.position()
        coords[key] = [int(x), int(y)]
        print(f"    Recorded {key} = ({x}, {y})")
    CONFIG_PATH.write_text(json.dumps({"screen_size": list(pyautogui.size()), "coords": coords}, indent=2))
    print(f"\nSaved calibration to {CONFIG_PATH}\n")


_OCR_ENGINE = None


def read_map_dropdown_text() -> str:
    """Capture and OCR the 'Random Map location' dropdown box (210, 963, 185x32)."""
    global _OCR_ENGINE
    from PIL import Image
    import numpy as np
    import re
    if _OCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR
        _OCR_ENGINE = RapidOCR()
    img = pyautogui.screenshot(region=(210, 963, 185, 32))
    # Upscale 3x for crisp UI font recognition
    img_big = img.resize((img.width * 3, img.height * 3), Image.Resampling.LANCZOS)
    result, _ = _OCR_ENGINE(np.array(img_big))
    if not result:
        return ""
    raw = " ".join(item[1] for item in result).strip()
    cleaned = re.sub(r"[^A-Za-z0-9 _\-']", "", raw).strip().lower()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def wait_for_region_change(region: tuple[int, int, int, int], before_img, fallback_wait: float = 2.0, max_wait: float = 35.0, label: str = "UI") -> None:
    """Poll a screen region (x, y, w, h) until it changes from before_img and stabilizes."""
    from PIL import ImageChops, ImageStat
    if before_img is None or max(ImageStat.Stat(before_img).mean) < 5.0:
        time.sleep(fallback_wait)
        return
    t0 = time.time()
    changed = False
    prev = before_img
    stable_hits = 0
    time.sleep(0.5)
    while time.time() - t0 < max_wait:
        cur = pyautogui.screenshot(region=region)
        diff_before = sum(ImageStat.Stat(ImageChops.difference(cur, before_img)).mean)
        diff_prev = sum(ImageStat.Stat(ImageChops.difference(cur, prev)).mean)
        if diff_before > 3.0:
            changed = True
        if changed and diff_prev < 0.8:
            stable_hits += 1
            if stable_hits >= 2:
                time.sleep(0.35)
                return
        else:
            stable_hits = 0
        prev = cur
        time.sleep(0.4)
    print(f"    [warn] {label} poll timed out after {max_wait:.0f}s; continuing.")


def wait_for_file_saved(target: Path, save_header_before, header_region: tuple[int, int, int, int], max_wait: float = 35.0) -> None:
    """Wait until target .aoe2scenario exists on disk (>1 KB) and Save dialog closes."""
    t0 = time.time()
    while time.time() - t0 < max_wait:
        if target.is_file() and target.stat().st_size > 1024:
            # Wait briefly for file write + Save dialog to dismiss
            wait_for_region_change(header_region, save_header_before, fallback_wait=1.2, max_wait=15.0, label="Save dialog close")
            return
        time.sleep(0.4)
    print(f"    [warn] File {target.name} not detected within {max_wait:.0f}s.")


def wait_for_map_generated(before_img, fallback_wait: float = 10.0, max_wait: float = 45.0) -> None:
    """Poll the bottom-right minimap until it changes from before_img and stabilizes."""
    wait_for_region_change((1600, 880, 310, 190), before_img, fallback_wait=fallback_wait, max_wait=max_wait, label="Map generation")


def held_click(x: int, y: int, dry_run: bool = False, hold_s: float = 0.08, wait_s: float = 0.5) -> None:
    """Move to (x, y) and perform a frame-safe held click (AoE2:DE drops 0ms clicks)."""
    if dry_run:
        pyautogui.moveTo(x, y, duration=0.2)
        time.sleep(wait_s)
        return
    if pdi is not None:
        pdi.moveTo(x, y)
        time.sleep(0.10)
        pdi.mouseDown()
        time.sleep(hold_s)
        pdi.mouseUp()
    else:
        pyautogui.moveTo(x, y, duration=0.12)
        time.sleep(0.10)
        pyautogui.mouseDown(x, y)
        time.sleep(hold_s)
        pyautogui.mouseUp(x, y)
    time.sleep(wait_s)


def run_export(seed: int, gen_wait: float, dry_run: bool, limit: int, test_click: bool = False, direction: str = "up") -> None:
    if not CONFIG_PATH.is_file():
        print(f"Missing {CONFIG_PATH}. Run with --calibrate first.", file=sys.stderr)
        sys.exit(1)
    c = json.loads(CONFIG_PATH.read_text())["coords"]
    maps = load_maps_reverse()
    if limit > 0:
        maps = maps[:limit]

    print(f"Using {'pydirectinput (DirectX SendInput)' if pdi else 'pyautogui'} with 80ms held clicks.")
    print("Focus AoE2:DE Scenario Editor within 5 seconds! (Top-left corner = emergency abort)")
    time.sleep(5.0)

    def click(key: str, wait: float = 0.5):
        x, y = c[key]
        held_click(int(x), int(y), dry_run=dry_run, hold_s=0.08, wait_s=wait)

    if test_click:
        print("Testing click on map_tab then map_type_dropdown...")
        click("map_tab", 0.6)
        click("map_type_dropdown", 1.0)
        print("Done test_click! Verify that the Map Type dropdown opened in AoE2:DE.")
        return

    print(f"Exporting maps (8-player Tiny, seed {seed}) in reverse alphabetical order with LIVE ON-SCREEN OCR verification...")
    print("Filename will ALWAYS match the actual map name read from the 'Random Map location' box.")

    def press_key(k: str, wait: float = 0.25):
        if not dry_run:
            if pdi is not None:
                pdi.keyDown(k)
                time.sleep(0.06)
                pdi.keyUp(k)
            else:
                pyautogui.keyDown(k)
                time.sleep(0.06)
                pyautogui.keyUp(k)
        time.sleep(wait)

    max_steps = limit if limit > 0 else 160
    prev_seen = ""
    for step_i in range(1, max_steps + 1):
        click("map_tab", 0.45)
        cur_name = read_map_dropdown_text() if not dry_run else f"dry_{step_i}"
        # If this is step > 1, step Up and VERIFY the on-screen map name actually changed!
        if step_i > 1 or (cur_name and (SCEN_DIR / f"{cur_name} 8p ffa seed {seed}.aoe2scenario").is_file()):
            moved = False
            for attempt in range(4):
                click("map_type_dropdown", 0.65)
                press_key(direction, 0.35)
                press_key("enter", 0.50)
                new_name = read_map_dropdown_text() if not dry_run else f"dry_{step_i}"
                if new_name and new_name != cur_name and new_name != prev_seen:
                    cur_name = new_name
                    moved = True
                    break
                print(f"    [retry {attempt+1}/4] Dropdown still shows '{new_name}' (prev '{cur_name}'); retrying {direction}...")
            if not moved:
                print(f"  Reached top of map list (stuck on '{cur_name}') — stopping cleanly!")
                break

        if not cur_name:
            print(f"  [WARN] Could not OCR map name at step {step_i}; stopping to avoid mislabeling.")
            break

        prev_seen = cur_name
        fname = f"{cur_name} 8p ffa seed {seed}"
        target = SCEN_DIR / f"{fname}.aoe2scenario"
        if target.is_file() and not dry_run:
            print(f"  [{step_i}] On-screen='{cur_name}' -> already saved ({target.name}), advancing Up...")
            continue
        print(f"  [{step_i}] Verified on-screen='{cur_name}' -> generating & saving '{fname}.aoe2scenario'")
        before_mini = None if dry_run else pyautogui.screenshot(region=(1600, 880, 310, 190))
        click("generate_map_btn", 0.4)
        if not dry_run:
            wait_for_map_generated(before_mini, fallback_wait=max(gen_wait, 10.0), max_wait=45.0)
        header_region = (700, 100, 500, 100)
        before_save_open = None if dry_run else pyautogui.screenshot(region=header_region)
        click("menu_btn", 0.5)
        click("save_as_btn", 0.4)
        if not dry_run:
            wait_for_region_change(header_region, before_save_open, fallback_wait=2.5, max_wait=35.0, label="Save dialog open")
        click("filename_box", 0.35)
        if not dry_run:
            # Select all, delete, and paste via clipboard (instant and IME-proof)
            pyautogui.hotkey("ctrl", "a")
            time.sleep(0.08)
            press_key("backspace", 0.08)
            import subprocess
            subprocess.run(["clip"], input=fname.encode("utf-8"), check=False)
            time.sleep(0.06)
            pyautogui.hotkey("ctrl", "v")
            time.sleep(0.35)
        save_open_snap = None if dry_run else pyautogui.screenshot(region=header_region)
        click("save_confirm_btn", 0.5)
        press_key("enter", 0.4)
        if not dry_run:
            wait_for_file_saved(target, save_open_snap, header_region, max_wait=35.0)

    print(f"\nDone! Saved maps are in: {SCEN_DIR}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--test-click", action="store_true", help="Test clicking map_tab and map_type_dropdown only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--direction", choices=("up", "down"), default="up", help="Dropdown arrow direction (up=Z->A, down=A->Z)")
    ap.add_argument("--gen-wait", type=float, default=3.5)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if args.calibrate:
        calibrate()
    else:
        run_export(args.seed, args.gen_wait, args.dry_run, args.limit, test_click=args.test_click, direction=args.direction)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
