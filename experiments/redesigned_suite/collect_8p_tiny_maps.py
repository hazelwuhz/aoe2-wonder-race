#!/usr/bin/env python3
"""Unified 8-Player Tiny FFA Map Collector & Multi-Seed Backfiller.

Automatically processes seeds in order (default: --seeds 0 1 2):
  1. Scans scenario/ for each seed and finds which of the 138 playable maps are missing.
  2. Backfills / collects ONLY missing maps using direct dropdown OCR + mouse-wheel scroll
     + pinpoint clicking (no arrow-key drift, no letter cycling).
  3. Pastes filenames via clipboard (Ctrl+A -> Backspace -> Ctrl+V, IME-proof) and polls
     adaptively for map generation, Save dialog open, and file write completion.
  4. Automatically advances to the next seed once the current seed is complete.

Usage:
  python experiments/redesigned_suite/collect_8p_tiny_maps.py --seeds 0 1 2
  python experiments/redesigned_suite/collect_8p_tiny_maps.py --seeds 0 1 2 --status-only
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(r"C:\Users\hongz\.gemini\antigravity\scratch\aoe2-wonder-race-main")
sys.path.insert(0, str(REPO / "experiments" / "redesigned_suite"))
sys.path.insert(0, str(REPO / "tools"))

import export_8p_tiny_maps as exp  # noqa: E402
import backfill_8p_tiny_maps as bf  # noqa: E402


def collect_seed(seed: int, c: dict, gen_wait: float) -> None:
    missing = bf.find_missing_maps(seed)
    print(f"\n=== Seed {seed}: {138 - len(missing)}/138 playable maps present | {len(missing)} to collect ===")
    if not missing:
        print(f"Seed {seed} is already complete (138/138)!")
        return

    def click(key: str, wait: float = 0.45):
        x, y = c[key]
        exp.held_click(int(x), int(y), dry_run=False, hold_s=0.08, wait_s=wait)

    def press_key(k: str, wait: float = 0.25):
        if exp.pdi is not None:
            exp.pdi.keyDown(k)
            time.sleep(0.06)
            exp.pdi.keyUp(k)
        else:
            exp.pyautogui.keyDown(k)
            time.sleep(0.06)
            exp.pyautogui.keyUp(k)
        time.sleep(wait)

    def clear_text_box(n_chars: int = 75):
        """Clear an AoE2:DE DirectX text box reliably.

        Note: pydirectinput maps 'end' to Numpad-1 when NumLock is on, so we use
        pyautogui's VK_END (extended key) + 22ms held Backspaces (1 frame+ at 60fps).
        """
        exp.pyautogui.keyDown("end")
        time.sleep(0.04)
        exp.pyautogui.keyUp("end")
        time.sleep(0.04)
        for _ in range(n_chars):
            if exp.pdi is not None:
                exp.pdi.keyDown("backspace")
                time.sleep(0.022)
                exp.pdi.keyUp("backspace")
            else:
                exp.pyautogui.keyDown("backspace")
                time.sleep(0.022)
                exp.pyautogui.keyUp("backspace")
        time.sleep(0.06)

    header_region = (700, 100, 500, 100)
    # Set explicit integer seed in the bottom-left 'Seed' box (click right side 95, 1033)
    click("map_tab", 0.45)
    exp.held_click(95, 1033, dry_run=False, hold_s=0.08, wait_s=0.25)
    clear_text_box(18)
    subprocess.run(["clip"], input=str(seed).encode("utf-8"), check=False)
    time.sleep(0.06)
    exp.pyautogui.hotkey("ctrl", "v")
    time.sleep(0.15)
    press_key("enter", 0.25)
    print(f"  Set UI Seed box = {seed}")

    for idx, m in enumerate(missing, 1):
        disp = m.replace("_", " ")
        fname = f"{disp} 8p ffa seed {seed}"
        target = exp.SCEN_DIR / f"{fname}.aoe2scenario"
        if target.is_file():
            continue

        print(f"  [Seed {seed} | {idx}/{len(missing)}] Seeking '{disp}'...")
        click("map_tab", 0.45)
        click("map_type_dropdown", 0.60)

        # Check current viewport first; if not visible, scroll to top and scan down
        pt = bf.find_in_open_dropdown(m)
        if pt is None:
            exp.pyautogui.moveTo(300, 580, duration=0.08)
            for _ in range(12):
                exp.pyautogui.scroll(1200)
                time.sleep(0.04)
            time.sleep(0.20)
            for _ in range(15):
                pt = bf.find_in_open_dropdown(m)
                if pt is not None:
                    break
                exp.pyautogui.moveTo(300, 580, duration=0.04)
                exp.pyautogui.scroll(-600)
                time.sleep(0.28)

        if pt is None:
            press_key("escape", 0.25)
            print(f"    [WARN] Could not find '{disp}' in dropdown; skipping.")
            continue

        print(f"    Clicking '{disp}' at {pt}...")
        exp.held_click(pt[0], pt[1], dry_run=False, hold_s=0.08, wait_s=0.45)

        before_mini = exp.pyautogui.screenshot(region=(1600, 880, 310, 190))
        click("generate_map_btn", 0.4)
        exp.wait_for_map_generated(before_mini, fallback_wait=gen_wait, max_wait=45.0)

        before_save = exp.pyautogui.screenshot(region=header_region)
        click("menu_btn", 0.5)
        click("save_as_btn", 0.4)
        exp.wait_for_region_change(header_region, before_save, fallback_wait=2.5, max_wait=35.0, label="Save dialog open")

        # Click far-right of File Name box and clear up to 75 chars
        fx, fy = int(c["filename_box"][0]), int(c["filename_box"][1])
        exp.held_click(min(595, fx + 15), fy, dry_run=False, hold_s=0.08, wait_s=0.25)
        clear_text_box(75)
        subprocess.run(["clip"], input=fname.encode("utf-8"), check=False)
        time.sleep(0.06)
        exp.pyautogui.hotkey("ctrl", "v")
        time.sleep(0.35)

        save_snap = exp.pyautogui.screenshot(region=header_region)
        click("save_confirm_btn", 0.5)
        press_key("enter", 0.4)
        exp.wait_for_file_saved(target, save_snap, header_region, max_wait=35.0)
        if not target.is_file():
            # Click the red 'Back' button (405, 925) to reliably exit the Save Scenario screen
            exp.held_click(405, 925, dry_run=False, hold_s=0.08, wait_s=0.8)
        print(f"    Saved -> {target.name}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="Seeds to backfill/collect in order")
    ap.add_argument("--status-only", action="store_true", help="Print completion status per seed without clicking")
    ap.add_argument("--gen-wait", type=float, default=10.0)
    args = ap.parse_args()

    if args.status_only:
        for s in args.seeds:
            missing = bf.find_missing_maps(s)
            print(f"Seed {s}: {138 - len(missing)}/138 complete ({len(missing)} missing)")
        return 0

    c = json.loads(exp.CONFIG_PATH.read_text())["coords"]
    print(f"Will backfill & collect seeds {args.seeds} in order.")
    print("Focus AoE2:DE Scenario Editor (Map tab, Tiny, 8 Players, dropdown closed) within 5 seconds! (Top-left = abort)")
    time.sleep(5.0)

    for s in args.seeds:
        collect_seed(s, c, args.gen_wait)
    print("\nAll requested seeds processed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
