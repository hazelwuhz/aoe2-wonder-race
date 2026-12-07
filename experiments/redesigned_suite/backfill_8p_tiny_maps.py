#!/usr/bin/env python3
"""Backfill any missing 8-player Tiny FFA maps for a given seed (e.g. --seed 0 or --seed 1).

Automatically detects which of the 138 playable maps are missing in:
  C:\\Users\\hongz\\Games\\Age of Empires 2 DE\\76561198973821197\\resources\\_common\\scenario

For each missing map, cycles its first letter in the 'Random Map location' dropdown
until live OCR confirms the target map is selected, then generates and saves it using
clipboard paste (IME-proof) and adaptive screen/file polling.

Usage:
  python experiments/redesigned_suite/backfill_8p_tiny_maps.py --seed 0
  python experiments/redesigned_suite/backfill_8p_tiny_maps.py --seed 0 --list-only
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(r"C:\Users\hongz\.gemini\antigravity\scratch\aoe2-wonder-race-main")
sys.path.insert(0, str(REPO / "experiments" / "redesigned_suite"))
sys.path.insert(0, str(REPO / "tools"))

import export_8p_tiny_maps as exp  # noqa: E402
import import_scenarios as imp  # noqa: E402

BROKEN = {"br_battle_on_ice", "br_el_dorado", "br_fall_of_axum", "br_fall_of_rome", "br_majapahit_empire"}
PLAYABLE_138 = [m for m in imp.MAPS if m not in BROKEN]

# In-game display aliases for fuzzy OCR matching
DISPLAY_ALIASES = {
    "african_clearing": ["african clearing", "clearing african"],
    "fortified_clearing": ["fortified clearing", "clearing fortified"],
}


def find_missing_maps(seed: int, mode: str = "8p") -> list[str]:
    tag_glob = f"*1v1 seed {seed}.aoe2scenario" if mode == "1v1" else f"*8p ffa seed {seed}.aoe2scenario"
    tag_rx = rf"(.+)\s+1v1\s+seed\s+{seed}\.aoe2scenario" if mode == "1v1" else rf"(.+)\s+8p\s+ffa\s+seed\s+{seed}\.aoe2scenario"
    guard = "1v1" if mode == "1v1" else "8p"
    files = [fp for d in exp.all_scen_dirs() for fp in d.glob(tag_glob)]
    matched: set[str] = set()
    for fp in files:
        if fp.name.lower().count(guard) > 1 or fp.name.lower().count("seed") > 1 or fp.stat().st_size <= 1024:
            continue
        m = re.fullmatch(tag_rx, fp.name, re.I)
        if not m:
            continue
        raw = m.group(1).strip().lower().replace(" ", "_")
        if raw in PLAYABLE_138:
            matched.add(raw)
            continue
        # Check explicit aliases
        hit = False
        for canon, aliases in DISPLAY_ALIASES.items():
            if m.group(1).strip().lower() in aliases:
                matched.add(canon)
                hit = True
                break
        if not hit:
            close = difflib.get_close_matches(raw, PLAYABLE_138, n=1, cutoff=0.72)
            if close:
                matched.add(close[0])
    return sorted(set(PLAYABLE_138) - matched)


def names_match(ocr_text: str, canon_map: str) -> bool:
    if not ocr_text:
        return False
    target_disp = canon_map.replace("_", " ")
    candidates = [target_disp] + DISPLAY_ALIASES.get(canon_map, [])
    for c in candidates:
        if ocr_text == c or difflib.SequenceMatcher(None, ocr_text, c).ratio() >= 0.80:
            return True
    return False


def find_in_open_dropdown(canon_map: str) -> tuple[int, int] | None:
    """OCR the open tall dropdown popup (210, 230, 180x730) and return screen (x, y) of canon_map if visible."""
    import numpy as np
    from PIL import Image
    rx, ry, rw, rh = 210, 230, 180, 730
    if exp._OCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR
        exp._OCR_ENGINE = RapidOCR()
    img = exp.pyautogui.screenshot(region=(rx, ry, rw, rh))
    scale = 2
    img_big = img.resize((rw * scale, rh * scale), Image.Resampling.LANCZOS)
    result, _ = exp._OCR_ENGINE(np.array(img_big))
    if not result:
        return None
    for box, raw_text, _ in result:
        cleaned = re.sub(r"[^A-Za-z0-9 _\-']", "", raw_text).strip().lower()
        cleaned = re.sub(r"\s+", " ", cleaned)
        if names_match(cleaned, canon_map):
            cx = int(sum(pt[0] for pt in box) / 4.0 / scale) + rx
            cy = int(sum(pt[1] for pt in box) / 4.0 / scale) + ry
            return (cx, cy)
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--list-only", action="store_true", help="Only print missing maps without clicking")
    ap.add_argument("--gen-wait", type=float, default=10.0)
    args = ap.parse_args()

    missing = find_missing_maps(args.seed)
    print(f"Seed {args.seed}: {138 - len(missing)}/138 playable maps present; {len(missing)} missing:")
    for m in missing:
        print(f"  - {m}")
    if args.list_only or not missing:
        return 0

    c = json.loads(exp.CONFIG_PATH.read_text())["coords"]
    print("\nFocus AoE2:DE Scenario Editor (Map tab, Tiny, 8 Players) within 5 seconds! (Top-left = abort)")
    time.sleep(5.0)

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

    header_region = (700, 100, 500, 100)
    for idx, m in enumerate(missing, 1):
        disp = m.replace("_", " ")
        print(f"\n[{idx}/{len(missing)}] Seeking '{disp}' via direct dropdown OCR + mouse scroll...")
        click("map_tab", 0.45)

        found = False
        click("map_type_dropdown", 0.60)
        # First check currently visible list, then scroll to top and scan downward with mouse wheel
        pt = find_in_open_dropdown(m)
        if pt is None:
            exp.pyautogui.moveTo(300, 580, duration=0.1)
            for _ in range(12):
                exp.pyautogui.scroll(1200)
                time.sleep(0.05)
            time.sleep(0.25)
            for scroll_i in range(14):
                pt = find_in_open_dropdown(m)
                if pt is not None:
                    break
                exp.pyautogui.moveTo(300, 580, duration=0.05)
                exp.pyautogui.scroll(-600)
                time.sleep(0.30)

        if pt is not None:
            print(f"    Found '{disp}' at screen {pt} -> clicking directly!")
            exp.held_click(pt[0], pt[1], dry_run=False, hold_s=0.08, wait_s=0.50)
            found = True
        else:
            press_key("escape", 0.30)
            print(f"    [WARN] Could not locate '{disp}' in dropdown; skipping.")
            continue

        fname = f"{disp} 8p ffa seed {args.seed}"
        target = exp.SCEN_DIR / f"{fname}.aoe2scenario"
        before_mini = exp.pyautogui.screenshot(region=(1600, 880, 310, 190))
        click("generate_map_btn", 0.4)
        exp.wait_for_map_generated(before_mini, fallback_wait=args.gen_wait, max_wait=45.0)

        before_save = exp.pyautogui.screenshot(region=header_region)
        click("menu_btn", 0.5)
        click("save_as_btn", 0.4)
        exp.wait_for_region_change(header_region, before_save, fallback_wait=2.5, max_wait=35.0, label="Save dialog open")

        click("filename_box", 0.35)
        exp.pyautogui.hotkey("ctrl", "a")
        time.sleep(0.08)
        press_key("backspace", 0.08)
        subprocess.run(["clip"], input=fname.encode("utf-8"), check=False)
        time.sleep(0.06)
        exp.pyautogui.hotkey("ctrl", "v")
        time.sleep(0.35)

        save_snap = exp.pyautogui.screenshot(region=header_region)
        click("save_confirm_btn", 0.5)
        press_key("enter", 0.4)
        exp.wait_for_file_saved(target, save_snap, header_region, max_wait=35.0)
        print(f"    Saved -> {target.name}")

    print("\nBackfill complete!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
