#!/usr/bin/env python3
"""Ultra-Fast Screen-Polled 8-Player Tiny FFA Map Collector (Zero-DBNet CRNN + ImageGrab).

Benchmarked latencies on this machine:
  - Full-desktop pyautogui.screenshot(): 232ms  -> replaced with PIL.ImageGrab.grab(bbox): 48ms (5x faster)
  - Full-dropdown RapidOCR DBNet pass:  5,980ms -> replaced with 21px row-grid CRNN (use_det=False): 125ms (48x faster)

Seeking any map in the 143-map dropdown now takes ~0.35s (in-viewport) to ~0.9s (cross-alphabet jump).

Usage:
  python experiments/redesigned_suite/collect_8p_tiny_maps.py --seeds 0 1 2
  python experiments/redesigned_suite/collect_8p_tiny_maps.py --seeds 0 1 2 --status-only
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

import numpy as np
from PIL import Image, ImageChops, ImageGrab, ImageStat

REPO = Path(r"C:\Users\hongz\.gemini\antigravity\scratch\aoe2-wonder-race-main")
sys.path.insert(0, str(REPO / "experiments" / "redesigned_suite"))
sys.path.insert(0, str(REPO / "tools"))

import export_8p_tiny_maps as exp  # noqa: E402
import backfill_8p_tiny_maps as bf  # noqa: E402
import import_scenarios as imp  # noqa: E402

_CACHED_SAVE_AS_XY: tuple[int, int] | None = None

# Full 143-map in-dropdown list (including br_* maps so row offsets stay exact)
ALL_DD_MAPS: list[str] = list(imp.MAPS)
COMPACT_TO_IDX: dict[str, int] = {re.sub(r"[^a-z0-9]", "", m.lower()): i for i, m in enumerate(ALL_DD_MAPS)}

# Dropdown geometry in 1920x1080: 35 rows, row r center at y = 239 + r * 21
DD_X0, DD_Y0, DD_W, DD_ROW_H, DD_N_ROWS = 214, 229, 162, 21, 35


def _ensure_ocr():
    if exp._OCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR
        exp._OCR_ENGINE = RapidOCR()
        # Warm up CRNN session once so first live call is ~125ms
        _ = exp._OCR_ENGINE(np.zeros((32, 240, 3), dtype=np.uint8), use_det=False, use_cls=False)
    return exp._OCR_ENGINE


def grab_region(x: int, y: int, w: int, h: int) -> Image.Image:
    """Fast Win32 bbox BitBlt (~45ms vs 232ms for full-screen pyautogui.screenshot)."""
    return ImageGrab.grab(bbox=(int(x), int(y), int(x + w), int(y + h)))


def ocr_line_fast(img: Image.Image) -> str:
    """Run CRNN text recognition ONLY (use_det=False, use_cls=False): ~125ms vs 5,980ms DBNet."""
    ocr = _ensure_ocr()
    res, _ = ocr(np.array(img), use_det=False, use_cls=False)
    if not res:
        return ""
    # RapidOCR use_det=False returns [[text, score]] or [[box, text, score]] depending on version
    first = res[0]
    txt = first[1] if len(first) >= 2 and isinstance(first[1], str) else str(first[0])
    return txt.strip()


def _compact(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def match_canon_compact(ocr_txt: str, canon_map: str) -> bool:
    c_ocr = _compact(ocr_txt)
    if not c_ocr:
        return False
    targets = [_compact(canon_map)] + [_compact(a) for a in bf.DISPLAY_ALIASES.get(canon_map, [])]
    for t in targets:
        if c_ocr == t or difflib.SequenceMatcher(None, c_ocr, t).ratio() >= 0.80:
            return True
    return False


def identify_dropdown_map_idx(ocr_txt: str) -> int | None:
    c_ocr = _compact(ocr_txt)
    if not c_ocr:
        return None
    if c_ocr in COMPACT_TO_IDX:
        return COMPACT_TO_IDX[c_ocr]
    close = difflib.get_close_matches(c_ocr, list(COMPACT_TO_IDX.keys()), n=1, cutoff=0.76)
    return COMPACT_TO_IDX[close[0]] if close else None


def wait_until(pred, timeout_s: float, poll_s: float = 0.05) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if pred():
            return True
        time.sleep(poll_s)
    return bool(pred())


def click_fast(x: int, y: int, hold_s: float = 0.050, post_s: float = 0.05) -> None:
    if exp.pdi is not None:
        old_pause = exp.pdi.PAUSE
        exp.pdi.PAUSE = 0.0
        try:
            exp.pdi.moveTo(int(x), int(y))
            time.sleep(0.03)
            exp.pdi.mouseDown()
            time.sleep(hold_s)
            exp.pdi.mouseUp()
        finally:
            exp.pdi.PAUSE = old_pause
    else:
        exp.pyautogui.moveTo(int(x), int(y), duration=0.03)
        exp.pyautogui.mouseDown(int(x), int(y))
        time.sleep(hold_s)
        exp.pyautogui.mouseUp(int(x), int(y))
    if post_s > 0:
        time.sleep(post_s)


def press_key_safe(k: str, hold_s: float = 0.028, wait_s: float = 0.022) -> None:
    if exp.pdi is not None:
        old_pause = exp.pdi.PAUSE
        exp.pdi.PAUSE = 0.0
        try:
            exp.pdi.keyDown(k)
            time.sleep(hold_s)
            exp.pdi.keyUp(k)
        finally:
            exp.pdi.PAUSE = old_pause
    else:
        exp.pyautogui.keyDown(k)
        time.sleep(hold_s)
        exp.pyautogui.keyUp(k)
    if wait_s > 0:
        time.sleep(wait_s)


def paste_clipboard(text: str) -> None:
    subprocess.run(["clip"], input=text.encode("utf-8"), check=False)
    time.sleep(0.03)
    old_pause = exp.pyautogui.PAUSE
    exp.pyautogui.PAUSE = 0.02
    try:
        exp.pyautogui.hotkey("ctrl", "v", interval=0.035)
    finally:
        exp.pyautogui.PAUSE = old_pause
    time.sleep(0.10)


def count_bright_pixels(region: tuple[int, int, int, int], thresh: int = 135) -> int:
    arr = np.array(grab_region(*region))
    return int((arr.max(axis=2) > thresh).sum())


def is_on_save_scenario_screen() -> bool:
    box_bg = np.array(grab_region(310, 242, 260, 16))
    back_btn = np.array(grab_region(390, 922, 26, 12))
    dark_frac = float((box_bg.max(axis=2) < 95).mean())
    red_hit = float(((back_btn[:, :, 0].astype(int) - back_btn[:, :, 1].astype(int)) > 45).mean())
    return dark_frac > 0.55 and red_hit > 0.50


def is_main_menu_open() -> bool:
    menu_px = np.array(grab_region(1815, 12, 30, 14))
    return float(menu_px[:, :, 0].mean()) < 80.0 and not is_on_save_scenario_screen()


def is_dropdown_open() -> bool:
    if not is_editor_top_bar_bright():
        return False
    # Contrast check: dark scrollbar channel (x=381..387) AND bright tan dropdown paper immediately left of it (x=355..372)
    sb = np.array(grab_region(381, 260, 7, 640))
    paper = np.array(grab_region(355, 260, 16, 640))
    dark_sb = float((sb.max(axis=2) < 75).mean()) > 0.78
    tan_paper = float(((paper[:, :, 0] > 155) & (paper[:, :, 1] > 125)).mean()) > 0.65
    return dark_sb and tan_paper


def is_editor_top_bar_bright() -> bool:
    menu_px = np.array(grab_region(1815, 12, 30, 14))
    return float(menu_px[:, :, 0].mean()) >= 85.0 and not is_on_save_scenario_screen()


def is_map_tab_active() -> bool:
    tab_px = np.array(grab_region(75, 12, 45, 14))
    return float(tab_px[:, :, 1].mean()) > float(tab_px[:, :, 0].mean()) + 20.0


def detect_main_menu_buttons() -> list[int]:
    """Find exact Y centers of all red crimson buttons inside Main Menu (works in both Fullscreen & Windowed)."""
    arr = np.array(grab_region(900, 355, 120, 420))
    red = ((arr[:, :, 0].astype(int) - arr[:, :, 1].astype(int)) > 40) & (arr[:, :, 0] > 65)
    mask = red.mean(axis=1) > 0.50
    bands: list[int] = []
    s = None
    for i, m in enumerate(mask):
        if m and s is None:
            s = i
        elif not m and s is not None:
            if i - s >= 16:
                bands.append(355 + (s + i) // 2)
            s = None
    return bands


def detect_overwrite_yes_xy() -> tuple[int, int] | None:
    """Detect 'YES' on the Overwrite modal (~800, 586) without ever matching Main Menu (which starts at x=840)."""
    if len(detect_main_menu_buttons()) >= 5:
        return None
    # Left half of YES button (x=665..810) is strictly outside Main Menu's x-range, plus modal black header (y=440..480)
    hdr = np.array(grab_region(760, 440, 120, 35))
    if float(hdr.mean()) > 35.0:
        return None
    arr = np.array(grab_region(660, 545, 280, 75))
    red = ((arr[:, :, 0].astype(int) - arr[:, :, 1].astype(int)) > 45) & (arr[:, :, 0] > 70)
    if int(red[:, :140].sum()) < 900:
        return None
    ys, xs = np.where(red)
    return (660 + int(xs.mean()), 545 + int(ys.mean()))


def ensure_editor_map_tab(c: dict) -> None:
    for _ in range(6):
        # 1. Check Main Menu FIRST (6-8 stacked red buttons) -> click bottom 'Cancel' button!
        bands = detect_main_menu_buttons()
        if len(bands) >= 6:
            click_fast(960, bands[-1], hold_s=0.080, post_s=0.10)
            wait_until(is_editor_top_bar_bright, timeout_s=1.5, poll_s=0.05)
            continue
        # 2. Check Overwrite modal -> click 'NO' (~320px right of 'YES')
        yes_xy = detect_overwrite_yes_xy()
        if yes_xy is not None:
            click_fast(yes_xy[0] + 320, yes_xy[1], hold_s=0.080, post_s=0.10)
            continue
        # 3. Check full-screen Save Scenario parchment -> click 'Back' (403, 928)
        if is_on_save_scenario_screen():
            click_fast(403, 928, hold_s=0.080, post_s=0.10)
            wait_until(lambda: not is_on_save_scenario_screen(), timeout_s=2.5, poll_s=0.05)
            continue
        if not is_editor_top_bar_bright():
            press_key_safe("escape", hold_s=0.05, wait_s=0.08)
            wait_until(is_editor_top_bar_bright, timeout_s=1.2, poll_s=0.05)
            continue
        break
    if not is_map_tab_active():
        x, y = c["map_tab"]
        click_fast(int(x), int(y), hold_s=0.075)
        wait_until(is_map_tab_active, timeout_s=1.2, poll_s=0.05)


def wait_minimap_ready(before_mini: Image.Image, max_wait: float = 4.0) -> None:
    t0 = time.time()
    changed = False
    prev = before_mini
    time.sleep(0.06)
    while time.time() - t0 < max_wait:
        cur = grab_region(1600, 880, 310, 190)
        diff_before = sum(ImageStat.Stat(ImageChops.difference(cur, before_mini)).mean)
        diff_prev = sum(ImageStat.Stat(ImageChops.difference(cur, prev)).mean)
        if diff_before > 1.2:
            changed = True
        if changed and diff_prev < 0.6:
            return
        if not changed and (time.time() - t0) > 0.95 and diff_prev < 0.3:
            return
        prev = cur
        time.sleep(0.06)


def locate_save_as_fast() -> tuple[int, int]:
    """Instant <1ms pixel-band detector for 'Save As' (index 2 on 8-btn menu, index 1 on 7-btn menu)."""
    bands = detect_main_menu_buttons()
    if len(bands) >= 8:
        return (960, bands[2])
    if len(bands) == 7:
        return (960, bands[1])
    return (960, 497)


def open_save_scenario_dialog(c: dict) -> bool:
    mx, my = c["menu_btn"]
    for _ in range(3):
        if is_on_save_scenario_screen():
            return True
        if not is_main_menu_open():
            click_fast(int(mx), int(my), hold_s=0.075, post_s=0.06)
            wait_until(lambda: len(detect_main_menu_buttons()) >= 6, timeout_s=1.8, poll_s=0.05)

        sx, sy = locate_save_as_fast()
        click_fast(sx, sy, hold_s=0.075, post_s=0.06)
        if wait_until(is_on_save_scenario_screen, timeout_s=2.2, poll_s=0.05):
            return True

        # Dismiss Main Menu via 'Cancel' button before retrying
        bands = detect_main_menu_buttons()
        if len(bands) >= 6:
            click_fast(960, bands[-1], hold_s=0.075, post_s=0.08)
        else:
            press_key_safe("escape", hold_s=0.05, wait_s=0.08)
        wait_until(is_editor_top_bar_bright, timeout_s=1.2, poll_s=0.05)
    return False


def clear_and_paste_filename_verified(fname: str) -> bool:
    """Focus center of File Name box, clear until dark, paste fname, and OCR-verify FULL filename + seed."""
    check_reg = (298, 241, 300, 18)
    full_box_reg = (281, 238, 322, 24)
    expected_full = _compact(fname)

    # Guard against asleep/locked display (ImageGrab returning solid black)
    if int(np.array(grab_region(350, 120, 200, 80)).max()) < 10:
        return False

    for paste_try in range(4):
        hold_s = 0.035 if paste_try < 2 else 0.055
        wait_s = 0.028 if paste_try < 2 else 0.042
        # Click safely inside the File Name box (x=450..565, well away from the x=603 bevel!)
        focus_x = 555 if paste_try % 2 == 0 else 450
        click_fast(focus_x, 250, hold_s=0.080, post_s=0.07)
        exp.pyautogui.press("end")
        time.sleep(0.03)

        for burst in range(22):
            if burst > 0 and count_bright_pixels(check_reg) <= 4:
                break
            if burst % 4 == 3:
                click_fast(560, 250, hold_s=0.080, post_s=0.05)
                exp.pyautogui.press("end")
            for _ in range(8):
                press_key_safe("backspace", hold_s=hold_s, wait_s=wait_s)
            for _ in range(2):
                press_key_safe("delete", hold_s=hold_s, wait_s=wait_s)
            if count_bright_pixels(check_reg) <= 4:
                break
        # Clear leftmost 3 chars near blinking caret + forward deletes
        for _ in range(6):
            press_key_safe("backspace", hold_s=hold_s, wait_s=wait_s)
        for _ in range(4):
            press_key_safe("delete", hold_s=hold_s, wait_s=wait_s)

        if count_bright_pixels(check_reg) > 6:
            continue

        paste_clipboard(fname)

        # Verify via 125ms CRNN that the FULL filename (including trailing seed number!) is in the box
        ocr_box = _compact(ocr_line_fast(grab_region(*full_box_reg)))
        if not ocr_box:
            continue
        if difflib.SequenceMatcher(None, ocr_box, expected_full).ratio() >= 0.82:
            return True

    return False


def clear_seed_box() -> None:
    click_fast(95, 1033, post_s=0.05)
    for _ in range(14):
        press_key_safe("backspace", hold_s=0.026, wait_s=0.020)
    for _ in range(3):
        press_key_safe("delete", hold_s=0.024, wait_s=0.018)


def _drag_dropdown_thumb_to_frac(frac: float) -> None:
    frac = max(0.0, min(1.0, frac))
    strip = np.array(grab_region(380, 246, 9, 696))
    thumb_y = 246 + int(np.argmax(strip.max(axis=(1, 2))))
    target_y = 248 + int(round(frac * 690))
    if abs(target_y - thumb_y) < 3:
        return
    if exp.pdi is not None:
        old_pause = exp.pdi.PAUSE
        exp.pdi.PAUSE = 0.0
        try:
            exp.pdi.moveTo(384, thumb_y)
            time.sleep(0.025)
            exp.pdi.mouseDown()
            time.sleep(0.035)
            exp.pdi.moveTo(384, (thumb_y + target_y) // 2)
            time.sleep(0.025)
            exp.pdi.moveTo(384, target_y)
            time.sleep(0.035)
            exp.pdi.mouseUp()
        finally:
            exp.pdi.PAUSE = old_pause
    else:
        exp.pyautogui.moveTo(384, thumb_y, duration=0.02)
        exp.pyautogui.mouseDown(384, thumb_y)
        exp.pyautogui.moveTo(384, target_y, duration=0.06)
        exp.pyautogui.mouseUp(384, target_y)
    time.sleep(0.06)


def _search_viewport_rows(dd_img: Image.Image, canon_map: str, target_idx: int) -> tuple[tuple[int, int] | None, int | None]:
    """Check open dropdown image using 125ms single-row CRNN calls instead of 6s DBNet!"""
    checked: set[int] = set()

    def read_row(r: int) -> str:
        checked.add(r)
        y_top = r * DD_ROW_H
        return ocr_line_fast(dd_img.crop((0, y_top, DD_W, y_top + DD_ROW_H)))

    # 1. Read middle anchor row (r=17, or r=16/18 if ambiguous) to get exact viewport index
    anchor_r = None
    anchor_idx = None
    for ar in (17, 16, 18, 10, 24):
        txt = read_row(ar)
        if match_canon_compact(txt, canon_map):
            return (275, 239 + ar * DD_ROW_H), target_idx
        idx = identify_dropdown_map_idx(txt)
        if idx is not None:
            anchor_r, anchor_idx = ar, idx
            break

    if anchor_r is not None and anchor_idx is not None:
        r_est = anchor_r + (target_idx - anchor_idx)
        # If target should be inside or near current 0..34 viewport, spiral check around r_est!
        if -3 <= r_est <= DD_N_ROWS + 2:
            rc = max(0, min(DD_N_ROWS - 1, r_est))
            for off in (0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5):
                rr = rc + off
                if 0 <= rr < DD_N_ROWS and rr not in checked:
                    txt = read_row(rr)
                    if match_canon_compact(txt, canon_map):
                        return (275, 239 + rr * DD_ROW_H), target_idx
        mid_est = anchor_idx + (17 - anchor_r)
        return None, mid_est

    return None, None


def seek_map_in_dropdown(canon_map: str, c: dict) -> tuple[int, int] | None:
    """Zero-DBNet dropdown seeker: ~0.35s in-viewport, ~0.85s across alphabet."""
    dx, dy = c["map_type_dropdown"]
    if not is_dropdown_open():
        click_fast(int(dx), int(dy), post_s=0.04)
        wait_until(is_dropdown_open, timeout_s=1.5, poll_s=0.04)
        time.sleep(0.04)

    target_idx = COMPACT_TO_IDX.get(_compact(canon_map), 0)
    max_top = max(1, len(ALL_DD_MAPS) - DD_N_ROWS)

    # 1. Check current viewport first (~0.30s total!)
    dd_img = grab_region(DD_X0, DD_Y0, DD_W, DD_ROW_H * DD_N_ROWS)
    pt, mid_idx = _search_viewport_rows(dd_img, canon_map, target_idx)
    if pt is not None:
        return pt

    # 2. Proportional scrollbar thumb jump + closed-loop row correction (~0.6s)
    frac = max(0.0, min(1.0, (target_idx - 17) / max_top))
    for _ in range(5):
        _drag_dropdown_thumb_to_frac(frac)
        dd_img = grab_region(DD_X0, DD_Y0, DD_W, DD_ROW_H * DD_N_ROWS)
        pt, mid_idx = _search_viewport_rows(dd_img, canon_map, target_idx)
        if pt is not None:
            return pt
        if mid_idx is not None:
            delta = target_idx - mid_idx
            frac = max(0.0, min(1.0, frac + delta / max_top))
        else:
            frac = min(1.0, frac + 0.15)

    # 3. Exhaustive 35-row CRNN sweep on final viewport if edge-clamped (still 0 DBNet!)
    dd_img = grab_region(DD_X0, DD_Y0, DD_W, DD_ROW_H * DD_N_ROWS)
    rows_order = range(DD_N_ROWS - 1, -1, -1) if target_idx > 70 else range(DD_N_ROWS)
    for rr in rows_order:
        txt = ocr_line_fast(dd_img.crop((0, rr * DD_ROW_H, DD_W, (rr + 1) * DD_ROW_H)))
        if match_canon_compact(txt, canon_map):
            return (275, 239 + rr * DD_ROW_H)

    press_key_safe("escape", hold_s=0.04, wait_s=0.08)
    return None


def collect_seed(seed: int, c: dict, gen_wait: float, mode: str = "8p") -> None:
    missing = bf.find_missing_maps(seed, mode=mode)
    mode_tag = "1v1" if mode == "1v1" else "8p ffa"
    print(f"\n=== [{mode.upper()}] Seed {seed}: {138 - len(missing)}/138 playable maps present | {len(missing)} to collect ===")
    if not missing:
        print(f"Seed {seed} is already complete (138/138)!")
        return

    _ensure_ocr()
    ensure_editor_map_tab(c)
    clear_seed_box()
    paste_clipboard(str(seed))
    press_key_safe("enter", hold_s=0.04, wait_s=0.08)
    print(f"  Set UI Seed box = {seed}")

    prev_saved_bytes: bytes | None = None
    for idx, m in enumerate(missing, 1):
        t_map = time.time()
        disp = m.replace("_", " ")
        fname = f"{disp} {mode_tag} seed {seed}"
        target_name = f"{fname}.aoe2scenario"
        if exp.find_scenario_file(target_name) is not None:
            continue

        ensure_editor_map_tab(c)
        t_seek = time.time()
        print(f"  [Seed {seed} | {idx}/{len(missing)}] Seeking '{disp}'...", end="", flush=True)
        pt = seek_map_in_dropdown(m, c)
        if pt is None:
            print(f" [WARN] not found ({time.time() - t_seek:.2f}s); skipping.")
            continue
        print(f" found at {pt} in {time.time() - t_seek:.2f}s")

        click_fast(pt[0], pt[1], post_s=0.04)
        wait_until(lambda: not is_dropdown_open(), timeout_s=0.8, poll_s=0.04)

        before_mini = grab_region(1600, 880, 310, 190)
        gx, gy = c["generate_map_btn"]
        click_fast(int(gx), int(gy), post_s=0.04)
        wait_minimap_ready(before_mini, max_wait=min(gen_wait, 4.0))

        if not open_save_scenario_dialog(c):
            print(f"    [WARN] Could not open Save Scenario dialog for '{disp}'; skipping safely.")
            ensure_editor_map_tab(c)
            continue

        if not clear_and_paste_filename_verified(fname):
            print(f"    [WARN] Filename verification failed for '{fname}'; backing out safely without saving hodge-podge.")
            ensure_editor_map_tab(c)
            continue

        sx, sy = c["save_confirm_btn"]
        click_fast(int(sx), int(sy), hold_s=0.085, post_s=0.08)

        t0 = time.time()
        saved_path = None
        retried_save_click = False
        while time.time() - t0 < 12.0:
            saved_path = exp.find_scenario_file(target_name)
            if saved_path is not None:
                break
            elapsed = time.time() - t0
            if elapsed > 0.6:
                yes_xy = detect_overwrite_yes_xy()
                if yes_xy is not None:
                    click_fast(yes_xy[0], yes_xy[1], hold_s=0.080, post_s=0.12)
                    time.sleep(0.15)
                    continue
            if elapsed > 2.8 and is_on_save_scenario_screen() and not retried_save_click:
                # Save button click was dropped during a frame dip; re-click firmly!
                click_fast(int(sx), int(sy), hold_s=0.095, post_s=0.10)
                retried_save_click = True
            time.sleep(0.06)

        if saved_path is not None:
            yes_xy = detect_overwrite_yes_xy()
            if yes_xy is not None:
                click_fast(yes_xy[0], yes_xy[1], hold_s=0.080, post_s=0.10)
            wait_until(lambda: not is_on_save_scenario_screen() and detect_overwrite_yes_xy() is None, timeout_s=3.5, poll_s=0.05)
            cur_bytes = saved_path.read_bytes()
            seed0_path = exp.find_scenario_file(f"{disp} {mode_tag} seed 0.aoe2scenario") if seed != 0 else None
            is_dup_prev = prev_saved_bytes is not None and cur_bytes == prev_saved_bytes
            is_dup_s0 = seed0_path is not None and seed0_path != saved_path and seed0_path.read_bytes() == cur_bytes
            if is_dup_prev or is_dup_s0:
                print(f"    [WARN] Frozen duplicate detected on {saved_path.name}; removing so next pass regenerates cleanly!")
                saved_path.unlink(missing_ok=True)
            else:
                prev_saved_bytes = cur_bytes
                print(f"    Saved -> {saved_path.name} (total {time.time() - t_map:.1f}s)")
        else:
            print(f"    [WARN] Save did not produce {target_name}; backing out cleanly.")
            ensure_editor_map_tab(c)


def main(default_mode: str = "8p") -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("8p", "1v1"), default=default_mode, help="Scenario mode: '8p' ('8p ffa') or '1v1'")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="Seeds to backfill/collect in order")
    ap.add_argument("--status-only", action="store_true", help="Print completion status per seed without clicking")
    ap.add_argument("--gen-wait", type=float, default=4.0)
    args = ap.parse_args()

    if args.status_only:
        for s in args.seeds:
            missing = bf.find_missing_maps(s, mode=args.mode)
            print(f"[{args.mode.upper()}] Seed {s}: {138 - len(missing)}/138 complete ({len(missing)} missing)")
        return 0

    c = json.loads(exp.CONFIG_PATH.read_text())["coords"]
    # Prevent Windows display sleep / screen blanking during unattended collection
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000003)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED
    except Exception:
        pass
    n_players = 2 if args.mode == "1v1" else 8
    print(f"Will backfill & collect [{args.mode.upper()}] ({n_players} Players) seeds {args.seeds} in order (Zero-DBNet ~0.4s map seek).")
    print(f"Focus AoE2:DE Scenario Editor (Map tab, Tiny [120], {n_players} Players, Seed Map checked, dropdown closed) within 5 seconds! (Top-left = abort)")
    time.sleep(5.0)

    for s in args.seeds:
        collect_seed(s, c, args.gen_wait, mode=args.mode)
    print("\nAll requested seeds processed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
