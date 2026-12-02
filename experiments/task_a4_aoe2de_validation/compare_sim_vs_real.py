#!/usr/bin/env python3
"""Compare real Age of Empires II: DE .aoe2record chat milestones against C++ simulator baseline."""
from __future__ import annotations
import argparse, json, re
from pathlib import Path

SAVEGAME_DIR = Path(r"C:\Users\hongz\Games\Age of Empires 2 DE\76561198603186953\savegame")
OUT_DIR = Path(__file__).resolve().parent

def scan_milestones(rec_path: Path) -> dict:
    raw = rec_path.read_bytes()
    out = {"file": rec_path.name, "milestones_s": {}}
    for label, pat in [
        ("feudal", rb"Feudal Age reached at (\d+) s"),
        ("castle", rb"Castle Age reached at (\d+) s"),
        ("imperial", rb"Imperial Age reached at (\d+) s"),
        ("wonder_placed", rb"Wonder placed at (\d+) s"),
        ("wonder_done", rb"Wonder completed at (\d+) s"),
    ]:
        m = re.search(pat, raw)
        if m:
            out["milestones_s"][label] = int(m.group(1))
    pm = re.search(rb"Wonder Race validated policy loaded: ([^\x00"\r\n]{1,120})", raw)
    if pm:
        out["policy_loaded"] = pm.group(1).decode("utf-8", "ignore")
    return out

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="v16b_hill_s5")
    ap.add_argument("--limit", type=int, default=15)
    args = ap.parse_args()
    recs = sorted(SAVEGAME_DIR.glob("*.aoe2record"), key=lambda p: p.stat().st_mtime, reverse=True)[:args.limit]
    found = [scan_milestones(r) for r in recs]
    matched = [x for x in found if x["milestones_s"] or "policy_loaded" in x]
    print(f"Scanned {len(recs)} recent replays; found {len(matched)} with WR_Validated_* milestone telemetry.")
    for item in matched:
        print(json.dumps(item, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
