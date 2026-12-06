#!/usr/bin/env python3
"""Import saved 8-player Tiny FFA .aoe2scenario files into an 8-player game-state cache
and archive both the .aoe2scenario files and compressed cache for periodic GitHub upload.

Reads:  C:\\Users\\hongz\\Games\\Age of Empires 2 DE\\76561198973821197\\resources\\_common\\scenario\\* 8p ffa seed *.aoe2scenario
Writes: experiments/redesigned_suite/scenarios_8p_tiny/*.aoe2scenario
        experiments/redesigned_suite/named_map_cache_8p_tiny_real.json.gz
"""
from __future__ import annotations

import gzip
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path

REPO = Path(r"C:\Users\hongz\.gemini\antigravity\scratch\aoe2-wonder-race-main")
AOE_BASE = Path(r"C:\Users\hongz\Games\Age of Empires 2 DE")
SCEN_DIR = Path(r"C:\Users\hongz\Games\Age of Empires 2 DE\76561198973821197\resources\_common\scenario")
ARCHIVE_DIR = REPO / "experiments" / "redesigned_suite" / "scenarios_8p_tiny"
OUT_CACHE_GZ = REPO / "experiments" / "redesigned_suite" / "named_map_cache_8p_tiny_real.json.gz"

sys.path.insert(0, str(REPO / "tools"))
import import_scenarios as imp  # noqa: E402


def parse_one_8p_scenario(path: Path) -> dict:
    from AoE2ScenarioParser.scenarios.aoe2_de_scenario import AoE2DEScenario
    from AoE2ScenarioParser.datasets.units import UnitInfo
    from AoE2ScenarioParser.datasets.buildings import BuildingInfo
    from AoE2ScenarioParser.datasets.other import OtherInfo

    scen = AoE2DEScenario.from_file(str(path))
    size = scen.map_manager.map_size
    ter = [t.terrain_id for t in scen.map_manager.terrain]
    water, amph, unbuildable, nofarm = imp.apply_terrain(ter)

    name_by_id = {}
    for cls in (UnitInfo, BuildingInfo, OtherInfo):
        for item in cls:
            try:
                name_by_id[int(item.ID)] = item.name.lower()
            except Exception:
                pass

    resources = []
    buildings = []
    starts: dict[int, list[int]] = {}
    vpos: dict[int, list[tuple[float, float]]] = {p: [] for p in range(1, 9)}
    start_units = {p: {"v": 0, "scout": 0, "ship": 0, "fish": 0} for p in range(1, 9)}

    res_id = 2
    bld_id = 1000
    for pid, ulist in enumerate(scen.unit_manager.units):
        # pid 0 = Gaia, 1..8 = Players 1..8
        if pid > 8:
            continue
        for u in ulist:
            uid = int(u.unit_const)
            x, y = float(u.x), float(u.y)
            uname = name_by_id.get(uid, "")

            # Walls / gates
            bar = imp.barrier_of(uid)
            if bar is not None and pid >= 1:
                kind_b, blocks = bar
                buildings.append([bld_id, kind_b, int(math.floor(x)), int(math.floor(y)), pid, 1, 1, 1 if blocks else 0])
                bld_id += 1
                continue

            # Town Center / starting buildings
            if pid >= 1 and ("town_center" in uname or uid == 109):
                buildings.append([bld_id, "town_center", int(math.floor(x)), int(math.floor(y)), pid, 4, 4, 1])
                bld_id += 1
                if pid not in starts:
                    starts[pid] = [pid, int(round(x)), int(round(y))]
                continue

            # Starting units
            if pid >= 1:
                if "villager" in uname or uid in (83, 293):
                    start_units[pid]["v"] += 1
                    vpos[pid].append((x, y))
                    continue
                if "scout" in uname or "eagle" in uname:
                    start_units[pid]["scout"] += 1
                    continue
                if "transport_ship" in uname:
                    start_units[pid]["ship"] += 1
                    continue
                if "fishing_ship" in uname:
                    start_units[pid]["fish"] += 1
                    continue

            # Resource nodes (Gaia or player-owned herdables)
            k = imp.kind_of(uname)
            if k:
                resources.append([res_id, k, int(math.floor(x)), int(math.floor(y))])
                res_id += 1

    for p in range(1, 9):
        if p not in starts and vpos[p]:
            cx = int(round(sum(x for x, _ in vpos[p]) / len(vpos[p])))
            cy = int(round(sum(y for _, y in vpos[p]) / len(vpos[p])))
            starts[p] = [p, cx, cy]

    st_list = [starts[p] for p in sorted(starts)]
    su1 = start_units[1]
    return {
        "size": size,
        "water": water,
        "amphibious": amph,
        "unbuildable": unbuildable,
        "nofarm": nofarm,
        "resources": resources,
        "buildings": buildings,
        "starts": st_list,
        "n_players_found": len(st_list),
        "start_villagers": su1["v"] if su1["v"] else -1,
        "start_scouts": su1["scout"],
        "start_transports": su1["ship"],
        "start_fishing_ships": su1["fish"],
    }


def main() -> int:
    import ctypes
    import time
    try:
        # IDLE_PRIORITY_CLASS (0x40) so background parsing never steals a frame from AoE2:DE
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00000040)
    except Exception:
        pass
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    # Load existing cache if present for incremental parsing
    cache = {"8": {}}
    if OUT_CACHE_GZ.is_file():
        with gzip.open(OUT_CACHE_GZ, "rt", encoding="utf-8") as f:
            cache = json.load(f)
    tbl = cache.setdefault("8", {})

    scen_dirs = [p / "resources" / "_common" / "scenario" for p in sorted(AOE_BASE.iterdir()) if p.is_dir() and p.name != "0"]
    files = sorted([fp for d in scen_dirs if d.is_dir() for fp in d.glob("*8p ffa seed *.aoe2scenario")], key=lambda p: p.name)
    added = 0
    for fp in files:
        # Skip any garbled/concatenated filenames from earlier UI retries
        if fp.name.lower().count("8p") > 1 or fp.name.lower().count("seed") > 1:
            continue
        m = re.fullmatch(r"(.+) 8p ffa seed (\d+)\.aoe2scenario", fp.name, re.I)
        if not m:
            continue
        map_key = f"{m.group(1).strip().lower().replace(' ', '_')}#{m.group(2)}"
        if not fp.is_file():
            continue
        dst = ARCHIVE_DIR / fp.name
        if not dst.is_file() or dst.stat().st_size != fp.stat().st_size:
            shutil.copy2(fp, dst)
        if map_key not in tbl:
            try:
                tbl[map_key] = parse_one_8p_scenario(fp)
                added += 1
                print(f"  parsed {map_key:32s} | size={tbl[map_key]['size']} | players={tbl[map_key]['n_players_found']} | res={len(tbl[map_key]['resources'])}", flush=True)
            except Exception as exc:
                print(f"  [WARN] failed {fp.name}: {exc}", flush=True)

    with gzip.open(OUT_CACHE_GZ, "wt", encoding="utf-8") as f:
        json.dump(cache, f, separators=(",", ":"))
    print(f"Total 8-player maps in cache: {len(tbl)} (+{added} new) -> {OUT_CACHE_GZ.name} ({OUT_CACHE_GZ.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
