"""Regenerate aoe2_revised/data/named_map_cache.json from the AoE2 DE random-map scripts.

The C++ engine reads named maps only from this cache. The maps are built by
aoe2_revised/rms_gen.py (an RMS interpreter) from the scripts in the local game install
(set AOE2_RMS_ROOT, or the macOS Steam path is used). The previous cache is kept as
named_map_cache_prev.json.

Usage: python3 tools/write_named_cache.py [--jobs 8]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "aoe2_revised" / "data"
SIZE = 120


def bits(tiles, size=SIZE) -> str:
    out = ["0"] * (size * size)
    for p in tiles:
        x, y = int(p.x), int(p.y)
        if 0 <= x < size and 0 <= y < size:
            out[y * size + x] = "1"
    return "".join(out)


def export(job):
    key, players = job
    from aoe2_revised.rms_gen import build_map

    w = build_map(key, n_players=players, size=SIZE)
    res = [[int(n.id), n.kind, int(n.position.x), int(n.position.y)] for n in w.resources.values()]
    blds = [[int(b.id), b.kind, int(b.position.x), int(b.position.y), int(b.owner), int(b.width), int(b.height)]
            for b in w.buildings.values()]
    starts = [[int(pid), int(p.x), int(p.y)] for pid, p in sorted(w.start_tiles.items())]
    entry = {
        "water": bits(w.water), "amphibious": bits(w.amphibious), "unbuildable": bits(w.unbuildable),
        "nofarm": bits(getattr(w, "nofarm", set())),
        "resources": res, "buildings": blds, "starts": starts,
        "start_villagers": int(w.start_villagers), "start_scouts": int(w.start_scouts),
        "start_transports": int(w.start_transports), "start_fishing_ships": int(w.start_fishing_ships),
    }
    return key, players, entry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", default="named_map_cache.json", help="file name under aoe2_revised/data (17 Nov 2026)")
    args = ap.parse_args()
    from aoe2_revised.named_maps import MAPS

    jobs = [(key, n) for key, _label, _cls in MAPS for n in (1, 2)]
    with Pool(args.jobs) as pool:
        results = pool.map(export, jobs)
    cache = {"1": {}, "2": {}}
    for key, n, entry in results:
        cache[str(n)][key] = entry
    dst = DATA / args.out
    if dst.exists() and args.out == "named_map_cache.json":
        shutil.copy(dst, DATA / "named_map_cache_prev.json")
    dst.write_text(json.dumps(cache))
    print(f"wrote {dst} ({len(results)} maps)")


if __name__ == "__main__":
    main()
