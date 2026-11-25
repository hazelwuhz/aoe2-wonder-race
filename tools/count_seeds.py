"""How many generator seeds of each named map pass the reachable-resource check (16 Nov 2026).

Generates every map with seeds 0..N-1 (1 player), checks each with tools/validate_maps.check
(trees >= 90, gold >= 7, stone >= 5, food sources >= 6 on the start's landmass, or with a boat on
water and nomad maps), keeps every generated entry in results_v8/map_gen/ and writes
results_v8/seed_counts.json. Then writes aoe2_revised/data/named_map_cache_v8.json with, for each
map, the default seed if it passes, else the first passing seed, else the default (flagged).
Usage: python3 tools/count_seeds.py [--seeds 20] [--jobs 6]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import validate_maps as vm  # noqa: E402

OUT = HERE.parent / "results_v8"


def job(args):
    key, cls, seed = args
    _, _, _, entry = vm.export((key, 1, seed))
    res = vm.check(key, cls, entry)
    p = OUT / "map_gen" / f"{key}_{seed}.json"
    p.write_text(json.dumps(entry))
    return key, seed, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    from aoe2_revised.named_maps import MAPS
    (OUT / "map_gen").mkdir(parents=True, exist_ok=True)
    default = {k: zlib.crc32(f"{k}:1:{vm.SIZE}".encode()) % 100000 for k, _l, _c in MAPS}
    jobs = [(k, c, s) for k, _l, c in MAPS for s in [default[k]] + list(range(a.seeds))]
    out = {}
    with Pool(a.jobs) as pool:
        for key, seed, res in pool.imap_unordered(job, jobs):
            out.setdefault(key, {})[str(seed)] = {"ok": res["ok"], "score": res["score"], "home": res["players"][0]["home"],
                                                  "with_boat": res["players"][0]["with_boat"], "short": res["players"][0]["short"]}
            print(key, seed, "ok" if res["ok"] else "NO", res["players"][0]["short"], flush=True)
    summary = {}
    cache = {"1": {}, "2": json.loads((ROOT / "aoe2_revised" / "data" / "named_map_cache.json").read_text())["2"]}
    for key, _l, cls in MAPS:
        r = out[key]
        plain = [s for s in r if s != str(default[key])]
        passing = sorted(int(s) for s in plain if r[s]["ok"])
        d_ok = r[str(default[key])]["ok"]
        keep = default[key] if d_ok else (passing[0] if passing else default[key])
        summary[key] = {"class": cls, "seeds_tried": len(plain), "seeds_passing": len(passing), "passing": passing, "default_seed": default[key],
                        "default_passes": d_ok, "kept_seed": keep, "valid": bool(d_ok or passing),
                        "short_when_failing": sorted({x for s in plain if not r[s]["ok"] for x in r[s]["short"]})}
        cache["1"][key] = json.loads((OUT / "map_gen" / f"{key}_{keep}.json").read_text())
    (OUT / "seed_counts.json").write_text(json.dumps({"thresholds": vm.NEED, "maps": summary, "all": out}, indent=1))
    (ROOT / "aoe2_revised" / "data" / "named_map_cache_v8.json").write_text(json.dumps(cache))
    print("\nmap              passing seeds / tried   default ok   kept")
    for key, s in summary.items():
        print(f"{key:16s} {s['seeds_passing']:3d} / {s['seeds_tried']:<3d}            {str(s['default_passes']):5s}        {s['kept_seed']}")


if __name__ == "__main__":
    main()
