"""Check every named map for resources each player can reach; regenerate a map that falls short
with other generator seeds; flag a map when no seed passes (16 Nov 2026).

Reachable without a boat = on the same landmass (4-connected non-water tiles) as the player's
start. Trees inside a forest count, since villagers cut their way in; gold and stone behind trees
count for the same reason. The start is the player's Town Center, or the start tile; a start on
water (villagers aboard a transport) has no home landmass.
Reachable with a boat = the home landmass plus the best other landmass that touches a body of water
the home landmass (or the transport) touches. That is the one destination the policy's landing
rule and ferry would pick.

Thresholds per player: what the seven start-vector games that finished a Wonder gathered on
average (7,500 wood, 4,200 gold, 1,400 stone), plus 20%, in nodes (tree 100 wood, gold tile 800,
stone tile 350), and 6 natural food sources for the start (farms replace them later):
    trees >= 90, gold tiles >= 7, stone tiles >= 5, food sources (berries, sheep, deer, boar) >= 6.
(The first pass used trees >= 150; Alpine Lakes finished a Wonder with about 90 reachable trees.)
Land and mixed maps must pass on the home landmass. Water and nomad maps (designed around
transports) may pass with a boat.

Seeds tried: the generator's default seed first (crc32 of key, players, size), then 11 more.
The first passing seed is kept. If none passes, the best-scoring seed is kept and flagged.
Writes aoe2_revised/data/named_map_cache.json (previous copy: named_map_cache_v4.json) and
results_v5/map_validation.json.

Usage: python3 tools/validate_maps.py [--jobs 8] [--seeds 12] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import zlib
from collections import deque
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "aoe2_revised" / "data"
OUT = HERE.parent / "results_v5"
SIZE = 120
NEED = {"trees": 90, "gold": 7, "stone": 5, "food": 6}
FOOD = {"berries", "sheep", "deer", "boar"}


def bits(tiles, size=SIZE) -> str:
    out = ["0"] * (size * size)
    for p in tiles:
        x, y = int(p.x), int(p.y)
        if 0 <= x < size and 0 <= y < size:
            out[y * size + x] = "1"
    return "".join(out)


def export(job):
    key, players, seed = job
    from aoe2_revised.rms_gen import build_map

    w = build_map(key, n_players=players, size=SIZE, seed=seed)
    res = [[int(n.id), n.kind, int(n.position.x), int(n.position.y)] for n in w.resources.values()]
    blds = [[int(b.id), b.kind, int(b.position.x), int(b.position.y), int(b.owner), int(b.width), int(b.height)]
            for b in w.buildings.values()]
    starts = [[int(pid), int(p.x), int(p.y)] for pid, p in sorted(w.start_tiles.items())]
    entry = {
        "water": bits(w.water), "amphibious": bits(w.amphibious), "unbuildable": bits(w.unbuildable),
        "resources": res, "buildings": blds, "starts": starts,
        "start_villagers": int(w.start_villagers), "start_scouts": int(w.start_scouts),
        "start_transports": int(w.start_transports), "start_fishing_ships": int(w.start_fishing_ships),
    }
    return key, players, seed, entry


def landmasses(water):
    n = SIZE
    lab = [-1] * (n * n)
    k = 0
    for i in range(n * n):
        if water[i] == "1" or lab[i] >= 0:
            continue
        lab[i] = k
        q = deque([i])
        while q:
            c = q.popleft()
            cx, cy = c % n, c // n
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                x, y = cx + dx, cy + dy
                if 0 <= x < n and 0 <= y < n:
                    j = y * n + x
                    if water[j] == "0" and lab[j] < 0:
                        lab[j] = k
                        q.append(j)
        k += 1
    return lab, k


def waterbodies(water):
    n = SIZE
    lab = [-1] * (n * n)
    k = 0
    for i in range(n * n):
        if water[i] == "0" or lab[i] >= 0:
            continue
        lab[i] = k
        q = deque([i])
        while q:
            c = q.popleft()
            cx, cy = c % n, c // n
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    x, y = cx + dx, cy + dy
                    if (dx or dy) and 0 <= x < n and 0 <= y < n:
                        j = y * n + x
                        if water[j] == "1" and lab[j] < 0:
                            lab[j] = k
                            q.append(j)
        k += 1
    return lab, k


def counts_by_land(entry, land):
    out = {}
    for _id, kind, x, y in entry["resources"]:
        lm = land[y * SIZE + x]
        if lm < 0:
            continue
        c = out.setdefault(lm, {"trees": 0, "gold": 0, "stone": 0, "food": 0})
        if kind == "wood":
            c["trees"] += 1
        elif kind == "gold":
            c["gold"] += 1
        elif kind == "stone":
            c["stone"] += 1
        elif kind in FOOD:
            c["food"] += 1
    return out


def score(c):
    return sum(min(1.0, c[k] / NEED[k]) for k in NEED)


def passes(c):
    return all(c[k] >= NEED[k] for k in NEED)


def check(key, map_class, entry):
    water = entry["water"]
    land, _ = landmasses(water)
    wb, _ = waterbodies(water)
    per = counts_by_land(entry, land)
    zero = {"trees": 0, "gold": 0, "stone": 0, "food": 0}
    players = []
    for pid, sx, sy in entry["starts"]:
        tc = [b for b in entry["buildings"] if b[1] == "town_center" and b[4] == pid]
        home = land[tc[0][3] * SIZE + tc[0][2]] if tc else land[sy * SIZE + sx]
        # water bodies the home landmass (or the transport at the start tile) touches
        touch = set()
        if home >= 0:
            for i in range(SIZE * SIZE):
                if land[i] != home:
                    continue
                x, y = i % SIZE, i // SIZE
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    xx, yy = x + dx, y + dy
                    if 0 <= xx < SIZE and 0 <= yy < SIZE and wb[yy * SIZE + xx] >= 0:
                        touch.add(wb[yy * SIZE + xx])
        else:
            touch.add(wb[sy * SIZE + sx])
        others = set()
        for i in range(SIZE * SIZE):
            if land[i] < 0 or land[i] == home:
                continue
            x, y = i % SIZE, i // SIZE
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                xx, yy = x + dx, y + dy
                if 0 <= xx < SIZE and 0 <= yy < SIZE and wb[yy * SIZE + xx] in touch:
                    others.add(land[i])
                    break
        h = dict(per.get(home, zero)) if home >= 0 else dict(zero)
        best = max(others, key=lambda lm: score(per.get(lm, zero)), default=None)
        b = per.get(best, zero) if best is not None else zero
        boat = {k: h[k] + b[k] for k in NEED}
        if home < 0:  # a start on a transport settles on the best landmass
            boat = dict(b)
        ok_home = home >= 0 and passes(h)
        ok_boat = passes(boat)
        ok = ok_home or (map_class in ("water", "nomad") and ok_boat)
        players.append({"player": pid, "town_center": bool(tc), "home": h, "with_boat": boat, "ok_home": ok_home, "ok_boat": ok_boat, "ok": ok,
                        "short": [k for k in NEED if (boat if map_class in ("water", "nomad") and not ok_home else h)[k] < NEED[k]]})
    ok = all(p["ok"] for p in players)
    sc = min(score(p["with_boat"] if map_class in ("water", "nomad") else p["home"]) for p in players)
    return {"ok": ok, "score": sc, "players": players}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    from aoe2_revised.named_maps import MAPS

    cls = {key: c for key, _label, c in MAPS}

    def seeds_for(key, n):
        base = zlib.crc32(f"{key}:{n}:{SIZE}".encode()) % 100000
        return [base] + [(base + 7919 * k) % 100000 for k in range(1, args.seeds)]

    # Round 1: default seeds; later rounds only for (key, players) still failing.
    pending = {(key, n): seeds_for(key, n) for key, _l, _c in MAPS for n in (1, 2)}
    tried = {kn: [] for kn in pending}
    chosen = {}
    rnd = 0
    with Pool(args.jobs) as pool:
        while pending:
            jobs = [(key, n, seeds[rnd]) for (key, n), seeds in pending.items() if rnd < len(seeds)]
            if not jobs:
                break
            for key, n, seed, entry in pool.imap_unordered(export, jobs):
                res = check(key, cls[key], entry)
                tried[(key, n)].append({"seed": seed, **res})
                if res["ok"]:
                    chosen[(key, n)] = (seed, entry, res)
                print(f"{key:16s} p{n} seed {seed:5d} {'ok ' if res['ok'] else 'NO '} score {res['score']:.2f} "
                      + " | ".join(f"P{p['player']} home {p['home']} boat {p['with_boat']}" for p in res["players"]), flush=True)
            pending = {kn: s for kn, s in pending.items() if kn not in chosen and rnd + 1 < len(s)}
            rnd += 1
        # maps with no passing seed: keep the best-scoring attempt, regenerate it, flag it
        need_best = [(key, n) for key, _l, _c in MAPS for n in (1, 2) if (key, n) not in chosen]
        best_jobs = []
        for kn in need_best:
            best = max(tried[kn], key=lambda r: r["score"])
            best_jobs.append((kn[0], kn[1], best["seed"]))
        for key, n, seed, entry in pool.imap_unordered(export, best_jobs):
            chosen[(key, n)] = (seed, entry, check(key, cls[key], entry))
    report = {"thresholds": NEED, "maps": {}}
    cache = {"1": {}, "2": {}}
    for (key, n), (seed, entry, res) in sorted(chosen.items()):
        cache[str(n)][key] = entry
        report["maps"].setdefault(key, {"class": cls[key]})[f"p{n}"] = {
            "seed": seed, "valid": res["ok"], "attempts": len(tried[(key, n)]), "players": res["players"],
            "tried": [{"seed": t["seed"], "ok": t["ok"], "score": t["score"]} for t in tried[(key, n)]]}
    OUT.mkdir(exist_ok=True)
    (OUT / "map_validation.json").write_text(json.dumps(report, indent=1))
    print("\nmap              1p: seed valid (tries)   2p: seed valid (tries)   short of")
    for key, _l, _c in MAPS:
        m = report["maps"][key]
        short = sorted({s for p in m["p1"]["players"] + m["p2"]["players"] for s in p["short"]})
        print(f"{key:16s} {m['p1']['seed']:6d} {'yes' if m['p1']['valid'] else 'NO ':3s} ({m['p1']['attempts']:2d})      "
              f"{m['p2']['seed']:6d} {'yes' if m['p2']['valid'] else 'NO ':3s} ({m['p2']['attempts']:2d})      {', '.join(short)}")
    if args.dry_run:
        return
    dst = DATA / "named_map_cache.json"
    if dst.exists() and not (DATA / "named_map_cache_v4.json").exists():
        shutil.copy(dst, DATA / "named_map_cache_v4.json")
    dst.write_text(json.dumps(cache))
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
