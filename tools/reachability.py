"""Which resources a player can reach on each named map (15 Nov 2026).

Solved exactly on the cached map (the same tiles the C++ engine loads):
  walkable  = not water and not a blocking node (trees, gold, stone, berries) and not a building
  on foot   = a node with at least one 8-neighbour tile in the start's 4-connected walkable region
              (the same reachability rule as the engine's A*)
  by ship   = a node next to some other land region that touches the same body of water as the
              start region (a transport can carry villagers there); fish: in the water body that
              touches the start region (a dock on the home coast reaches it)
Start = the Town Center's free neighbour tiles, or the start tile for Nomad maps; a start on water
(villagers aboard a ship) uses the nearest land tile. Amounts use mechanics.json node amounts.
Writes reachability.json and prints a table.
"""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "aoe2_revised" / "data"
N = 120
KINDS = ["wood", "gold", "stone", "berries", "sheep", "deer", "boar", "fish", "deep_fish"]


def main():
    mech = json.loads((DATA / "mechanics.json").read_text())["resources"]
    cache = json.loads((DATA / "named_map_cache.json").read_text())["1"]
    out = {}
    for key, v in cache.items():
        water = v["water"]
        block = set()
        for r in v["resources"]:
            if not mech[r[1]].get("passable", True):
                block.add((r[2], r[3]))
        for b in v["buildings"]:
            for dx in range(b[5]):
                for dy in range(b[6]):
                    block.add((b[2] + dx, b[3] + dy))
        land = lambda x, y: 0 <= x < N and 0 <= y < N and water[y * N + x] == "0"
        walk = lambda x, y: land(x, y) and (x, y) not in block
        # label walkable land regions
        region = {}
        rid = 0
        for y in range(N):
            for x in range(N):
                if walk(x, y) and (x, y) not in region:
                    q = deque([(x, y)])
                    region[(x, y)] = rid
                    while q:
                        cx, cy = q.popleft()
                        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            n = (cx + dx, cy + dy)
                            if walk(*n) and n not in region:
                                region[n] = rid
                                q.append(n)
                    rid += 1
        # label water bodies
        wbody = {}
        wid = 0
        for y in range(N):
            for x in range(N):
                if water[y * N + x] == "1" and (x, y) not in wbody:
                    q = deque([(x, y)])
                    wbody[(x, y)] = wid
                    while q:
                        cx, cy = q.popleft()
                        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                            nx, ny = cx + dx, cy + dy
                            if 0 <= nx < N and 0 <= ny < N and water[ny * N + nx] == "1" and (nx, ny) not in wbody:
                                wbody[(nx, ny)] = wid
                                q.append((nx, ny))
                    wid += 1
        # start region(s)
        sx, sy = v["starts"][0][1], v["starts"][0][2]
        tc = [b for b in v["buildings"] if b[1] == "town_center"]
        seeds = []
        if tc:
            b = tc[0]
            for x in range(b[2] - 1, b[2] + b[5] + 1):
                for y in range(b[3] - 1, b[3] + b[6] + 1):
                    if (x, y) in region:
                        seeds.append(region[(x, y)])
        else:
            best = None
            for (x, y), r in region.items():
                d = (x - sx) ** 2 + (y - sy) ** 2
                if best is None or d < best[0]:
                    best = (d, r)
            seeds = [best[1]] if best else []
        home = set(seeds)
        size_home = sum(1 for r in region.values() if r in home)
        # water bodies touching home, and land regions touching those bodies
        def touching_water(regs):
            ws = set()
            for (x, y), r in region.items():
                if r in regs:
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            if (x + dx, y + dy) in wbody:
                                ws.add(wbody[(x + dx, y + dy)])
            return ws
        home_water = touching_water(home)
        ship_regions = set()
        for (x, y), r in region.items():
            if r in home:
                continue
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if wbody.get((x + dx, y + dy)) in home_water:
                        ship_regions.add(r)
        row = {"home_tiles": size_home, "town_center": bool(tc), "kinds": {}}
        for k in KINDS:
            nodes = [(r[2], r[3]) for r in v["resources"] if r[1] == k]
            foot = ship = 0
            for x, y in nodes:
                if k in ("fish", "deep_fish"):
                    if wbody.get((x, y)) in home_water:
                        foot += 1
                    continue
                adj = {region.get((x + dx, y + dy)) for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
                if (x, y) in region:
                    adj.add(region[(x, y)])
                if adj & home:
                    foot += 1
                elif adj & ship_regions:
                    ship += 1
            amt = mech[k]["amount"]
            row["kinds"][k] = {"total": len(nodes), "on_foot": foot, "by_ship_only": ship,
                               "amount_on_foot": foot * amt, "amount_total": len(nodes) * amt}
        out[key] = row
    (Path(__file__).resolve().parents[1] / "results_v4").mkdir(exist_ok=True)
    (Path(__file__).resolve().parents[1] / "results_v4" / "reachability.json").write_text(json.dumps(out, indent=1))
    hdr = f"{'map':16s} {'home':>5s} TC  " + "  ".join(f"{k[:6]:>13s}" for k in KINDS)
    print(hdr)
    for key, row in out.items():
        cells = []
        for k in KINDS:
            c = row["kinds"][k]
            s = f"{c['on_foot']}/{c['total']}" + (f"+{c['by_ship_only']}s" if c["by_ship_only"] else "")
            cells.append(f"{s:>13s}")
        print(f"{key:16s} {row['home_tiles']:5d} {'y' if row['town_center'] else 'n'}   " + "  ".join(cells))


if __name__ == "__main__":
    main()
