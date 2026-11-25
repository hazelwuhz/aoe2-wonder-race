"""Build aoe2_revised/data/named_map_cache_real.json from the Scenario Editor samples saved on 17-19 Nov 2026.

Keys are "<map>#<seed>" for the 20 named maps; tables "2" (both players, as saved) and "1" (player 1 only: player 2's start
objects and owned units dropped, the rest of the map kept). Terrain classes: deep/medium water = water, ordinary shallows =
amphibious + nofarm. Trees, mines, animals, relics and fish become resource nodes (tile = floor of the unit position).
Read-only on the scenario files. Usage: python3 tools/import_scenarios.py [--jobs 4]
"""
import argparse, json, math, os, re, sys
from multiprocessing import Pool
SCEN = os.path.expanduser("~/Library/Application Support/Feral Interactive/Age Of Empires II/VFS/User/Games/Age of Empires 2 DE/76561198603186953/resources/_common/scenario")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "aoe2_revised", "data", "named_map_cache_real.json")
MAPS = ["pilgrims", "migration", "pacific_islands", "bog_islands", "salt_marsh", "nomad", "city_of_lakes", "alpine_lakes", "crater_lake", "socotra",
        "border_dispute", "chaos_pit", "mired", "enclosed", "shipwreck", "dorothea_quarry", "crater", "volcanic_island", "graupel", "water_nomad"]
WATER = {1, 15, 22, 23, 57, 58, 95, 96, 97, 98, 99, 114, 116, 130}
SHALLOW = {4, 54, 59, 93, 94, 111, 115}
HERD = {"sheep", "goat", "pig", "cow_a", "cow_b", "cow_c", "cow_d", "water_buffalo", "llama_a", "turkey", "goose", "yak", "camel", "zebu", "dromedary"}
DEER = {"deer", "ibex", "zebra", "ostrich", "gazelle", "elk", "wild_horse", "wild_camel", "javelina"}


def kind_of(n):
    if n.startswith("tree"): return "wood"
    if n == "gold_mine": return "gold"
    if n == "stone_mine": return "stone"
    if n == "wild_boar": return "boar"
    if n == "relic": return "relic"
    if n == "forage_bush": return "berries"
    if n in HERD: return "sheep"
    if n in DEER: return "deer"
    if n == "shore_fish": return "fish"
    if n.startswith("fish_"): return "deep_fish"
    return None


def load(job):
    key, path = job
    from AoE2ScenarioParser import settings
    settings.PRINT_STATUS_UPDATES = False
    settings.NOTIFY_UNKNOWN_BYTES = False
    from AoE2ScenarioParser.scenarios.aoe2_de_scenario import AoE2DEScenario
    from AoE2ScenarioParser.datasets.units import UnitInfo
    from AoE2ScenarioParser.datasets.other import OtherInfo
    NAME = {}
    for E in (UnitInfo, OtherInfo):
        for m in E:
            try: NAME.setdefault(int(m.ID), m.name.lower())
            except Exception: pass
    s = AoE2DEScenario.from_file(path)
    size = s.map_manager.map_size
    ter = s.map_manager.terrain
    water = ["0"] * (size * size); amph = list(water); nofarm = list(water)
    for i, t in enumerate(ter):
        tid = int(t.terrain_id)
        if tid in WATER: water[i] = "1"
        elif tid in SHALLOW: amph[i] = "1"; nofarm[i] = "1"
    units = s.unit_manager.get_all_units()
    res, blds, starts = {1: [], 2: []}, [], {}
    start_units = {1: {"v": 0, "scout": 0, "ship": 0, "fish": 0}, 2: {"v": 0, "scout": 0, "ship": 0, "fish": 0}}
    vpos = {1: [], 2: []}
    for u in units:
        p = int(u.player); nm = NAME.get(int(u.unit_const), "")
        if p in (1, 2):
            if nm == "town_center":
                blds.append([p, "town_center", int(round(u.x)) - 2, int(round(u.y)) - 2, p, 4, 4]); starts[p] = [p, int(round(u.x)) - 2, int(round(u.y)) - 2]
            elif int(u.unit_const) in (83, 293): start_units[p]["v"] += 1; vpos[p].append((u.x, u.y))
            elif nm.startswith("scout"): start_units[p]["scout"] += 1
            elif "transport" in nm: start_units[p]["ship"] += 1
            elif "fishing" in nm: start_units[p]["fish"] += 1
        k = kind_of(nm)
        if k:
            for table in ((1, 2) if p in (0,) else (p,)):
                pass
            owner = p
            item = [k, int(math.floor(u.x)), int(math.floor(u.y))]
            res[1 if owner != 2 else 2].append(item) if False else None
            (res[1] if owner != 2 else res[2]).append(item)
            if owner != 1 and owner != 2: res[2].append(item) if False else None
    for p in (1, 2):
        if p not in starts and vpos[p]:
            starts[p] = [p, int(sum(x for x, _ in vpos[p]) / len(vpos[p])), int(sum(y for _, y in vpos[p]) / len(vpos[p]))]
    # gaia/P1 objects -> res[1]; P2-owned -> res[2]
    return key, {"size": size, "water": "".join(water), "amph": "".join(amph), "nofarm": "".join(nofarm), "res1": res[1], "res2": res[2],
                 "blds": blds, "starts": starts, "su": start_units}


def entry(d, players):
    res = d["res1"] + (d["res2"] if players == 2 else [])
    resources = [[i + 2, k, x, y] for i, (k, x, y) in enumerate(res)]
    blds = [[i + 1000, k, x, y, o, w, h] for i, (o, k, x, y, _, w, h) in enumerate([b for b in d["blds"] if players == 2 or b[0] == 1])]
    st = [[p, *v[1:]] for p, v in sorted(d["starts"].items(), key=lambda kv: kv[0]) if players == 2 or p == 1]
    su = d["su"][1]
    ships = su["ship"]
    return {"water": d["water"], "amphibious": d["amph"], "unbuildable": "0" * (d["size"] ** 2), "nofarm": d["nofarm"], "resources": resources,
            "buildings": blds, "starts": st, "start_villagers": su["v"] if su["v"] else -1, "start_scouts": su["scout"], "start_transports": ships,
            "start_fishing_ships": su["fish"]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=4); a = ap.parse_args()
    files = os.listdir(SCEN); jobs = []
    for m in MAPS:
        for seed in range(10):
            names = [m.replace("_", " ")] + (["dorathea quarry"] if m == "dorothea_quarry" else [])
            cand = [f for f in files for n in names if re.fullmatch(re.escape(n) + r" 1v1 seed +%d\.aoe2scenario" % seed, f)]
            cand.sort(key=lambda f: ("  " in f, f))
            if cand: jobs.append((f"{m}#{seed}", os.path.join(SCEN, cand[0])))
    print(len(jobs), "scenario files", flush=True)
    out = {"1": {}, "2": {}}
    with Pool(a.jobs) as pool:
        for key, d in pool.imap_unordered(load, jobs):
            out["2"][key] = entry(d, 2); out["1"][key] = entry(d, 1)
            print("ok", key, len(d["res1"]), d["starts"], flush=True)
    json.dump(out, open(OUT, "w"))
    print("wrote", OUT, os.path.getsize(OUT) // 1024, "KB")


if __name__ == "__main__":
    main()
