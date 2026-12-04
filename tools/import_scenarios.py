"""Build aoe2_revised/data/named_map_cache_real.json from Scenario Editor samples.

Keys are "<map>#<seed>"; tables "2" (both players) and "1" (player 1 only).
Terrain: deep/medium water=water, shallows=amphibious+nofarm. Ice and Ice (Soft)
are walkable and unbuildable. Ice, Navigable is also sailable, and still refuses
farms, houses, Town Centers, and docks. Trees/mines/animals/relics/fish become
resource nodes. Starting walls and gates are kept: a closed
piece blocks its tile, and an open gate does not. Read-only.
Usage: python3 tools/import_scenarios.py [--jobs 4]
"""
import argparse, json, math, os, re, sys
from multiprocessing import Pool
SCEN = os.path.expanduser("~/Library/Application Support/Feral Interactive/Age Of Empires II/VFS/User/Games/Age of Empires 2 DE/76561198603186953/resources/_common/scenario")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "aoe2_revised", "data", "named_map_cache_real.json")
# All maps with at least one saved scenario file (sorted). dorathea_quarry is an
# alternate spelling for dorothea_quarry; both are handled via the ALIASES table.
MAPS = [
    "acclivity", "acropolis", "african_clearing", "aftermath", "alpine_lakes",
    "amazon_tunnel", "aquarena", "arabia", "arabian_desert", "archipelago",
    "arena", "atacama", "baltic", "black_forest", "bog_islands", "bogland",
    "border_dispute", "br_battle_on_ice", "br_el_dorado", "br_fall_of_axum",
    "br_fall_of_rome", "br_majapahit_empire", "budapest", "canals", "capricious",
    "cenotes", "chaos_pit", "city_of_lakes", "cliffbound", "coastal",
    "coastal_forest", "continental", "crater", "crater_lake", "crossroads",
    "crownwood", "ctr_monsoon", "ctr_pyramid_descent", "ctr_random", "ctr_spiral",
    "dingos", "dorothea_quarry", "dunesprings", "enclosed", "eruption",
    "fortified_clearing", "fortress", "four_lakes", "frigid_lake", "ghost_lake",
    "glacis", "glade", "gold_rush", "golden_pit", "golden_stream", "golden_swamp",
    "graupel", "graveyards", "greenland", "haboob", "hamburger", "hengehold",
    "hideout", "highland", "hill_fort", "hollow_woodlands", "islands", "isthmus",
    "karsts", "kawasan", "kilimanjaro", "land_madness", "land_nomad", "loch_ness",
    "lombardia", "lowland", "mangrove_jungle", "marketplace", "meadow",
    "mediterranean", "megarandom", "metropolis", "michi", "migration", "mired",
    "moats", "mongolia", "morass", "mountain_dunes", "mountain_pass",
    "mountain_range", "mountain_ridge", "murkwood", "nile_delta", "nomad",
    "northern_isles", "oasis", "pacific_islands", "paradise_island", "pilgrims",
    "prairie", "qs_arabia", "qs_arena", "qs_black_forest", "qs_fortified_clearing",
    "qs_glade", "qs_nomad", "qs_runestones", "rampart", "ravines", "ring_fortress",
    "river_divide", "rivers", "runestones", "sacred_springs", "salt_marsh",
    "sandbank", "sandrift", "sardis", "scandinavia", "seasons", "seize_the_mountain",
    "serengeti", "sherwood_forest", "shipwreck", "shoals", "shrubland", "socotra",
    "steppe", "stonefront", "stranded", "team_glaciers", "team_islands", "team_moats",
    "thames", "the_passage", "valley", "volcanic_island", "vulpine", "wade",
    "water_nomad", "wolf_hill", "yucatan",
]
# Alternate folder spellings that map to the canonical key above.
ALIASES = {"dorothea_quarry": ["dorathea quarry"]}
WATER = {1, 15, 22, 23, 57, 58, 95, 96, 97, 98, 99, 114, 116, 130}
SHALLOW = {4, 54, 59, 93, 94, 111, 115}
# Scenario Editor ids, not the dat names (those swap Ice and Ice, Navigable).
# Confirmed saved ids: Ice, Navigable 26; Ice 35; Ice (Soft) 127.
# https://ageofempires.fandom.com/wiki/Scenario_Editor_(Age_of_Empires_II)#Terrain_files
ICE = {35}
ICE_SOFT = {127}
ICE_NAVIGABLE = {26}
HERD = {"sheep", "goat", "pig", "cow_a", "cow_b", "cow_c", "cow_d", "water_buffalo", "llama_a", "turkey", "goose", "yak", "camel", "zebu", "dromedary"}
DEER = {"deer", "ibex", "zebra", "ostrich", "gazelle", "elk", "wild_horse", "wild_camel", "javelina"}


# Scenario Editor building ids. Each piece is one tile.
# Closed gates and foundations block. Open leaves do not. Arena.rms places stone wall 117
# (includes/walls.inc WALL_TYPE) for every player; the gate ids are the editor objects
# from AoE2ScenarioParser BuildingInfo and the Conquerors open/closed pairs.
_STONE_WALL = {117, 81, 95, 663, 671}  # wall plus the stone stubs stored beside a gate
_FORTIFIED_WALL = {155, 80, 92, 664, 672}
_PALISADE_WALL = {72, 791, 795, 799, 803}
_FORTIFIED_PALISADE = {119}
_STONE_GATE_CLOSED = {64, 88, 659, 667, 487, 490, 665, 673, 63, 85, 660, 668, 488, 491, 666, 674}
_STONE_GATE_OPEN = {78, 91, 661, 669, 67, 90, 662, 670}
_PALISADE_GATE_CLOSED = {789, 793, 797, 801, 792, 796, 800, 804}
_PALISADE_GATE_OPEN = {790, 794, 798, 802}


def barrier_of(unit_const):
    """(kind, blocks_movement) for a wall or gate, else None."""
    uid = int(unit_const)
    if uid in _STONE_WALL: return "stone_wall", True
    if uid in _FORTIFIED_WALL: return "fortified_wall", True
    if uid in _PALISADE_WALL: return "palisade_wall", True
    if uid in _FORTIFIED_PALISADE: return "fortified_palisade_wall", True
    if uid in _STONE_GATE_CLOSED: return "stone_gate", True
    if uid in _STONE_GATE_OPEN: return "stone_gate", False
    if uid in _PALISADE_GATE_CLOSED: return "palisade_gate", True
    if uid in _PALISADE_GATE_OPEN: return "palisade_gate", False
    return None


def structure_record(player, unit_const, x, y):
    """Cache row for one editor wall or gate: owner, kind, tile, footprint, blocks."""
    spec = barrier_of(unit_const)
    if spec is None: return None
    kind, blocks = spec
    return [int(player), kind, int(math.floor(x)), int(math.floor(y)), int(player), 1, 1, 1 if blocks else 0]


def terrain_flags(tid):
    """water, amphibious, unbuildable, nofarm for one scenario terrain id."""
    tid = int(tid)
    if tid in WATER:
        return 1, 0, 0, 0
    if tid in SHALLOW:
        return 0, 1, 0, 1
    # Ice and Ice (Soft): land units walk. Ships do not. Nothing is built.
    if tid in ICE or tid in ICE_SOFT:
        return 0, 0, 1, 1
    # Ice, Navigable: land units and ships both cross. Buildings, farms, and docks do not.
    if tid in ICE_NAVIGABLE:
        return 0, 1, 1, 1
    return 0, 0, 0, 0


def apply_terrain(terrain_ids):
    n = len(terrain_ids)
    water = ["0"] * n
    amph = ["0"] * n
    unbuildable = ["0"] * n
    nofarm = ["0"] * n
    for i, tid in enumerate(terrain_ids):
        wet, sail, blocked, farmless = terrain_flags(tid)
        if wet:
            water[i] = "1"
        if sail:
            amph[i] = "1"
        if blocked:
            unbuildable[i] = "1"
        if farmless:
            nofarm[i] = "1"
    return "".join(water), "".join(amph), "".join(unbuildable), "".join(nofarm)


def kind_of(n):
    if n.startswith("tree") or n in ("bush_a", "bush_b"): return "wood"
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


def add_bamboo_wood(terrain, resources, buildings):
    # Bamboo forest can be painted directly as terrain, with no tree object.
    # Keep explicit resources authoritative where both records share a tile.
    occupied = {(x, y) for table in resources.values() for _, x, y in table}
    for _, _, x, y, _, width, height, *_ in buildings:
        occupied.update((x + dx, y + dy) for dy in range(height) for dx in range(width))
    for tile in terrain:
        if int(tile.terrain_id) == 18:  # FOREST_BAMBOO
            x, y = tile.xy
            if (x, y) not in occupied:
                resources[1].append(["wood", x, y])


def load(job):
    key, path = job
    from AoE2ScenarioParser import settings
    settings.PRINT_STATUS_UPDATES = False
    settings.NOTIFY_UNKNOWN_BYTES = False
    from AoE2ScenarioParser.scenarios.aoe2_de_scenario import AoE2DEScenario
    from AoE2ScenarioParser.datasets.units import UnitInfo
    from AoE2ScenarioParser.datasets.other import OtherInfo
    from AoE2ScenarioParser.datasets.buildings import BuildingInfo
    NAME = {}
    for E in (UnitInfo, OtherInfo):
        for m in E:
            try: NAME.setdefault(int(m.ID), m.name.lower())
            except Exception: pass
    # Town Center is building 109. The unit and miscellaneous datasets do not list it,
    # so a name lookup there dropped every starting Town Center.
    NAME[int(BuildingInfo.TOWN_CENTER.ID)] = "town_center"
    s = AoE2DEScenario.from_file(path)
    size = s.map_manager.map_size
    ter = s.map_manager.terrain
    water, amph, unbuildable, nofarm = apply_terrain([int(t.terrain_id) for t in ter])
    units = s.unit_manager.get_all_units()
    res, blds, starts = {1: [], 2: []}, [], {}
    start_units = {1: {"v": 0, "scout": 0, "ship": 0, "fish": 0}, 2: {"v": 0, "scout": 0, "ship": 0, "fish": 0}}
    vpos = {1: [], 2: []}
    for u in units:
        p = int(u.player); uid = int(u.unit_const); nm = NAME.get(uid, "")
        rec = structure_record(p, uid, u.x, u.y)
        if rec and p in (0, 1, 2): blds.append(rec)
        if p in (1, 2):
            if uid == int(BuildingInfo.TOWN_CENTER.ID) or nm == "town_center":
                blds.append([p, "town_center", int(round(u.x)) - 2, int(round(u.y)) - 2, p, 4, 4]); starts[p] = [p, int(round(u.x)) - 2, int(round(u.y)) - 2]
            elif int(u.unit_const) in (83, 293): start_units[p]["v"] += 1; vpos[p].append((u.x, u.y))
            elif nm.startswith("scout"): start_units[p]["scout"] += 1
            elif "transport" in nm: start_units[p]["ship"] += 1
            elif "fishing" in nm: start_units[p]["fish"] += 1
        k = kind_of(nm)
        if k:
            x, y = math.floor(u.x), math.floor(u.y)
            # Water is distinct from navigable shallows. A submerged wood
            # object is excluded from the economy without moving it to land.
            if k == "wood" and 0 <= x < size and 0 <= y < size and water[y * size + x] == "1":
                continue
            res[2 if p == 2 else 1].append([k, x, y])
    add_bamboo_wood(ter, res, blds)
    for p in (1, 2):
        if p not in starts and vpos[p]:
            starts[p] = [p, int(sum(x for x, _ in vpos[p]) / len(vpos[p])), int(sum(y for _, y in vpos[p]) / len(vpos[p]))]
    # gaia/P1 objects -> res[1]; P2-owned -> res[2]
    return key, {"size": size, "water": water, "amph": amph, "nofarm": nofarm, "unbuildable": unbuildable,
                 "res1": res[1], "res2": res[2], "blds": blds, "starts": starts, "su": start_units}


def cache_building(index, row):
    blocks = row[7] if len(row) > 7 else 1
    return [index + 1000, row[1], row[2], row[3], row[0], row[5], row[6], blocks]


def entry(d, players):
    res = d["res1"] + (d["res2"] if players == 2 else [])
    resources = [[i + 2, k, x, y] for i, (k, x, y) in enumerate(res)]
    kept = [b for b in d["blds"] if players == 2 or b[0] in (0, 1)]
    blds = [cache_building(i, b) for i, b in enumerate(kept)]
    st = [[p, *v[1:]] for p, v in sorted(d["starts"].items()) if players == 2 or p == 1]
    first = d["su"][1]
    result = {"water": d["water"], "amphibious": d["amph"], "unbuildable": d["unbuildable"], "nofarm": d["nofarm"],
              "resources": resources, "buildings": blds, "starts": st, "start_villagers": first["v"],
              "start_scouts": first["scout"], "start_transports": first["ship"], "start_fishing_ships": first["fish"]}
    if players == 2:
        second = d["su"][2]
        result["player_two_starting_units"] = {"villagers": second["v"], "scouts": second["scout"],
                                              "transports": second["ship"], "fishing_ships": second["fish"]}
    return result


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=4); a = ap.parse_args()
    files = os.listdir(SCEN); jobs = []
    for m in MAPS:
        for seed in range(10):
            names = [m.replace("_", " ")] + ALIASES.get(m, [])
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
