#!/usr/bin/env python3
"""Unified AoE2:DE Scenario Editor extractor (Solo "1", 1v1 "2", and 8-Player FFA "8").

Extracts terrain bitmasks (water, amphibious, unbuildable, nofarm), resources (including
all painted forest terrains and submerged-wood filtering), walls/gates (including Gaia),
cliffs, Town Center 4x4 top-left origins, and per-player starting units for 1..8 players.

Usage:
  python tools/import_scenarios.py                         # 1v1 -> tables "1" and "2"
  python tools/import_scenarios.py --mode 8p --rebuild     # 8p  -> table "8" (.json.gz)
  python tools/import_scenarios.py --mode all --jobs 4     # all -> tables "1", "2", "8"
"""
from __future__ import annotations

import argparse
import ctypes
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT_1V1 = REPO.parent / "aoe2_revised" / "data" / "named_map_cache_real.json"
if not DEFAULT_OUT_1V1.parent.is_dir():
    DEFAULT_OUT_1V1 = REPO / "experiments" / "redesigned_suite" / "named_map_cache_1v1_real.json.gz"
DEFAULT_OUT_8P = REPO / "experiments" / "redesigned_suite" / "named_map_cache_8p_tiny_real.json.gz"
ARCHIVE_8P_DIR = REPO / "experiments" / "redesigned_suite" / "scenarios_8p_tiny"
ARCHIVE_1V1_DIR = REPO / "experiments" / "redesigned_suite" / "scenarios_1v1_tiny"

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
ALIASES = {
    "dorothea_quarry": ["dorathea quarry"],
    "african_clearing": ["clearing african"],
    "fortified_clearing": ["clearing fortified"],
}

WATER = {1, 15, 22, 23, 57, 58, 95, 96, 97, 98, 99, 114, 116, 130}
# Includes Mangrove Forest (55) and Reeds Shallows (90), which are amphibious + nofarm
SHALLOW = {4, 54, 55, 59, 90, 93, 94, 111, 115}
ICE = {35}
ICE_SOFT = {127}
ICE_NAVIGABLE = {26}
# All AoE2:DE painted forest terrain IDs (TerrainId.FOREST_*)
FOREST_TERRAINS = {
    10, 13, 17, 18, 19, 20, 21, 48, 49, 50, 55, 56,
    88, 89, 90, 91, 92, 104, 105, 106, 110, 112, 113, 128, 131, 132, 133,
}

HERD = {
    "sheep", "goat", "pig", "cow_a", "cow_b", "cow_c", "cow_d",
    "water_buffalo", "llama_a", "turkey", "goose", "yak", "camel", "zebu", "dromedary",
}
BOAR = {"wild_boar", "elephant", "rhinoceros", "rhino"}
DEER = {"deer", "ibex", "zebra", "ostrich", "gazelle", "elk", "wild_horse", "wild_camel", "javelina", "javalina"}
WOOD_NAMES = {"bush_a", "bush_b", "bush_c", "baobab", "acacia", "reeds"}
CLIFF_IDS = set(range(264, 274))

_STONE_WALL = {117, 81, 95, 663, 671}
_FORTIFIED_WALL = {155, 80, 92, 664, 672}
_PALISADE_WALL = {72, 791, 795, 799, 803}
_FORTIFIED_PALISADE = {119}
_STONE_GATE_CLOSED = {64, 88, 659, 667, 487, 490, 665, 673, 63, 85, 660, 668, 488, 491, 666, 674}
_STONE_GATE_OPEN = {78, 91, 661, 669, 67, 90, 662, 670}
_PALISADE_GATE_CLOSED = {789, 793, 797, 801, 792, 796, 800, 804}
_PALISADE_GATE_OPEN = {790, 794, 798, 802}


def discover_scenario_dirs(extra: list[str] | None = None) -> list[Path]:
    candidates: list[Path] = []
    if extra:
        candidates.extend(Path(p).expanduser() for p in extra)
    win_base = Path.home() / "Games" / "Age of Empires 2 DE"
    if win_base.is_dir():
        for prof in sorted(win_base.iterdir()):
            if prof.is_dir() and prof.name != "0":
                candidates.append(prof / "resources" / "_common" / "scenario")
    mac_base = Path.home() / "Library/Application Support/Feral Interactive/Age Of Empires II/VFS/User/Games/Age of Empires 2 DE"
    if mac_base.is_dir():
        for prof in sorted(mac_base.iterdir()):
            if prof.is_dir() and prof.name != "0":
                candidates.append(prof / "resources" / "_common" / "scenario")
    for arch in (ARCHIVE_8P_DIR, ARCHIVE_1V1_DIR):
        if arch.is_dir():
            candidates.append(arch)
    seen: set[Path] = set()
    out: list[Path] = []
    for c in candidates:
        rc = c.resolve() if c.exists() else c
        if c.is_dir() and rc not in seen:
            seen.add(rc)
            out.append(c)
    return out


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
    if spec is None:
        return None
    kind, blocks = spec
    return [int(player), kind, int(math.floor(x)), int(math.floor(y)), int(player), 1, 1, 1 if blocks else 0]


def terrain_flags(tid):
    """water, amphibious, unbuildable, nofarm for one scenario terrain id."""
    tid = int(tid)
    if tid in WATER:
        return 1, 0, 0, 0
    if tid in SHALLOW:
        return 0, 1, 0, 1
    if tid in ICE or tid in ICE_SOFT:
        return 0, 0, 1, 1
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
        if wet: water[i] = "1"
        if sail: amph[i] = "1"
        if blocked: unbuildable[i] = "1"
        if farmless: nofarm[i] = "1"
    return "".join(water), "".join(amph), "".join(unbuildable), "".join(nofarm)


def kind_of(n):
    if not n:
        return None
    if n.startswith("tree") or n in WOOD_NAMES: return "wood"
    if n == "gold_mine": return "gold"
    if n == "stone_mine": return "stone"
    if n in BOAR: return "boar"
    if n == "relic": return "relic"
    if n in ("forage_bush", "fruit_bush"): return "berries"
    if n in HERD: return "sheep"
    if n in DEER: return "deer"
    if n == "shore_fish": return "fish"
    if n.startswith("fish_"): return "deep_fish"
    return None


def add_bamboo_wood(terrain, resources, buildings, water: str | None = None, size: int | None = None):
    """Add wood nodes for painted forest terrains that have no explicit tree object on the tile."""
    occupied = {(x, y) for table in resources.values() for _, x, y in table}
    for _, _, x, y, _, width, height, *_ in buildings:
        occupied.update((x + dx, y + dy) for dy in range(height) for dx in range(width))
    target_bucket = 0 if 0 in resources else 1
    for tile in terrain:
        if int(tile.terrain_id) in FOREST_TERRAINS:
            x, y = tile.xy
            if (x, y) in occupied:
                continue
            if water is not None and size is not None and 0 <= x < size and 0 <= y < size:
                if water[y * size + x] == "1":
                    continue
            resources[target_bucket].append(["wood", x, y])
            occupied.add((x, y))


def _set_idle_priority() -> None:
    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00000040)
        except Exception:
            pass


def load(job):
    """Parse one .aoe2scenario file for up to 8 players."""
    key, path = job
    from AoE2ScenarioParser import settings
    settings.PRINT_STATUS_UPDATES = False
    settings.NOTIFY_UNKNOWN_BYTES = False
    from AoE2ScenarioParser.scenarios.aoe2_de_scenario import AoE2DEScenario
    from AoE2ScenarioParser.datasets.buildings import BuildingInfo
    from AoE2ScenarioParser.datasets.other import OtherInfo
    from AoE2ScenarioParser.datasets.units import UnitInfo

    name_by_id: dict[int, str] = {}
    for enum_cls in (UnitInfo, OtherInfo):
        for item in enum_cls:
            try:
                name_by_id.setdefault(int(item.ID), item.name.lower())
            except Exception:
                pass
    tc_id = int(BuildingInfo.TOWN_CENTER.ID)
    name_by_id[tc_id] = "town_center"

    scen = AoE2DEScenario.from_file(str(path))
    size = int(scen.map_manager.map_size)
    ter = scen.map_manager.terrain
    water, amph, unbuildable, nofarm = apply_terrain([int(t.terrain_id) for t in ter])
    unb_list = list(unbuildable)
    nf_list = list(nofarm)

    res: dict[int, list] = {p: [] for p in range(1, 9)}
    blds: list[list] = []
    starts: dict[int, list[int]] = {}
    start_units = {p: {"v": 0, "scout": 0, "ship": 0, "fish": 0} for p in range(1, 9)}
    vpos: dict[int, list[tuple[float, float]]] = {p: [] for p in range(1, 9)}

    for u in scen.unit_manager.get_all_units():
        p = int(u.player)
        if p > 8:
            continue
        uid = int(u.unit_const)
        nm = name_by_id.get(uid, "")

        # Impassable cliffs mark their 3x3 center tile unbuildable/nofarm without inventing new C++ building kinds
        if uid in CLIFF_IDS or nm.startswith("cliff_"):
            cx, cy = int(math.floor(u.x)), int(math.floor(u.y))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    tx, ty = cx + dx, cy + dy
                    if 0 <= tx < size and 0 <= ty < size:
                        unb_list[ty * size + tx] = "1"
                        nf_list[ty * size + tx] = "1"
            continue

        rec = structure_record(p, uid, u.x, u.y)
        if rec is not None:
            blds.append(rec)

        if 1 <= p <= 8:
            if uid == tc_id or nm == "town_center":
                tx, ty = int(round(u.x)) - 2, int(round(u.y)) - 2
                blds.append([p, "town_center", tx, ty, p, 4, 4])
                starts[p] = [p, tx, ty]
                continue
            if uid in (83, 293) or nm.startswith("villager"):
                start_units[p]["v"] += 1
                vpos[p].append((float(u.x), float(u.y)))
                continue
            if nm.startswith("scout") or nm in ("eagle_scout", "eagle_warrior"):
                start_units[p]["scout"] += 1
                continue
            if "transport" in nm:
                start_units[p]["ship"] += 1
                continue
            if "fishing" in nm:
                start_units[p]["fish"] += 1
                continue

        k = kind_of(nm)
        if k:
            x, y = int(math.floor(u.x)), int(math.floor(u.y))
            if k == "wood" and 0 <= x < size and 0 <= y < size and water[y * size + x] == "1":
                continue
            bucket = p if p >= 2 else 1
            res[bucket].append([k, x, y])

    add_bamboo_wood(ter, res, blds, water=water, size=size)
    for p in range(1, 9):
        if p not in starts and vpos[p]:
            cx = int(sum(x for x, _ in vpos[p]) / len(vpos[p]))
            cy = int(sum(y for _, y in vpos[p]) / len(vpos[p]))
            starts[p] = [p, cx, cy]

    return key, {
        "size": size,
        "water": water,
        "amph": amph,
        "nofarm": "".join(nf_list),
        "unbuildable": "".join(unb_list),
        "res": res,
        "res1": res[1],
        "res2": res[2],
        "blds": blds,
        "starts": starts,
        "su": start_units,
    }


def cache_building(index, row):
    blocks = row[7] if len(row) > 7 else 1
    return [index + 1000, row[1], row[2], row[3], row[0], row[5], row[6], blocks]


def entry(d, players: int):
    """Build a named_map_cache entry for `players` (1, 2, or up to 8)."""
    if "res" in d:
        res_rows = [row for p in range(1, players + 1) for row in d["res"].get(p, [])]
    else:
        res_rows = d["res1"] + (d["res2"] if players >= 2 else [])
    resources = [[i + 2, k, x, y] for i, (k, x, y) in enumerate(res_rows)]
    kept = [b for b in d["blds"] if b[0] == 0 or 1 <= b[0] <= players]
    blds = [cache_building(i, b) for i, b in enumerate(kept)]
    st = [[p, *v[1:]] for p, v in sorted(d["starts"].items()) if 1 <= p <= players]
    first = d["su"][1]
    result = {
        "size": d["size"],
        "water": d["water"],
        "amphibious": d["amph"],
        "unbuildable": d["unbuildable"],
        "nofarm": d["nofarm"],
        "resources": resources,
        "buildings": blds,
        "starts": st,
        "n_players_found": len(st),
        "start_villagers": first["v"] if first["v"] else -1,
        "start_scouts": first["scout"],
        "start_transports": first["ship"],
        "start_fishing_ships": first["fish"],
    }
    if players == 2 and 2 in d["su"]:
        second = d["su"][2]
        result["player_two_starting_units"] = {
            "villagers": second["v"] if second["v"] else -1,
            "scouts": second["scout"],
            "transports": second["ship"],
            "fishing_ships": second["fish"],
        }
    elif players > 2:
        result["player_starting_units"] = {
            str(p): {
                "villagers": d["su"][p]["v"] if d["su"][p]["v"] else -1,
                "scouts": d["su"][p]["scout"],
                "transports": d["su"][p]["ship"],
                "fishing_ships": d["su"][p]["fish"],
            }
            for p in range(1, players + 1)
            if p in d["su"]
        }
    return result


def layout_sha256(ent: dict) -> str:
    payload = json.dumps({
        "water": ent["water"],
        "amphibious": ent["amphibious"],
        "nofarm": ent["nofarm"],
        "unbuildable": ent["unbuildable"],
        "resources": [[r[1], r[2], r[3]] for r in ent["resources"]],
        "buildings": [[b[1], b[2], b[3], b[4], b[7]] for b in ent["buildings"]],
        "starts": ent["starts"],
    }, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _canon_map_from_stem(raw_map: str) -> str | None:
    norm = re.sub(r"\s+", " ", raw_map.strip().lower())
    underscored = norm.replace(" ", "_")
    if underscored in MAPS:
        return underscored
    for canon, aliases in ALIASES.items():
        if norm in aliases:
            return canon
    return None


def scan_jobs(scen_dirs: list[Path], tag_pattern: str, token_guard: str, archive_dir: Path | None = None) -> list[tuple[str, Path]]:
    rx = re.compile(rf"^(.+?)\s+{tag_pattern}\s+seed\s+(\d+)\.aoe2scenario$", re.I)
    chosen: dict[str, Path] = {}
    for d in scen_dirs:
        if not d.is_dir():
            continue
        for fp in sorted(d.glob("*.aoe2scenario"), key=lambda p: ("  " in p.name, p.name.lower())):
            low = fp.name.lower()
            if low.count(token_guard) > 1 or low.count("seed") > 1:
                continue
            m = rx.match(fp.name)
            if not m or not fp.is_file() or fp.stat().st_size <= 1024:
                continue
            canon = _canon_map_from_stem(m.group(1))
            if canon is None:
                continue
            seed = int(m.group(2))
            key = f"{canon}#{seed}"
            if archive_dir is not None and d.resolve() != archive_dir.resolve():
                archive_dir.mkdir(parents=True, exist_ok=True)
                dst = archive_dir / f"{canon.replace('_', ' ')} {token_guard} ffa seed {seed}.aoe2scenario" if token_guard == "8p" else archive_dir / fp.name
                if not dst.is_file() or dst.stat().st_size != fp.stat().st_size:
                    shutil.copy2(fp, dst)
            chosen.setdefault(key, fp)
    return sorted(chosen.items())


def _read_cache(path: Path) -> dict:
    if not path.is_file():
        return {}
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(path.read_text(encoding="utf-8"))


def _write_cache(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gz":
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(data, f, separators=(",", ":"))
    else:
        path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")


def run_import(
    mode: str = "1v1",
    jobs: int = 4,
    scen_dirs: list[str] | None = None,
    out_path: str | None = None,
    rebuild: bool = False,
    dedup: bool = False,
) -> dict:
    _set_idle_priority()
    dirs = discover_scenario_dirs(scen_dirs)
    target = Path(out_path) if out_path else (DEFAULT_OUT_8P if mode == "8p" else DEFAULT_OUT_1V1)
    cache = {} if rebuild else _read_cache(target)

    specs = []
    if mode in ("1v1", "all"):
        specs.append(("1v1", r"1v1", "1v1", ARCHIVE_1V1_DIR, ("1", "2")))
    if mode in ("8p", "all"):
        specs.append(("8p", r"8p\s+ffa", "8p", ARCHIVE_8P_DIR, ("8",)))

    for label, pat, guard, arch, tables in specs:
        for t in tables:
            cache.setdefault(t, {})
        found = scan_jobs(dirs, pat, guard, archive_dir=arch)
        found_map = dict(found)
        if found_map and not rebuild:
            for t in tables:
                for stale_k in [k for k in cache[t] if k not in found_map]:
                    cache[t].pop(stale_k, None)
        todo = [
            (k, str(fp))
            for k, fp in found
            if rebuild or any(k not in cache[t] for t in tables)
        ]
        print(f"[{label}] {len(found)} scenarios discovered ({len(todo)} to parse) across {len(dirs)} dir(s)", flush=True)
        if todo:
            if jobs > 1 and len(todo) > 1:
                with Pool(jobs, initializer=_set_idle_priority) as pool:
                    for key, d in pool.imap_unordered(load, todo):
                        for t in tables:
                            cache[t][key] = entry(d, int(t))
            else:
                for item in todo:
                    key, d = load(item)
                    for t in tables:
                        cache[t][key] = entry(d, int(t))

        def _dedup_rank(k: str) -> tuple:
            seed_n = int(k.split("#", 1)[1]) if "#" in k else 999
            fp = found_map.get(k)
            mt = fp.stat().st_mtime if (fp is not None and fp.exists()) else float("inf")
            return (0 if seed_n == 0 else 1, mt, seed_n, k)

        primary_t = tables[-1]
        by_hash: dict[str, list[str]] = {}
        for k in sorted(cache[primary_t].keys(), key=_dedup_rank):
            h = layout_sha256(cache[primary_t][k])
            by_hash.setdefault(h, []).append(k)
        dups = [ks for ks in by_hash.values() if len(ks) > 1]
        if dups:
            dup_count = sum(len(ks) - 1 for ks in dups)
            print(f"[{label}] WARNING: {dup_count} duplicate layout(s) across {len(dups)} group(s) (sample: {dups[0][:5]})", flush=True)
            if dedup:
                drop = {k for ks in dups for k in ks[1:]}
                for t in tables:
                    for k in drop:
                        cache[t].pop(k, None)
                print(f"[{label}] Removed {len(drop)} duplicate layout entries (--dedup)", flush=True)

    _write_cache(target, cache)
    size_mb = target.stat().st_size / 1e6
    counts = {k: len(v) for k, v in cache.items() if isinstance(v, dict)}
    print(f"Wrote {target} ({size_mb:.2f} MB) | entries={counts}", flush=True)
    return cache


def main() -> int:
    ap = argparse.ArgumentParser(description="Unified Scenario Editor map extractor (1v1, solo, and 8p FFA).")
    ap.add_argument("--mode", choices=("1v1", "8p", "all"), default="1v1")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--scen-dir", action="append", dest="scen_dirs", help="Additional scenario folder(s) to scan")
    ap.add_argument("--out", default=None, help="Output .json or .json.gz path")
    ap.add_argument("--rebuild", action="store_true", help="Re-parse all scenarios instead of incremental update")
    ap.add_argument("--dedup", action="store_true", help="Drop duplicate layout SHA-256 entries after the first")
    args = ap.parse_args()
    run_import(mode=args.mode, jobs=args.jobs, scen_dirs=args.scen_dirs, out_path=args.out, rebuild=args.rebuild, dedup=args.dedup)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
