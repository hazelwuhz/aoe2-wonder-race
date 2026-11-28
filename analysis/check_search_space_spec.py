#!/usr/bin/env python3
"""Check SEARCH_SPACE.md against the C++ search-space mappings.

The coordinate names, bounds, kinds, defaults, and subset membership are read
from the sources. Unit strings and the short behavior notes live in this file.
`python3 analysis/check_search_space_spec.py` fails when the checked-in spec
differs from that rendering. `--write` refreshes the markdown.
"""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = "search-space-119-1"
SPEC = ROOT / "SEARCH_SPACE.md"

UNITS = {
    "feudal_villager_count": "villagers",
    "lumber_at": "villagers",
    "mill_at": "villagers",
    "barracks_at": "villagers",
    "house_margin": "free population slots",
    "food_before_wood": "villagers",
    "boar_retreat_distance": "tiles",
    "boar_lure_at": "villagers",
    "berry_villagers": "villagers",
    "wood_stage[0]": "villagers",
    "wood_stage[1]": "villagers",
    "wood_stage[2]": "villagers",
    "gold_at[1]": "villagers",
    "gold_at[2]": "villagers",
    "loom_at": "villagers",
    "farm_at": "villagers",
    "farm_count": "farms",
    "castle_villager_count": "villagers",
    "imperial_villager_count": "villagers",
    "sheep_at_tc_count": "sheep",
    "per_boar": "villagers",
    "dba_at": "villagers",
    "ferry_wait_villagers": "villagers",
    "ferry_passengers": "villagers",
    "extra_town_centers": "Town Centers",
    "market_at": "villagers",
    "sell_food_above": "food",
    "sell_wood_above": "wood",
    "sell_stone_above": "stone",
    "buy_food_below": "food",
    "buy_wood_below": "wood",
    "buy_stone_below": "stone",
    "villagers_kept_at_main": "villagers",
    "villagers_to_new_island": "villagers",
    "villagers_per_other_island": "villagers",
    "builder_busy_weight": "tiles",
    "builder_carry_weight": "tiles per carried unit",
    "boar_lure_max_distance": "tiles",
    "boar_lure_count": "boars",
    "lure_max_carry": "carried resource",
    "hunt_max_carry": "carried resource",
    "boar_extra_hunters": "villagers",
    "lure_include_returning": "0 or 1",
    "age_farm_cap": "farms",
    "max_villagers_per_node": "villagers",
    "age_wood_min": "villagers",
    "age_wood_fraction": "share of villagers",
    "age_food_min": "villagers",
    "age_food_fraction": "share of villagers",
    "age_gold_min": "villagers",
    "age_gold_fraction": "share of villagers",
    "age_research_wood_min": "villagers",
    "age_research_wood_fraction": "share of villagers",
    "ferry_take_builders": "0 or 1",
    "rebalance_count": "villagers per decision",
    "rebalance_carry_limit": "carried resource",
    "recent_hit_seconds": "seconds",
    "pull_builders_when_wood_short": "0 or 1",
    "no_tc_wood_fraction": "share of villagers",
    "tc_farm_radius": "tiles",
    "mill_farm_radius": "tiles",
    "farm_max_distance": "tiles",
    "wood_camp_distance": "tiles",
    "wood_camp_min_trees": "known wood nodes in a clump",
    "wood_vills_per_camp": "villagers",
    "gold_camp_distance": "tiles",
    "gold_camp_min_piles": "known gold nodes in a clump",
    "gold_vills_per_camp": "villagers",
    "stone_camp_distance": "tiles",
    "stone_camp_min_piles": "known stone nodes in a clump",
    "stone_vills_per_camp": "villagers",
    "wonder_builders": "villagers",
    "wonder_stone_miners": "villagers",
    "wonder_gold_miners": "villagers",
    "gold_at[3]": "villagers",
    "stone_at[1]": "villagers",
    "stone_at[2]": "villagers",
    "stone_at[3]": "villagers",
    "house_lead": "houses under construction",
    "max_camps": "camps",
    "villager_goal_fixed": "villagers",
    "per_sheep": "villagers",
    "per_deer": "villagers",
    "sheep_herd_distance": "tiles",
    "sheep_min_distance": "tiles",
    "deer_push_distance": "tiles",
    "scout_duration": "seconds",
    "hunt_vs_berry": "threshold",
    "flee_hp_fraction": "share of maximum hit points",
    "sheep_scouting_count": "sheep",
    "mill_first": "boolean",
    "eco_techs": "boolean",
    "fight_back": "boolean",
    "flee_if_faster": "boolean",
    "deer_push": "boolean",
    "scout_mode": "enum index",
    "scout_then": "enum index",
    "idle_rule": "enum index",
    "priority": "enum index",
    "fish_villagers": "villagers",
    "dock_at": "villagers",
    "sell_food_for_age_gold": "0 or 1",
    "fishing_ships": "ships",
    "wonder_reserve": "0 or 1",
    "age_bank": "age-ups",
    "market_gold_floor": "0 or 1",
    "prospect_needed": "0 or 1",
    "farm_when_no_food": "0 or 1",
    "node_choice": "0 or 1",
    "node_pool": "nodes",
    "ts_tau": "tiles",
    "max_drop_distance": "tiles",
    "fish_radius": "tiles",
    "max_farms": "farms",
    "max_houses": "houses",
    "landing_samples": "shore positions",
    "landing_min_trees": "trees",
    "landing_explore_s": "seconds",
    "landing_backoff": "multiplier",
}

# Zero is inside the box and the engine treats it as a separate choice.
SENTINELS = {
    "sell_food_above": "0 does not sell food from market_desk.",
    "sell_wood_above": "0 does not sell wood from market_desk.",
    "sell_stone_above": "0 does not sell stone from market_desk.",
    "buy_food_below": "0 does not buy food from market_desk. The v16 market path still keeps a food buffer of at least 200.",
    "buy_wood_below": "0 does not buy wood from market_desk. The v16 market path still keeps a wood buffer of at least 200.",
    "buy_stone_below": "0 does not buy stone from market_desk.",
    "ferry_passengers": "0 skips the planned ferry. A house site that cannot be placed still boards one villager.",
    "extra_town_centers": "0 builds no extra Town Center.",
    "market_at": "0 does not build the early Market.",
    "villagers_to_new_island": "0 does not cap the first ferry.",
    "villagers_per_other_island": "0 does not cap later ferries.",
    "lure_include_returning": "0 does not take villagers who are walking home to drop off resources.",
    "age_farm_cap": "0 keeps the old age-food trigger: hunt once every existing farm is busy, instead of building farms up to a cap.",
    "max_villagers_per_node": "0 adds no extra cap on a resource node.",
    "ferry_take_builders": "0 does not board builders to fill empty ferry seats.",
    "pull_builders_when_wood_short": "0 leaves builders in place when wood for the next age is short.",
    "tc_farm_radius": "0 leaves the Town Center farm clearance off.",
    "mill_farm_radius": "0 leaves the Mill farm clearance off.",
    "farm_max_distance": "0 keeps the old alternation between Mill and Town Center.",
    "wood_camp_distance": "0 uses the 7-tile legacy lumber rule when this resource's minimum and villagers-per-camp are also 0. Otherwise the distance threshold is 7 tiles.",
    "gold_camp_distance": "0 uses the 7-tile legacy mining rule when this resource's minimum and villagers-per-camp are also 0. Otherwise the distance threshold is 7 tiles.",
    "stone_camp_distance": "0 uses the 7-tile legacy mining rule when this resource's minimum and villagers-per-camp are also 0. Otherwise the distance threshold is 7 tiles.",
    "wood_camp_min_trees": "0 does not require a clump size.",
    "gold_camp_min_piles": "0 does not require a clump size.",
    "stone_camp_min_piles": "0 does not require a clump size.",
    "wood_vills_per_camp": "0 does not cap wood villagers per drop-off.",
    "gold_vills_per_camp": "0 does not cap gold villagers per drop-off.",
    "stone_vills_per_camp": "0 does not cap stone villagers per drop-off.",
    "villager_goal_fixed": "0 trains up to current housing.",
    "dock_at": "0 does not build a Dock from this villager count.",
    "fish_villagers": "0 does not request shore-fishing villagers.",
    "fishing_ships": "0 trains no fishing ships.",
    "sell_food_for_age_gold": "0 does not sell food for age-up gold.",
    "wonder_reserve": "0 does not reserve the Wonder cost.",
    "age_bank": "0 does not bank an age-up cost.",
    "market_gold_floor": "0 does not keep a gold floor on market buys.",
    "prospect_needed": "0 prospects only from the idle-villager rule.",
    "farm_when_no_food": "0 waits for farm_at when no natural food is known.",
    "max_drop_distance": "0 does not skip distant nodes.",
    "fish_radius": "0 does not limit fishing ships by distance to a Dock.",
    "max_farms": "0 does not cap farms.",
    "max_houses": "0 does not cap houses.",
    "landing_explore_s": "0 settles on the first landing without an explore wait.",
}

BEHAVIOR = {
    "feudal_villager_count": "feudal_trigger uses this count when it is positive and villager_cap when it is 0. The search box starts at 14.",
    "builder_busy_weight": "task_score adds this once for a busy villager, on top of Euclidean distance.",
    "builder_carry_weight": "task_score adds this times the carried amount, on top of Euclidean distance.",
    "lure_max_carry": "A villager carrying at least this much is not chosen as the lurer.",
    "hunt_max_carry": "A villager carrying at least this much is not pulled onto a hunt.",
    "rebalance_carry_limit": "A villager carrying at least this much is not rebalanced.",
    "hunt_vs_berry": "group_order reads only whether the value is greater than 0.5.",
    "deer_push_distance": "The scout push uses this distance. assign_meat skips a live deer beyond 6 tiles while deer_push is on, and beyond 16 tiles in either case.",
    "scout_mode": "spiral adds rings every 9 tiles around the Town Center. sweep adds rows every 8 tiles from y=4, nearest the Town Center first, with columns every 12 tiles from x=2 and the direction reversed on alternate rows. stay skips that opening. The points use the map size and Town Center, not hidden terrain.",
    "scout_then": "The only read is scout_then != push_deer inside distant_deer. herd_sheep, harass, and idle are the same behavior.",
    "priority": "group_order also recognizes the names hunt and boar. Those strings are not labels of this coordinate.",
    "sell_food_for_age_gold": "A nonzero value sells one food lot when gold is below 200 and food is at least 200.",
    "age_bank": "1, 2, and 3 bank the last that many age-ups once the villager quota for the next age is met.",
    "node_choice": "0 chooses the nearest node by straight-line distance. 1 runs Thompson sampling over node_pool.",
    "ts_tau": "Thompson sampling multiplies by exp(-walking distance / tau). The sampler also floors tau at 0.5.",
    "max_drop_distance": "The cap is Euclidean distance to a completed drop-off. Thompson sampling uses walking distance.",
    "fish_radius": "The limit is Euclidean distance from a completed Dock to the fish.",
    "landing_backoff": "The explore wait is landing_explore_s times max(1, backoff) to the power of (landings already made). The first landing has exponent 0.",
    "landing_samples": "The landing selector samples this many reachable shore positions, and fewer when the map has fewer.",
    "landing_min_trees": "The landing test counts reachable trees that have an open neighbour.",
    "no_tc_wood_fraction": "With no Town Center and no money for one, this share of eligible villagers is sent to wood, at least one when the share is positive.",
}


def strip_comments(src: str) -> str:
    out = []
    i = 0
    while i < len(src):
        if src.startswith("//", i):
            i = src.find("\n", i)
            if i < 0:
                break
            continue
        if src.startswith("/*", i):
            i = src.find("*/", i + 2)
            if i < 0:
                break
            i += 2
            continue
        out.append(src[i])
        i += 1
    return "".join(out)


def cpp_number(expr: str) -> float:
    expr = expr.strip()
    if not re.fullmatch(r"[-+0-9.eE\s/]+", expr):
        raise ValueError(f"not a numeric C++ literal: {expr!r}")
    return float(eval(expr, {"__builtins__": {}}, {}))  # noqa: S307


def parse_value(raw: str):
    raw = raw.strip()
    if raw in ("true", "false"):
        return 1.0 if raw == "true" else 0.0
    if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
        return raw[1:-1]
    return cpp_number(raw)


def fmt(x: float) -> str:
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return format(x, ".12g")


def fmt_expr(expr: str, clipped: float) -> str:
    shown = re.sub(r"\s+", "", expr.strip())
    if abs(cpp_number(shown) - clipped) < 1e-12:
        if re.fullmatch(r"[-+]?\d+\.0+", shown):
            return str(int(float(shown)))
        return shown
    return fmt(clipped)


def extract_function(src: str, name: str) -> str:
    match = re.search(rf"\b{re.escape(name)}\s*\(", src)
    if not match:
        raise SystemExit(f"missing function {name}")
    i = match.end() - 1
    depth = 0
    while i < len(src):
        if src[i] == "(":
            depth += 1
        elif src[i] == ")":
            depth -= 1
            if depth == 0:
                break
        i += 1
    start = src.find("{", i)
    if start < 0:
        raise SystemExit(f"missing body {name}")
    depth = 0
    for j in range(start, len(src)):
        if src[j] == "{":
            depth += 1
        elif src[j] == "}":
            depth -= 1
            if depth == 0:
                return src[start + 1 : j]
    raise SystemExit(f"unclosed function {name}")


def extract_braced(src: str, marker: str) -> str:
    i = src.find(marker)
    if i < 0:
        raise SystemExit(f"missing {marker}")
    i = src.find("{", i)
    depth = 0
    for j in range(i, len(src)):
        if src[j] == "{":
            depth += 1
        elif src[j] == "}":
            depth -= 1
            if depth == 0:
                return src[i + 1 : j]
    raise SystemExit(f"unclosed {marker}")


def split_csv(body: str) -> list[str]:
    return [part.strip() for part in body.split(",") if part.strip()]


def int_list(src: str, pattern: str) -> list[int]:
    match = re.search(pattern, src, re.S)
    if not match:
        raise SystemExit(f"missing list {pattern}")
    return [int(piece) for piece in re.findall(r"\d+", match.group(1))]


def copied_fields(body: str) -> list[str]:
    return re.findall(r"dst\.([A-Za-z_][A-Za-z0-9_]*)\s*=\s*t\.\1\s*;", body)


def member_defaults(header: str) -> dict:
    code = strip_comments(header)
    # The class body is enough. Later inline functions also use '='.
    class_body = extract_braced(code, "class Policy")
    out = {}
    for array in ("wood_stage", "gold_at", "stone_at"):
        match = re.search(rf"\b{array}\s*\[\d+\]\s*=\s*\{{([^}}]+)\}}", class_body)
        if not match:
            raise SystemExit(f"missing initializer for {array}")
        for index, piece in enumerate(split_csv(match.group(1))):
            out[f"{array}[{index}]"] = parse_value(piece)
    for match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([^,;]+)", class_body):
        name = match.group(1)
        if name in out or "[" in name:
            continue
        try:
            out[name] = parse_value(match.group(2))
        except ValueError:
            continue
    return out


def function_assignments(src: str, name: str) -> dict:
    body = extract_function(src, name)
    out = {}
    for match in re.finditer(r"\bp\.([A-Za-z_][A-Za-z0-9_]*(?:\[\d+\])?)\s*=\s*([^;]+);", body):
        out[match.group(1)] = parse_value(match.group(2))
    return out


class Coord:
    def __init__(self, index, name, kind, labels, lo, hi, box_int, default, raw_expr):
        self.index = index
        self.name = name
        self.kind = kind
        self.labels = labels
        self.lo = lo
        self.hi = hi
        self.box_int = box_int
        self.default = default
        self.raw_expr = raw_expr
        self.unit = UNITS[name]
        self.subsets = ""
        self.notes = []

    def cells(self):
        return [
            str(self.index),
            self.name,
            self.unit,
            fmt(self.lo),
            fmt(self.hi),
            self.kind,
            fmt_expr(self.raw_expr, self.default),
            self.subsets,
        ]

    def canonical(self) -> str:
        return "\t".join(self.cells())


def load():
    header = (ROOT / "src" / "search_space.hpp").read_text()
    policy_h = (ROOT / "src" / "policy.hpp").read_text()
    policy_c = (ROOT / "src" / "policy.cpp").read_text()
    main_c = (ROOT / "src" / "main.cpp").read_text()
    live = (ROOT / "src" / "live_api.cpp").read_text()
    driver = (ROOT / "analysis" / "search_driver.py").read_text()
    search_v11 = (ROOT / "analysis" / "search_v11.py").read_text()
    guide = (ROOT / "analysis" / "param_guide.py").read_text()
    if f"Revision {VERSION}" not in header:
        raise SystemExit(f"src/search_space.hpp is missing the {VERSION} marker")
    ncoord = int(re.search(r"constexpr int NCOORD = (\d+)", header).group(1))
    if ncoord != 119:
        raise SystemExit(f"NCOORD is {ncoord}")

    body = extract_function(header, "apply_search_vector")
    enums = {}
    for match in re.finditer(r"static const char\* const (\w+)\[\] = \{([^}]+)\};", body):
        enums[match.group(1)] = re.findall(r'"([^"]*)"', match.group(2))
    assign = re.compile(
        r"pol\.([A-Za-z_][A-Za-z0-9_]*(?:\[\d+\])?)\s*=\s*"
        r"(?:flag\((\d+)\)|([A-Z_]+)\[ri\((\d+)\)\]|ri\((\d+)\)|clip_coord\((\d+)\s*,)"
    )
    found = {}
    for line in body.splitlines():
        if "pol." not in line:
            continue
        match = assign.search(line)
        if not match:
            raise SystemExit(f"unparsed assignment: {line.strip()}")
        name = match.group(1)
        if match.group(2):
            index, kind, labels = int(match.group(2)), "flag", []
        elif match.group(4):
            index, kind, labels = int(match.group(4)), "enum", enums[match.group(3)]
        elif match.group(5):
            index, kind, labels = int(match.group(5)), "integer", []
        else:
            index, kind, labels = int(match.group(6)), "continuous", []
        if index in found:
            raise SystemExit(f"duplicate index {index}")
        found[index] = (name, kind, labels)
    if sorted(found) != list(range(119)):
        raise SystemExit(f"apply_search_vector indices are {sorted(found)}")

    def array(marker: str) -> list[float]:
        return [cpp_number(piece) for piece in split_csv(extract_braced(header, marker))]

    lo, hi, box_int = array("BOX_LO[NCOORD]"), array("BOX_HI[NCOORD]"), array("BOX_INT[NCOORD]")
    raw_body = extract_braced(extract_function(header, "start_vector"), "double raw[NCOORD]")
    raw_parts = split_csv(raw_body)
    for seq, label in ((lo, "BOX_LO"), (hi, "BOX_HI"), (box_int, "BOX_INT"), (raw_parts, "start_vector")):
        if len(seq) != 119:
            raise SystemExit(f"{label} has {len(seq)} entries")

    coords = []
    for index in range(119):
        name, kind, labels = found[index]
        if name not in UNITS:
            raise SystemExit(f"no unit for {name}")
        clipped = min(hi[index], max(lo[index], cpp_number(raw_parts[index])))
        box = int(box_int[index])
        if kind in ("integer", "enum", "flag") and box != 1:
            raise SystemExit(f"{name} is {kind} but BOX_INT is {box}")
        if kind == "continuous" and box != 0:
            raise SystemExit(f"{name} is {kind} but BOX_INT is {box}")
        if kind == "enum" and (lo[index] < -1e-9 or hi[index] > len(labels) - 1 + 1e-9):
            raise SystemExit(f"{name} box {[lo[index], hi[index]]} exceeds labels {labels}")
        if kind != "continuous" and abs(clipped - round(clipped)) > 1e-9:
            raise SystemExit(f"{name} default {clipped} is not integral")
        coords.append(Coord(index, name, kind, labels, lo[index], hi[index], box, clipped, raw_parts[index]))

    micro = int_list(main_c, r"MICRO_IDX\[\] = \{([^}]+)\}")
    phase = int_list(main_c, r"PHASE_MICRO_IDX\[31\] = \{([^}]+)\}")
    driver_micro = int_list(driver, r"\bMICRO = \[([^\]]+)\]")
    v11_micro = int_list(search_v11, r"\bMICRO = \[([^\]]+)\]")
    fix = int_list(driver, r"\bFIX = \[([^\]]+)\]")
    if not (micro == phase == driver_micro == v11_micro):
        raise SystemExit("micro index lists disagree")
    if fix != list(range(103, 108)):
        raise SystemExit(f"FIX is {fix}")
    if "range(108, 119)" not in driver:
        raise SystemExit("search_driver micro_fix7 no longer appends 108..118")
    micro_names = [coords[i].name for i in micro]
    apply_micro = copied_fields(extract_function(main_c, "apply_micro"))
    live_fields = copied_fields(extract_function(header, "copy_micro"))
    if apply_micro != micro_names:
        raise SystemExit(f"apply_micro fields != micro names\n{apply_micro}\n{micro_names}")
    if set(micro_names) - set(live_fields):
        raise SystemExit("copy_micro dropped a micro field")

    guide_rows = re.findall(r'\("([a-z0-9_\[\]]+)", "([a-z0-9]+)"', guide)
    if [name for name, _group in guide_rows] != [c.name for c in coords]:
        raise SystemExit("param_guide.py names differ from apply_search_vector")
    groups = {}
    for name, group in guide_rows:
        groups.setdefault(group, []).append(name)
    if groups["micro"] != micro_names:
        raise SystemExit("param_guide micro group != MICRO_IDX")
    if groups["fix"] != [coords[i].name for i in fix]:
        raise SystemExit("param_guide fix group != FIX")
    if groups["v7"] != [coords[i].name for i in range(108, 119)]:
        raise SystemExit("param_guide v7 group != 108..118")

    for phrase in (
        "71 original",
        "30 appended 13 Nov 2026",
        "sell_food_for_age_gold, fishing_ships",
        "wonder_reserve, age_bank, market_gold_floor, prospect_needed, farm_when_no_food",
        "node_choice, node_pool, ts_tau, max_drop_distance, fish_radius, max_farms",
    ):
        if phrase not in header:
            raise SystemExit(f"header history changed: {phrase}")
    for pattern, label in (
        (r"int landing_rule = 1;", "landing_rule"),
        (r"landing_min_trees = 25, landing_min_gold = 4, landing_min_stone = 4;", "landing minimums"),
        (r"int prospect_rule = 1;", "prospect_rule"),
        (r"double prospect_every = 15, next_prospect = 0;", "prospect_every"),
        (r"static int g_landing_rule = 1;", "g_landing_rule"),
    ):
        blob = policy_h if "g_landing_rule" not in pattern else main_c
        if not re.search(pattern, blob):
            raise SystemExit(f"outside-vector constant changed: {label}")

    members = member_defaults(policy_h)
    prior = dict(members)
    prior.update(function_assignments(policy_c, "Policy::prior_rule"))
    boom = dict(prior)
    boom.update(function_assignments(policy_c, "Policy::boom_rule"))
    for coord in coords:
        if coord.name not in members:
            raise SystemExit(f"no Policy initializer for {coord.name}")

    for coord in coords:
        tokens = []
        if coord.index in micro:
            tokens.append("micro")
        else:
            tokens.append("macro")
        if coord.index in fix:
            tokens.append("fix")
        if 108 <= coord.index <= 118:
            tokens.append("v7")
        if coord.name in live_fields:
            tokens.append("live")
        coord.subsets = ", ".join(tokens)
        if coord.kind == "enum":
            labels = ", ".join(f"{i} {label}" for i, label in enumerate(coord.labels))
            coord.notes.append(f"Labels: {labels}.")
        if coord.kind == "flag":
            coord.notes.append("True when the clipped value is at least 0.5. BOX_INT is 1, so integer steps and effective rounding also treat it as an integer.")
        if coord.lo <= 0 <= coord.hi and coord.name in SENTINELS:
            coord.notes.append(SENTINELS[coord.name])
        if coord.name in BEHAVIOR:
            coord.notes.append(BEHAVIOR[coord.name])
        if coord.name in ("ts_tau",) and coord.lo > 0.5 - 1e-9:
            coord.notes.append("The 0.5 floor is below this box.")
        if coord.name == "landing_backoff" and coord.lo >= 1 - 1e-9:
            coord.notes.append("max(1, backoff) does not change a value inside this box.")

    return {
        "header": header,
        "coords": coords,
        "micro": micro,
        "fix": fix,
        "live_fields": live_fields,
        "apply_micro": apply_micro,
        "driver": driver,
        "guide": guide,
        "live": live,
        "prior": prior,
        "boom": boom,
        "members": members,
    }


def differs(coord: Coord, policy_value) -> bool:
    if coord.kind == "enum":
        label = coord.labels[int(round(coord.default))]
        return policy_value != label
    if isinstance(policy_value, str):
        return True
    return abs(float(policy_value) - coord.default) > 1e-9


def show_policy(coord: Coord, value) -> str:
    if isinstance(value, str):
        return value
    return fmt(float(value))


def show_search(coord: Coord) -> str:
    shown = fmt_expr(coord.raw_expr, coord.default)
    if coord.kind == "enum":
        return f"{shown} ({coord.labels[int(round(coord.default))]})"
    return shown


def outside_policy_row(name: str, role: str, data) -> str:
    member = data["members"][name]
    prior = data["prior"][name]
    shown = f"member initializer {fmt(float(member))}"
    if abs(float(prior) - float(member)) > 1e-9:
        shown += f"; prior_rule {fmt(float(prior))}"
    return f"| `{name}` | {shown} | {role} |"


def baseline_rows(data) -> list[str]:
    rows = []
    live = set(data["live_fields"])
    micro = set(data["apply_micro"])
    for coord in data["coords"]:
        prior = data["prior"][coord.name]
        boom = data["boom"][coord.name]
        if not differs(coord, prior) and not differs(coord, boom):
            continue
        kept = []
        if coord.name not in micro:
            kept.append("macroeval --micro")
        if coord.name not in live:
            kept.append("live micro_only")
        kept_text = ", ".join(kept) if kept else "full prior_rule only"
        rows.append(
            f"| {coord.index} | {coord.name} | {show_search(coord)} | {show_policy(coord, prior)} | "
            f"{show_policy(coord, boom)} | {kept_text} |"
        )
    return rows


def divergences(data) -> list[str]:
    header, driver, guide, live = data["header"], data["driver"], data["guide"], data["live"]
    items = []
    if "Reads 103 numbers" in header:
        items.append(
            "`read_vector_file` says it reads 103 numbers. The loop reads `NCOORD` (119). "
            "A short file keeps the start-vector tail and still returns true when at least one number was read."
        )
    if "feudal_villager_count 0 is clipped" in header and abs(cpp_number(data["coords"][0].raw_expr) - 14) < 1e-9:
        items.append(
            "The `start_vector` comment says the feudal villager literal is 0 and then clipped to 14. "
            "The literal is already 14, the low end of the box."
        )
    if "all (103)" in driver:
        items.append(
            "`analysis/search_driver.py` still describes the perturb sets as micro (31), macro (72), and all (103). "
            "`coord_list(\"all\")` and `MACRO` use the parsed length, which is 119, so the macro complement is 88 coordinates."
        )
    extras = [name for name in data["live_fields"] if name not in data["apply_micro"]]
    if "as macroeval --micro does" in live and extras:
        items.append(
            "`aoe_macro_create` says micro_only matches macroeval `--micro`. "
            "`apply_micro` copies the 31 `micro` coordinates. `copy_micro` also copies "
            + ", ".join(f"`{name}`" for name in extras)
            + "."
        )
    if "0 = berries, 1 = hunt" in guide:
        items.append(
            "`analysis/param_guide.py` describes `hunt_vs_berry` as a preference from berries to hunt. "
            "The engine reads only whether the value is greater than 0.5."
        )
    if "herd_sheep (bring sheep home)" in guide:
        items.append(
            "`analysis/param_guide.py` describes `herd_sheep` as bringing sheep home and `harass` and `idle` as other jobs. "
            "Those three labels share the single non-`push_deer` branch."
        )
    if "at least this many tiles" in guide:
        items.append(
            "`analysis/param_guide.py` calls `gold_camp_min_piles` and `stone_camp_min_piles` tile counts. "
            "Camp placement counts known nodes whose tiles lie within Chebyshev distance 2. "
            "The wood minimum uses that same clump count."
        )
    module_hits = []
    for path in list(ROOT.glob("*.py")) + list((ROOT / "analysis").glob("*.py")):
        if path.name == "check_search_space_spec.py":
            continue
        if "SEARCH_SPACE" in path.read_text(errors="ignore"):
            module_hits.append(path.name)
    if "experiments.SEARCH_SPACE" in header and not module_hits:
        items.append(
            "The header says the index order follows `experiments.SEARCH_SPACE`, plus coordinates 101 and 102. "
            "That module is not in this repository, so this revision checks the C++ mapping and does not re-derive a Python list for indices 0–100."
        )
    clipped = [c for c in data["coords"] if abs(cpp_number(c.raw_expr) - c.default) > 1e-12]
    if clipped:
        shown = ", ".join(f"{c.index} {c.name}" for c in clipped)
        items.append(f"`start_vector` clips these literals into the box: {shown}.")
    else:
        items.append("Every `start_vector` literal already lies inside its box. Loading the start vector does not change a coordinate.")
    items.append(
        "`analysis/search_v11.py` starts from `results_v10/v8_vectors.txt` when that command is used with the default start, "
        "from the second line of that file with `--start-from fixes`, or from a uniform point with `--random-start`. "
        "The vector file is not in this revision, so those baselines are not numbers in this spec."
    )
    return items


def render(data) -> str:
    coords: list[Coord] = data["coords"]
    digest = hashlib.sha256("\n".join(c.canonical() for c in coords).encode()).hexdigest()
    micro_n = sum(1 for c in coords if c.subsets.startswith("micro"))
    lines = [
        f"# Wonder Race policy search space, revision {VERSION}",
        "",
        "This is the 119-coordinate vector applied by `apply_search_vector` in `src/search_space.hpp`. "
        f"`analysis/check_search_space_spec.py` rebuilds this file from that header and the subset lists in "
        "`src/main.cpp`, `analysis/search_driver.py`, and `analysis/search_v11.py`. "
        "The start-vector literals are the current `start_vector` values after `clip_coord`. This revision does not change them.",
        "",
        f"Canonical row SHA-256: `{digest}`",
        "",
        "A canonical row is index, name, unit, low, high, kind, default, and subsets, separated by tabs. "
        "Bump the revision id when those rows change.",
        "",
        "## Issue status",
        "",
        "Issue #29 stays open. This revision records every coordinate's index, name, unit, bounds, kind, "
        "search default, and the subsets named in code. It leaves the following uncatalogued:",
        "",
        "- Search runs whose active coordinates come from a rank file, a top-k pool, a Thompson draw, a weighted draw, a uniform block, or a comma-separated list.",
        "- The perturb draws that change 1, 4, or 16 random coordinates.",
        "- `search_v11.py` phase set 4, which appends 93 numbers after this vector. Those numbers reuse the 31 `micro` bounds for Feudal, Castle, and Imperial.",
        "- The v11 start file `results_v10/v8_vectors.txt`.",
        "- Sampling probabilities, training budgets, map splits, and rewards.",
        "",
        "## How a coordinate is applied",
        "",
        "| Kind | `BOX_INT` | What `apply_search_vector` writes |",
        "| --- | --- | --- |",
        "| integer | 1 | `std::lround` of the clipped value |",
        "| enum | 1 | `std::lround` of the clipped value, used as an index into the label table |",
        "| flag | 1 | true when the clipped value is at least 0.5 |",
        "| continuous | 0 | the clipped value |",
        "",
        "Integer and enum coordinates are stored in the vector before rounding. "
        "Every integer, enum, and flag default below is already on a whole number, so rounding does not move the start vector.",
        "",
        "Low and high are `BOX_LO` and `BOX_HI`, inclusive. "
        "The search default is the `start_vector` literal after `clip_coord`. "
        "`aoe2sim` search and `analysis/search_driver.py` use that default when no init file is passed.",
        "",
        "Age wood, food, gold, and age-research staffing takes the larger of the minimum and `floor(villagers × fraction)`.",
        "",
        "Wood, gold, and stone camp minimums count known nodes in one clump. "
        "Two nodes share a clump when their tiles are at most 2 apart in Chebyshev distance.",
        "",
        "## Subsets",
        "",
        "Every coordinate is varied by `aoe2sim --coords all`, `search_driver.py` `all` and `rank`, "
        "and `search_v11.py` `rank` and `--select all`. The table names the smaller subsets.",
        "",
        f"| Token | Count | Where it is selected |",
        "| --- | --- | --- |",
        f"| micro | {micro_n} | `aoe2sim --coords micro`; `search_driver.py` `micro`, `micro_fix`, and `micro_fix7`; `search_v11.py` `MICRO` and phase set 1; `PHASE_MICRO_IDX`; macroeval `--micro` through `apply_micro` |",
        f"| macro | {119 - micro_n} | `aoe2sim --coords macro` and `search_driver.py` `macro`: every coordinate outside `micro`, including `fix` and `v7` |",
        "| fix | 5 | indices 103–107; `search_driver.py` `fix`, `micro_fix`, and `micro_fix7` |",
        "| v7 | 11 | indices 108–118; `search_driver.py` `micro_fix7` |",
        f"| live | {len(data['live_fields'])} | `copy_micro`, used by `aoe_macro_create` when `micro_only` is set |",
        "",
        "`param_guide.py` uses the same `micro`, `fix`, and `v7` groups. Its `macro` group is the complement of those three, "
        "which is smaller than `aoe2sim --coords macro`.",
        "",
        "## Coordinates",
        "",
        "| Index | Name | Unit | Low | High | Kind | Default | Subsets |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for coord in coords:
        lines.append("| " + " | ".join(coord.cells()) + " |")
    lines += [
        "",
        "## Notes",
        "",
        "These are the effective choices the bounds alone do not state.",
        "",
    ]
    for coord in coords:
        if not coord.notes:
            continue
        lines.append(f"- **{coord.index} {coord.name}.** " + " ".join(coord.notes))
    lines += [
        "",
        "## Settings outside the vector",
        "",
        "These values are fixed on the policy or the match setup. A comparison that changes them is a different experiment.",
        "",
        "| Setting | Value in this revision | Role |",
        "| --- | --- | --- |",
        "| `landing_rule` | 1 | `Policy` default and `aoe2sim` `g_landing_rule`. 1 samples shore positions. 0 uses the older landfall. |",
        "| `landing_min_gold` | 4 | Gold nodes required by the landing test. The tree count is coordinate 116. |",
        "| `landing_min_stone` | 4 | Stone nodes required by the landing test. |",
        "| `prospect_rule` | 1 | Idle prospecting switch. |",
        "| `prospect_every` | 15 seconds | Minimum time between idle prospecting orders. |",
        outside_policy_row("wood_stage[3]", "Imperial wood villagers. No search coordinate.", data),
        outside_policy_row("gold_at[0]", "Dark Age gold villagers. No search coordinate.", data),
        outside_policy_row("stone_at[0]", "Dark Age stone villagers. No search coordinate.", data),
        "",
        "## Baselines that differ from the search default",
        "",
        "Search games construct `boom_rule()` and then overwrite all 119 fields from the vector. "
        "The search default is the column in the coordinate table. "
        "`prior_rule()` is the baseline for macroeval and for `aoe_macro_create`. "
        "A partial vector leaves the coordinates in the last column at that prior baseline.",
        "",
        "The Policy member initializer is included in `prior_rule` when `prior_rule()` does not assign the field. "
        "`boom_rule()` starts from `prior_rule()` and then applies its own assignments.",
        "",
        "| Index | Name | Search default | prior_rule | boom_rule | Left unchanged by |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    lines.extend(baseline_rows(data))
    lines += [
        "",
        "## Divergences from comments and older guides",
        "",
    ]
    for item in divergences(data):
        lines.append(f"- {item}")
    lines += [
        "",
        "## Batches",
        "",
        "The header records the order in which the coordinates were appended. The names are the fields this revision maps.",
        "",
        "| Indices | Count | Recorded addition |",
        "| --- | --- | --- |",
        "| 0–70 | 71 | Original block |",
        "| 71–100 | 30 | 13 Nov 2026 |",
        "| 101–102 | 2 | 15 Nov 2026, `sell_food_for_age_gold` and `fishing_ships`, described as C++-only |",
        "| 103–107 | 5 | 16 Nov 2026 v6 stall fixes |",
        "| 108–118 | 11 | 16 Nov 2026 v7 gather-node, cap, and landing coordinates |",
        "",
    ]
    text = "\n".join(lines)
    rows = []
    for line in text.splitlines():
        if re.match(r"\| \d+ \|", line):
            rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
    # The baseline table also has numeric first cells. Keep the coordinate table only.
    coordinate_rows = [row for row in rows if len(row) == 8 and row[5] in ("integer", "continuous", "flag", "enum")]
    if [row[1] for row in coordinate_rows] != [c.name for c in coords]:
        raise SystemExit("rendered coordinate table does not match apply_search_vector")
    if len(coordinate_rows) != 119:
        raise SystemExit(f"rendered {len(coordinate_rows)} coordinate rows")
    return text


def main(argv: list[str]) -> int:
    data = load()
    text = render(data)
    write = "--write" in argv
    if write:
        SPEC.write_text(text)
    current = SPEC.read_text() if SPEC.exists() else ""
    if current != text:
        print(f"{SPEC} does not match {VERSION}", file=sys.stderr)
        if not write:
            return 1
    print(f"{VERSION}: 119 coordinates match apply_search_vector")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
