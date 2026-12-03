#!/usr/bin/env python3
"""Check WONDER_RACE_POMDP.md against the scouting POMCP, map particles, and macro observations.

Reads src/pomcp_scout.hpp, src/map_particles.hpp, race_return and macro_observation_names("v1")
in src/policy.cpp, and the pomcp-scout cases in src/selftest.cpp.
When macro_actions.json is available, the catalog table must match it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "WONDER_RACE_POMDP.md"
HEADER_PATH = ROOT / "src" / "pomcp_scout.hpp"
MAP_PARTICLES_PATH = ROOT / "src" / "map_particles.hpp"
POLICY_PATH = ROOT / "src" / "policy.cpp"
SELFTEST_PATH = ROOT / "src" / "selftest.cpp"

FAILURES: list[str] = []


def fail(message: str) -> None:
    FAILURES.append(message)


def parse_pins(spec: str) -> dict[str, str]:
    match = re.search(r"```pins\n(.*?)```", spec, re.S)
    if not match:
        fail("missing pins block")
        return {}
    pins: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if not line.strip():
            continue
        key, value = line.split(":", 1)
        pins[key.strip()] = value.strip()
    return pins


def enum_names(header: str, type_name: str) -> list[str]:
    match = re.search(rf"enum class {type_name} : int \{{([^}}]+)\}};", header)
    if not match:
        fail(f"missing enum {type_name}")
        return []
    names = []
    expected = 0
    for part in match.group(1).split(","):
        part = part.strip()
        if not part:
            continue
        name, raw_value = (piece.strip() for piece in part.split("="))
        value = int(raw_value)
        if value != expected:
            fail(f"{type_name} {name} has value {value}, expected {expected}")
        names.append(name)
        expected += 1
    return names


def field(header: str, declaration: str) -> str:
    match = re.search(rf"{declaration} = ([^;]+);", header)
    if not match:
        fail(f"missing {declaration}")
        return ""
    return match.group(1).strip()


def section(spec: str, heading: str) -> str:
    match = re.search(rf"^{re.escape(heading)}\n(.*?)(?=^## |\Z)", spec, re.S | re.M)
    if not match:
        fail(f"missing section {heading}")
        return ""
    return match.group(1)


def table_rows(text: str, columns: int) -> list[list[str]]:
    rows = []
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) != columns or cells[0] in {"#", "Index", "Horizon", "Case", "own", "Arm", "Mode"}:
            continue
        if set(cells[0]) <= {"-", ":"}:
            continue
        rows.append(cells)
    return rows


def exact_action(horizon: int, west_probability: float, accuracy: float, both: bool) -> str:
    wait_cost = 0.01
    scout_cost = 0.05

    def value(intervals: int, probability: float) -> float:
        west = 1.0 if both else probability
        east = 1.0 if both else 1.0 - probability
        if intervals <= 1:
            return max(west, east)
        best = max(west, east, value(intervals - 1, probability) - wait_cost)
        scout = -scout_cost
        for hint_west in (True, False):
            like_west = accuracy if hint_west else 1.0 - accuracy
            like_east = 1.0 - accuracy if hint_west else accuracy
            weight = probability * like_west + (1.0 - probability) * like_east
            if not weight > 0:
                continue
            scout += weight * value(intervals - 1, probability * like_west / weight)
        return max(best, scout)

    west = 1.0 if both else west_probability
    east = 1.0 if both else 1.0 - west_probability
    best = "west"
    best_value = west

    def consider(action: str, action_value: float) -> None:
        nonlocal best, best_value
        if action_value > best_value:
            best = action
            best_value = action_value

    consider("east", east)
    if horizon > 1:
        consider("wait", value(horizon - 1, west_probability) - wait_cost)
        scout = -scout_cost
        for hint_west in (True, False):
            like_west = accuracy if hint_west else 1.0 - accuracy
            like_east = 1.0 - accuracy if hint_west else accuracy
            weight = west_probability * like_west + (1.0 - west_probability) * like_east
            if not weight > 0:
                continue
            scout += weight * value(horizon - 1, west_probability * like_west / weight)
        consider("scout", scout)
    return best


def race_return(own: float, other: float) -> int:
    if own == other:
        return 0
    if own < 0:
        return -1
    if other < 0:
        return 1
    return 1 if own < other else -1


def catalog_path() -> Path | None:
    env = os.environ.get("AOE2_REVISED_DIR")
    candidates = []
    if env:
        candidates.append(Path(env) / "data" / "macro_actions.json")
    candidates.extend([
        ROOT.parent / "aoe2_revised" / "data" / "macro_actions.json",
        ROOT.parent / "strategy-games-ai" / "aoe2_revised" / "data" / "macro_actions.json",
        Path("/home/w/strategy-games-ai/aoe2_revised/data/macro_actions.json"),
    ])
    for path in candidates:
        if path.is_file():
            return path
    return None


def main() -> int:
    spec = SPEC_PATH.read_text()
    header = HEADER_PATH.read_text()
    map_particles = MAP_PARTICLES_PATH.read_text()
    policy = POLICY_PATH.read_text()
    selftest = SELFTEST_PATH.read_text()
    pins = parse_pins(spec)

    if pins.get("revision") != "wonder-race-pomdp-1":
        fail("revision pin is not wonder-race-pomdp-1")
    if not spec.startswith("# Wonder Race POMDP, revision wonder-race-pomdp-1"):
        fail("title revision drifted")

    for sym in ("struct MapSight", "struct MapParticlePrior", "struct MapBelief", "inline bool map_consistent"):
        if sym not in map_particles:
            fail(f"missing {sym} in src/map_particles.hpp")

    actions = enum_names(header, "ScoutAction")
    observations = enum_names(header, "ScoutObs")
    if pins.get("scout_actions") != " ".join(actions):
        fail(f"scout actions {pins.get('scout_actions')} != {' '.join(actions)}")
    if pins.get("scout_observations") != " ".join(observations):
        fail(f"scout observations {pins.get('scout_observations')} != {' '.join(observations)}")

    defaults = {
        "west_probability": field(header, "double west_probability"),
        "scout_accuracy": field(header, "double scout_accuracy"),
        "both_routes_work": field(header, "bool both_routes_work"),
        "wait_cost": field(header, "double wait_cost"),
        "scout_cost": field(header, "double scout_cost"),
        "exploration": field(header, "double exploration_"),
    }
    for key, value in defaults.items():
        if pins.get(key) != value:
            fail(f"{key} pin {pins.get(key)} != header {value}")

    legal = re.search(
        r"inline std::vector<ScoutAction> legal_scout_actions\(int horizon\) \{(.*?)\n\}",
        header,
        re.S,
    )
    if not legal:
        fail("missing legal_scout_actions")
    else:
        body = legal.group(1)
        if "horizon <= 0" not in body or "return {}" not in body:
            fail("nonpositive horizon is not empty")
        if "horizon == 1" not in body or "ScoutAction::West, ScoutAction::East" not in body:
            fail("horizon 1 actions drifted")
        if "ScoutAction::West, ScoutAction::East, ScoutAction::Wait, ScoutAction::Scout" not in body:
            fail("longer-horizon actions drifted")
        if pins.get("legal_horizon_nonpositive") != "none":
            fail("legal_horizon_nonpositive pin drifted")
        if pins.get("legal_horizon_1") != "West East":
            fail("legal_horizon_1 pin drifted")
        if pins.get("legal_horizon_more") != "West East Wait Scout":
            fail("legal_horizon_more pin drifted")

    if "success ? 1.0 : 0.0" not in header:
        fail("commit reward drifted")
    if "return ScoutStep{-model.wait_cost, ScoutObs::None, false};" not in header:
        fail("wait step drifted")
    if "return ScoutStep{-model.scout_cost," not in header:
        fail("scout step drifted")
    if pins.get("commit_success") != "1" or pins.get("commit_failure") != "0":
        fail("commit reward pins drifted")

    simulate = re.search(r"double ScoutPomcp::simulate\(.*?^\}", header, re.S | re.M)
    if not simulate:
        fail("missing simulate")
    else:
        body = simulate.group(0)
        expanded = body.find("if (!node.expanded)")
        rollout = body.find("return rollout", expanded)
        visit = body.find("node.visits[index] += 1")
        if not (0 <= expanded < rollout < visit):
            fail("first simulation no longer rolls out before counting a visit")
    if "candidate == ScoutAction::West" not in header:
        fail("rollout no longer commits west")

    race = re.search(r"static double race_return\(const Simulation& sim\) \{(.*?)\n\}", policy, re.S)
    if not race:
        fail("missing race_return")
    else:
        normalized = re.sub(r"\s+", " ", race.group(1)).strip()
        expected = (
            "double own = sim.players[1].wonder_done_at, other = sim.players[2].wonder_done_at; "
            "if (own == other) return 0; "
            "if (own < 0) return -1; "
            "if (other < 0) return 1; "
            "return own < other ? 1 : -1;"
        )
        if normalized != expected:
            fail("race_return body drifted")
    for own, other, result in table_rows(section(spec, "## Terminal utility"), 3):
        if own == "own":
            continue
        got = race_return(float(own), float(other))
        if got != int(result):
            fail(f"race row {own}, {other} -> {result}, code returns {got}")

    names_match = re.search(
        r"std::vector<const char\*> macro_observation_names\(const std::string& version\).*?std::vector<const char\*> names = \{(.*?)\};",
        policy,
        re.S,
    )
    if not names_match:
        fail("missing macro_observation_names v1 list in src/policy.cpp")
        feature_names: list[str] = []
    else:
        feature_names = re.findall(r'"([^"]+)"', names_match.group(1))
    feature_rows = table_rows(section(spec, "## Observations"), 2)
    listed = [row[1] for row in feature_rows if row[0].isdigit()]
    if listed != feature_names:
        fail(f"feature names drifted: spec {listed} code {feature_names}")
    if pins.get("feature_count") != str(len(feature_names)):
        fail("feature_count pin drifted")

    action_rows = table_rows(section(spec, "## Legal macro actions"), 2)
    catalog = [
        row[1]
        for row in action_rows
        if row[0].isdigit() and re.fullmatch(r"[a-z][a-z0-9_]*", row[1])
    ]
    digest = hashlib.sha256("\n".join(catalog).encode()).hexdigest()
    if pins.get("macro_action_count") != str(len(catalog)):
        fail("macro_action_count pin drifted")
    if pins.get("macro_action_sha256") != digest:
        fail(f"macro action hash {digest} != pin {pins.get('macro_action_sha256')}")
    indexes = [int(row[0]) for row in action_rows if row[0].isdigit() and re.fullmatch(r"[a-z][a-z0-9_]*", row[1])]
    if indexes != list(range(len(catalog))):
        fail("macro action indices are not 0..n-1")
    found = catalog_path()
    if found is not None:
        loaded = json.loads(found.read_text())
        if loaded != catalog:
            fail(f"catalog table does not match {found}")

    if "const int sims = 4000;" not in selftest:
        fail("pomcp-scout simulation count drifted")
    case_rows = table_rows(section(spec, "## Paired scouting comparison"), 8)
    parsed_cases = re.findall(
        r'\{"([^"]+)", (useful|both|immediate|strong), (\d+), (\d+), (\d+)\}',
        selftest,
    )
    expected_cases = {
        "useful scouting": ("useful", "100", "100", "2"),
        "both routes": ("both", "10", "10", "2"),
        "commit now": ("immediate", "80", "20", "1"),
        "strong prior": ("strong", "97", "3", "2"),
    }
    if {item[0]: item[1:] for item in parsed_cases} != expected_cases:
        fail(f"selftest oracle cases drifted: {parsed_cases}")
    models = {
        "useful": (False, "0.5", "0.9"),
        "both": (True, "0.5", "0.9"),
        "immediate": (False, "0.8", "0.9"),
        "strong": (False, "97.0 / 100.0", "0.9"),
    }
    for label, model_name, _west, _east, horizon in parsed_cases:
        both, probability, accuracy = models[model_name]
        if f"{model_name}.both_routes_work = true;" not in selftest and both:
            fail("both_routes_work assignment drifted")
        if f"{model_name}.west_probability = {probability};" not in selftest:
            fail(f"{model_name} probability drifted")
        if f"{model_name}.scout_accuracy = {accuracy};" not in selftest:
            fail(f"{model_name} accuracy drifted")
    by_name = {row[0]: row for row in case_rows}
    for label, (model_name, west_count, east_count, horizon) in expected_cases.items():
        row = by_name.get(label)
        if row is None:
            fail(f"spec missing fixture case {label}")
            continue
        both, probability, accuracy = models[model_name]
        wanted = [
            label,
            horizon,
            "0.97" if probability.startswith("97") else probability,
            accuracy,
            "yes" if both else "no",
            west_count,
            east_count,
            exact_action(
                int(horizon),
                97 / 100 if probability.startswith("97") else float(probability),
                float(accuracy),
                both,
            ),
        ]
        if row != wanted:
            fail(f"fixture case {label}: spec {row} != {wanted}")

    excluded = section(spec, "## Inputs excluded from the policy")
    for phrase in ("engine seed", "opponent bank", "unseen map"):
        if phrase not in excluded:
            fail(f"excluded-input section missing {phrase}")
    if "119-coordinate start vector" not in spec:
        fail("spec does not record that the start vector is unchanged")
    for token in ("#74", "#63", "#72", "#20", "#33"):
        if token not in section(spec, "## Already implemented"):
            fail(f"implemented section missing {token}")
    arms = table_rows(section(spec, "## Paired scouting comparison"), 4)
    arm_names = [row[0] for row in arms]
    if arm_names != ["scripted scout", "particle QMDP", "POMCP", "full-map oracle"]:
        fail(f"comparison arms drifted: {arm_names}")
    if pins.get("decision_interval_seconds") != "20":
        fail("decision interval pin drifted")
    if "interval(20)" not in policy and "interval = 20" not in policy:
        fail("MacroEnv interval is no longer 20")

    if FAILURES:
        for message in FAILURES:
            print(message, file=sys.stderr)
        return 1
    print("wonder-race-pomdp-1 matches the scouting POMCP, map particles, race return, and v1 observations")
    return 0


if __name__ == "__main__":
    sys.exit(main())
