"""Translate the two-scout DE fixture and record every C++ tick as CSV."""

import argparse
import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from AoE2ScenarioParser.datasets.conditions import ConditionId
from AoE2ScenarioParser.datasets.effects import EffectId
from AoE2ScenarioParser.datasets.object_support import Civilization, StartingAge
from AoE2ScenarioParser.datasets.terrains import TerrainId
from AoE2ScenarioParser.datasets.units import UnitInfo
from AoE2ScenarioParser.scenarios.aoe2_de_scenario import AoE2DEScenario


def read_scout_start(path):
    # The parser writes status text to stdout. Keep the trace machine-readable.
    with contextlib.redirect_stdout(sys.stderr):
        scenario = AoE2DEScenario.from_file(str(path))
    if scenario.player_manager.active_players != 2 or scenario.unit_manager.get_player_units(0):
        raise ValueError("expected exactly two players and no neutral objects")
    size = scenario.map_manager.map_size
    starts = []
    scouts = {}
    for seat in (1, 2):
        player = scenario.player_manager.players[seat]
        (scout,) = scenario.unit_manager.get_player_units(seat)
        if (scout.unit_const != UnitInfo.SCOUT_CAVALRY.ID or
                player.civilization != Civilization.BRITONS or
                player.starting_age != StartingAge.FEUDAL_AGE):
            raise ValueError("expected the Feudal Briton scout fixture")
        scouts[seat] = scout
        starts.append([seat, scout.x, scout.y])

    (opening,) = scenario.trigger_manager.triggers
    (timer,) = opening.conditions
    if (not opening.enabled or opening.looping or timer.condition_type != ConditionId.TIMER or
            timer.timer < 0 or len(opening.effects) != 2):
        raise ValueError("expected one timer with two opening orders")
    if {effect.source_player for effect in opening.effects} != {1, 2}:
        raise ValueError("each player must have an order")
    for effect in opening.effects:
        seat = effect.source_player
        target = scouts[3 - seat]
        if (effect.effect_type != EffectId.ATTACK_MOVE or
                effect.selected_object_ids != [scouts[seat].reference_id] or
                (effect.location_x, effect.location_y) != (int(target.x), int(target.y))):
            raise ValueError("expected an attack-move to the lone opponent")
    water = ["0"] * (size * size)
    for tile in scenario.map_manager.terrain:
        if tile.terrain_id == TerrainId.WATER_MEDIUM:
            water[tile.y * size + tile.x] = "1"
        elif tile.terrain_id != TerrainId.GRASS_1:
            raise ValueError("unsupported terrain in scout fixture")
    entry = {
        "water": "".join(water), "starts": starts, "resources": [], "buildings": [],
        "start_villagers": 0, "start_scouts": 1,
        "player_two_starting_units": {"villagers": 0, "scouts": 1},
    }
    return entry, timer.timer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", type=Path)
    parser.add_argument("engine", type=Path, help="Compiled scout_duel executable")
    parser.add_argument("mechanics", type=Path)
    parser.add_argument("--swap-sides", action="store_true", help="Exchange the two starting positions")
    args = parser.parse_args()
    entry, timer = read_scout_start(args.scenario)
    if args.swap_sides:
        left, right = entry["starts"]
        left[1], right[1] = right[1], left[1]
        left[2], right[2] = right[2], left[2]
    with tempfile.TemporaryDirectory() as folder:
        cache = Path(folder) / "arena.json"
        cache.write_text(json.dumps({"2": {"scout_island#0": entry}}))
        subprocess.run(
            [str(args.engine.resolve()), str(args.mechanics.resolve()), str(timer)],
            check=True, env={**os.environ, "AOE_REAL_MAP_CACHE": str(cache)},
        )


if __name__ == "__main__":
    main()
