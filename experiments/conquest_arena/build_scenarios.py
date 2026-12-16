"""Generate three small Scenario Editor files for Age of Empires II: DE."""

import argparse
from pathlib import Path

from AoE2ScenarioParser.datasets.buildings import BuildingInfo
from AoE2ScenarioParser.datasets.object_support import Civilization, StartingAge
from AoE2ScenarioParser.datasets.other import OtherInfo
from AoE2ScenarioParser.datasets.players import PlayerId
from AoE2ScenarioParser.datasets.terrains import TerrainId
from AoE2ScenarioParser.datasets.trigger_lists.diplomacy_state import DiplomacyState
from AoE2ScenarioParser.datasets.trigger_lists.victory_condition import VictoryCondition
from AoE2ScenarioParser.datasets.units import UnitInfo
from AoE2ScenarioParser.scenarios.aoe2_de_scenario import AoE2DEScenario


SIZE = 48
SEATS = (PlayerId.ONE, PlayerId.TWO)
AI_FILE = Path(__file__).with_name("Arena Drill.per")


def make_arena(water=False):
    scenario = AoE2DEScenario.from_default(scenario_version="1.59")
    scenario.map_manager.map_size = SIZE
    scenario.player_manager.active_players = len(SEATS)
    for tile in scenario.map_manager.terrain:
        inside = 4 <= tile.x < SIZE - 4 and 4 <= tile.y < SIZE - 4
        tile_is_water = inside if water else not inside
        tile.terrain_id = TerrainId.WATER_MEDIUM if tile_is_water else TerrainId.GRASS_1
        tile.elevation = 0
    scenario.option_manager.victory_condition = VictoryCondition.CONQUEST
    scenario.option_manager.lock_teams = True
    for seat, opponent in zip(SEATS, reversed(SEATS)):
        player = scenario.player_manager.players[seat]
        player.civilization = Civilization.BRITONS
        player.lock_civ = True
        player.human = seat == PlayerId.ONE
        player.set_player_diplomacy(opponent, DiplomacyState.ENEMY)
        player.starting_age = StartingAge.FEUDAL_AGE
        player.initial_player_view_x = SIZE // 2
        player.initial_player_view_y = SIZE // 2
        player.set_none_ai()
    return scenario


def duel(unit, water=False):
    scenario = make_arena(water)
    opening = scenario.trigger_manager.add_trigger("Both units advance")
    opening.new_condition.timer(timer=3)
    for seat, x in zip(SEATS, (18, 29)):
        fighter = scenario.unit_manager.add_unit(seat, unit.ID, x + 0.5, 24.5)
        opening.new_effect.attack_move(
            source_player=seat, selected_object_ids=[fighter.reference_id],
            location_x=SIZE - 1 - x, location_y=24,
        )
    scenario.message_manager.instructions = (
        "One unit per side. After three game seconds both receive an attack-move order. "
        "Watch the first hit, remaining health and final survivor."
    )
    return scenario


def production_drill():
    scenario = make_arena()
    script = AI_FILE.read_text(encoding="ascii")
    for seat in SEATS:
        player = scenario.player_manager.players[seat]
        player.set_custom_ai(AI_FILE.stem, ai_script=script)
        player.food, player.wood, player.gold = 650, 600, 100
        # Player two begins at the mirror image of player one's town.
        def place(obj, x, y):
            world_x = x if seat == PlayerId.ONE else SIZE - x
            owner = PlayerId.GAIA if isinstance(obj, OtherInfo) else seat
            scenario.unit_manager.add_unit(owner, obj.ID, world_x, y)

        place(BuildingInfo.TOWN_CENTER, 12.0, 24.0)
        place(BuildingInfo.HOUSE, 12.0, 18.0)
        for x, y in ((15.5, 22.5), (15.5, 23.5), (15.5, 24.5), (15.5, 25.5)):
            place(UnitInfo.VILLAGER_MALE, x, y)
        for y in (27.5, 28.5, 29.5, 30.5):
            place(OtherInfo.TREE_OAK_FOREST, 8.5, y)
        place(OtherInfo.FORAGE_BUSH, 8.5, 21.5)
        place(OtherInfo.GOLD_MINE, 8.5, 17.5)
        player.initial_player_view_x = 12 if seat == PlayerId.ONE else 36
    scenario.message_manager.instructions = (
        "Both sides start in Feudal Age with four villagers, a Town Center, a house and "
        "enough resources to build a Barracks and a Blacksmith, train militia and research "
        "Forging. Watch the computer player's decisions. There are no scripted orders."
    )
    return scenario


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory for the three .aoe2scenario files")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, scenario in (
        ("01 Scout island", duel(UnitInfo.SCOUT_CAVALRY)),
        ("02 Galley pond", duel(UnitInfo.GALLEY, water=True)),
        ("03 Village drill", production_drill()),
    ):
        scenario.write_to_file(str(args.output / f"{name}.aoe2scenario"))


if __name__ == "__main__":
    main()
