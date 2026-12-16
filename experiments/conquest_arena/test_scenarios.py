"""Check the saved editor files, including the rules embedded in the village drill."""

from collections import Counter
import contextlib
import io
from pathlib import Path
import unittest

from AoE2ScenarioParser.datasets.buildings import BuildingInfo
from AoE2ScenarioParser.datasets.conditions import ConditionId
from AoE2ScenarioParser.datasets.effects import EffectId
from AoE2ScenarioParser.datasets.object_support import Civilization, StartingAge
from AoE2ScenarioParser.datasets.terrains import TerrainId
from AoE2ScenarioParser.datasets.trigger_lists.diplomacy_state import DiplomacyState
from AoE2ScenarioParser.datasets.trigger_lists.victory_condition import VictoryCondition
from AoE2ScenarioParser.datasets.units import UnitInfo
from AoE2ScenarioParser.scenarios.aoe2_de_scenario import AoE2DEScenario


HERE = Path(__file__).resolve().parent


class ScenarioFiles(unittest.TestCase):
    def load(self, name, water):
        with contextlib.redirect_stdout(io.StringIO()):
            scenario = AoE2DEScenario.from_file(str(HERE / "scenarios" / name))
        self.assertEqual(scenario.map_manager.map_size, 48)
        self.assertEqual(scenario.player_manager.active_players, 2)
        self.assertEqual(scenario.option_manager.victory_condition, VictoryCondition.CONQUEST)
        self.assertTrue(scenario.option_manager.lock_teams)
        for tile in scenario.map_manager.terrain:
            interior = 4 <= tile.x < 44 and 4 <= tile.y < 44
            expected_water = interior if water else not interior
            self.assertEqual(tile.terrain_id, TerrainId.WATER_MEDIUM if expected_water else TerrainId.GRASS_1)
        for seat, enemy in ((1, 2), (2, 1)):
            player = scenario.player_manager.players[seat]
            self.assertEqual(player.civilization, Civilization.BRITONS)
            self.assertEqual(player.starting_age, StartingAge.FEUDAL_AGE)
            self.assertEqual(player.diplomacy[enemy - 1], DiplomacyState.ENEMY)
            self.assertEqual(player.human, seat == 1)
        return scenario

    def check_duel(self, filename, water, kind):
        scenario = self.load(filename, water)
        self.assertFalse(scenario.unit_manager.get_player_units(0))
        (opening,) = scenario.trigger_manager.triggers
        (timer,) = opening.conditions
        self.assertEqual(timer.condition_type, ConditionId.TIMER)
        self.assertEqual(timer.timer, 3)
        self.assertFalse(opening.looping)
        self.assertTrue(opening.enabled)
        self.assertEqual(len(opening.effects), 2)
        orders = {effect.source_player: effect for effect in opening.effects}
        for seat, start_x, target_x in ((1, 18.5, 29), (2, 29.5, 18)):
            (fighter,) = scenario.unit_manager.get_player_units(seat)
            self.assertEqual(fighter.unit_const, kind.ID)
            self.assertEqual((fighter.x, fighter.y), (start_x, 24.5))
            self.assertEqual(orders[seat].effect_type, EffectId.ATTACK_MOVE)
            self.assertEqual(orders[seat].selected_object_ids, [fighter.reference_id])
            self.assertEqual((orders[seat].location_x, orders[seat].location_y), (target_x, 24))

    def test_scout_island(self):
        self.check_duel("01 Scout island.aoe2scenario", False, UnitInfo.SCOUT_CAVALRY)

    def test_galley_pond(self):
        self.check_duel("02 Galley pond.aoe2scenario", True, UnitInfo.GALLEY)

    def test_village_drill(self):
        scenario = self.load("03 Village drill.aoe2scenario", False)
        self.assertFalse(scenario.trigger_manager.triggers)
        script = (HERE / "Arena Drill.per").read_text(encoding="ascii")
        self.assertTrue((HERE / "Arena Drill.ai").is_file())
        for seat in (1, 2):
            player = scenario.player_manager.players[seat]
            self.assertEqual(player.personality, "Arena Drill")
            self.assertEqual(player.ai_script, script)
            self.assertEqual((player.food, player.wood, player.gold, player.stone), (650, 600, 100, 0))
            self.assertEqual(
                Counter(unit.unit_const for unit in scenario.unit_manager.get_player_units(seat)),
                {UnitInfo.VILLAGER_MALE.ID: 4, BuildingInfo.TOWN_CENTER.ID: 1, BuildingInfo.HOUSE.ID: 1},
            )


if __name__ == "__main__":
    unittest.main()
