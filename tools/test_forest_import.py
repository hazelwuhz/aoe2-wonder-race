"""Regression for scenario forests represented by terrain and resource objects."""
from types import SimpleNamespace

from import_scenarios import add_bamboo_wood, kind_of


def test_forest_import():
    terrain = [
        SimpleNamespace(terrain_id=18, xy=(0, 0)),
        SimpleNamespace(terrain_id=18, xy=(1, 0)),
        SimpleNamespace(terrain_id=18, xy=(0, 1)),
        SimpleNamespace(terrain_id=0, xy=(1, 1)),
    ]
    resources = {1: [["gold", 0, 1]], 2: [["wood", 1, 0]]}
    add_bamboo_wood(terrain, resources)
    assert resources == {1: [["gold", 0, 1], ["wood", 0, 0]], 2: [["wood", 1, 0]]}
    assert kind_of("bush_a") == kind_of("bush_b") == "wood"
    assert kind_of("forage_bush") == "berries"


if __name__ == "__main__":
    test_forest_import()
