# Small Conquest scenarios

| Scenario | Start | Watch for |
| --- | --- | --- |
| Scout island | One Feudal Age Scout Cavalry per side, with water around the island | Both scouts receive an attack-move order at 3 seconds. Check the first hit, health and survivor. |
| Galley pond | One Feudal Age Galley per side, with land around the pond | The same opening orders. Check the projectile flight, first impact and survivor. |
| Village drill | Four villagers, a Town Center, a house and a resource stockpile per player | The computer player should build a Barracks and Blacksmith, train militia and research Forging. Its orders come from the embedded Arena Drill script. |

## Watch in Age of Empires II: Definitive Edition

In the game, use **Options → Open Game Folders** to find the user folder. Place
the three files from `scenarios/` in `resources/_common/scenario/`. Open one in
the Scenario Editor to inspect the start or run a test. For a recorded match,
select the file under **Custom Scenario**, leave Player 2 as a computer player
and enable game recording. In the village drill the computer should announce
“Arena Drill ready.” Look for the completed buildings, infantry and research
before testing the effect of the upgrade in combat.

The scenario already contains the drill script. To select it as a standalone
AI, install `Arena Drill.ai` and `Arena Drill.per` together in the game's AI
folder. The `.ai` file registers the name and the `.per` file contains the
rules. The stocked Feudal start makes the drill short. Competitive wins against
PromiDE and other custom AIs are tracked in issue #192 using regular starts.

## Reproduce the C++ scout trace

Run these commands from the repository root with the project's usual
`aoe2_revised` data directory beside it.

```sh
python3 -m pip install AoE2ScenarioParser==0.9.9
cmake -S . -B build
cmake --build build --target aoe2live -j 4
c++ -std=c++17 -Isrc experiments/conquest_arena/scout_duel.cpp \
  -Lbuild -laoe2live -Wl,-rpath,'$ORIGIN' -o build/scout_duel
python3 experiments/conquest_arena/replay_scout.py \
  'experiments/conquest_arena/scenarios/01 Scout island.aoe2scenario' \
  build/scout_duel ../aoe2_revised/data/mechanics.json > scout-duel.csv
```

The replayer reads the terrain, starting positions and opening-order time
from the editor file. It assigns the only enemy as each scout's target at
that time. The engine advances the scouts and calculates combat. The trace
ends at the first death. It exercises existing scout behavior with fog off.
Add `--swap-sides` to start each player at the other's position.

To regenerate the scenarios or check the three saved files after editing:

```sh
python3 experiments/conquest_arena/build_scenarios.py experiments/conquest_arena/scenarios
python3 -m unittest discover -s experiments/conquest_arena
```
