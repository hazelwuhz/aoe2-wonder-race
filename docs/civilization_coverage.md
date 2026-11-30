# Wonder Race civilization coverage

The standard roster is 56 playable civilizations in the installed base data
index, plus the simulator's generic control. The six Antiquity civilizations
use a different ruleset. The original nine playable civilizations and generic
remain available under the legacy settings. A selectable profile can include
only a subset of that civilization's economic bonuses.

## Verified effects in this patch

The data source is the standard-mode `empires2_x2_p1.dat` in the installed
game, format `VER 8.9`, SHA-256
`d0aefd92428e2215d6f4d9b1d544901e6f171e19183f9e0b88218de5153a337f`.
The numbers below were cross-checked by reading the named civilization
tech-tree and team-bonus effects or the civilization-specific technologies
with `genieutils-py==0.1.2`. Numeric technology IDs are DAT indices, not the
simulator's macro action IDs. The simulator rounds modified stock costs to
whole units, as it does for historical civilization discounts.

| Civilization | Simulator effects implemented here | DAT evidence |
|---|---|---|
| Teutons | Farms cost 60% of normal | Technology 314 |
| Japanese | Three gathering camps half price, fishing ship work rate 1.05/1.10/1.15/1.20 by age | Technologies 306, 340, 422–424 |
| Byzantines | Imperial research costs 67% of normal; building sight gains four tiles in Feudal and another four in Castle | Byzantines Tech Tree, Town Watch 8 and Town Patrol 280 |
| Persians | Start with 50 extra food and wood, Town Center and dock work 5/10/15/20% faster by age | Technologies 223, 409 |
| Saracens | Market costs 100 less wood, market fee 5% under the simulator's existing pricing model, transports have double capacity and hit points | Technologies 337, 355 |
| Turks | Gold miners work 25% faster | Technology 300 |
| Vikings | Free Feudal Wheelbarrow and free Castle villagers' Hand Cart effect, stacking the extra speed and carry with Wheelbarrow | Technologies 213, 249, 392, 400 and Vikings Tech Tree |
| Hindustanis | Villager food costs are 92%/87%/82%/77% of the base by age, rounded using the simulator convention | Technologies 496–498, 553 |
| Mayans | One extra villager and 50 less starting food; gathering credits 1.15 units per unit removed, with DAT work-rate factors of 0.87 (0.81 for farmers) | Technologies 227, 554 and Mayans Tech Tree |
| Koreans | Stone miners work 20% faster, villagers see three tiles farther | Koreans Tech Tree and Team Bonus |
| Lithuanians | 100 food for every already completed Town Center at game start and for each subsequently completed one | Technology 697 and unit 888's completion grant |
| Mongols | The player's scout sees two tiles farther | Mongols Team Bonus |
| Italians | Age-ups and fishing ships cost 85% of normal; Fishing Lines and Gillnets cost 75% | Italians Tech Tree (research IDs 906 and 65) |
| Incas | Houses hold five additional population, Town Centers cost 85% of their usual stone, and a standard starting Town Center gives one owned herdable | Technologies 158, 495, 730 and unit 305's starting food store |
| Slavs | Farmers work 23% faster | Slavs Tech Tree |
| Ethiopians | Each age-up grants 100 food and 100 gold | Technologies 587–589 |
| Malay | Completed Docks see six tiles farther | Malay Team Bonus |
| Berbers | Villagers move 5% faster in Dark Age and 10% faster afterward; fishing and transport ships move 10% faster | Technologies 584, 585, 600 |
| Bulgarians | Town Centers require half their normal stone | Technology 694 |
| Burmese | Double Bit Axe on reaching Feudal without payment, plus starting relic locations under fog | Technologies 202, 645 and Burmese team bonus (Gaia class 42) |
| Sicilians | 100 extra starting stone, Town Center and castle construction durations 0.5× and 0.66667× | Technologies 228, 770 |
| Dravidians | 200 wood per age-up; fishing ships and villagers gathering shore fish carry 15 more food | Technologies 844, 851–853 |
| Bengalis | Each completed owned Town Center grants two villagers at each age-up | Technologies 847–849 |
| Romans | Villager construction and gathering 5% faster, with an additional farmer work-rate factor | Technology 887 |
| Muisca | Half the usual gold cost to age up | Technology 1367 |
| Tupi | 25 more of each starting resource | Technology 1394 |

For Spanish and Malay timing, use `tools/read_civ_timing.py`. Run
the effect inspector to reproduce a specific DAT lookup from the table. For
example, with the pinned Python reader installed:

```sh
python3 tools/read_civ_effect.py /path/to/empires2_x2_p1.dat --civilization Saracens --technology 355
```

Run
`tools/check_civ_coverage.py /path/to/civilizations.json --engine build-local/aoe2sim`
to enumerate the unimplemented standard IDs against the local install. That
check measures roster coverage. It cannot establish economic parity for a
selectable profile.

Ethiopian and Dravidian stock rewards apply to age advancements during the
match. The benchmark starts in Dark Age and does not model separate rewards
for later-age starts. The Ethiopian outpost line-of-sight team bonus and
Dravidian military-unit discounts fall outside the benchmark action set.
The Berber ship bonus also changes trade-ship work rate in the DAT. The
benchmark models land trade carts and has no trade ships.
The Mongol scouting effect applies to the owner's scout in solo and 1v1.
Shared team vision and upgraded military cavalry units fall outside this
benchmark action set.
The Italian discount also covers other research in the DAT. Fishing Lines and
Gillnets are the discounted Dock or University technologies this benchmark
currently offers.
The simulator covers Malay age-up timing and Dock sight. Fish traps and
upgraded coastal buildings are outside the current benchmark action set.
The Mayan productivity factor applies to the worker's yield. The resource pool
keeps the same starting amount when another player gathers from it. The ship
effect applies to the two fish types the simulator models.
Hindustani age-dependent discounts use the combined modifiers from the DAT and
leave the benchmark's nominal asset valuation unchanged. A cancelled training
order refunds its paid price even when the player has since advanced an age.
Byzantine free scouting technology is modeled as sight on completed buildings
in the covered DAT classes. Farms, walls and gates keep their own sight.
Bengali age-up villagers spawn immediately at completed Town Centers with a
walkable adjacent tile, including when regular training is housing-capped.
The simulator starts in Dark Age and omits later-age start compensation and
ship regeneration from this economy profile.
The Inca starting herdable uses the regular sheep abstraction, with the
confirmed equivalent starting food stock, hit points, and sight. The
simulator grants it in standard starts with a completed Town Center.
Nomad timing and the non-Town-Center stone discount remain open.
Burmese relic knowledge does not reveal tiles or update an unseen relic's
position after the match begins. Bow Saw, Two-Man Saw and Monastery technologies
are outside the current research action set.
Viking Hand Cart is represented by the verified age-based villager effect
because paid Hand Cart is absent from the shared research action set. The Dock
team bonus remains outside this profile.

## Remaining work

- Complete economic coverage within the selectable profiles. One example is
  adding supported free economy upgrades to civilizations with those bonuses.
- Add poolable engine rules for the remaining profiles. Examples include
  age-gated free villagers and upgrades, earlier production buildings,
  secondary resource income, movable drop-off points, herdable garrisoning,
  and civilization-specific economy buildings.
- Run same-start comparisons on land and water using versioned manifests.
  Compare unchanged scripted openings first, then compare independently tuned
  openings on untouched starts. Record the game-data revision, each profile's
  modeled effects, the scenario cache and all timeout counts.
