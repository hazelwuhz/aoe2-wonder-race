# Answers to the 17 Nov 2026 questions (working notes; becomes a page section)

Conventions used everywhere below.
- **Fitness F** (one game, horizon H = 3,600 s game time): Wonder finished at t → F = 1 + (H − t)/H, in (1, 2].
  Not finished → F = 0.999 · (stage + frac)/4, in [0, 1), where stage = 0 Dark, 1 Feudal, 2 Castle, 3 Imperial
  and frac = share of the next step's cost in stock (Imperial: half Wonder resources in stock, half construction).
- **Stages** = the four ages plus the Wonder: Dark → Feudal → Castle → Imperial → Wonder done.
- **Start vector** = the hand-made parameter vector (no learning). **All fixes** = start vector with the five
  v6 stall-fix switches on (wonder_reserve, age_bank, market_gold_floor, prospect_needed, farm_when_no_food).
- Game seconds, not wall seconds, unless "CPU" or "wall" is written.

## A. Engine mechanics

**Fishing "radius limit" (fish_radius, search coordinate 112).** A maximum distance in tiles from one of the
player's docks; a fishing ship only takes fish within it. 0 (default) means no limit, so a ship can sail across
the map to the nearest unclaimed fish and spend most of its time travelling.

**Thompson sampling (node_choice = 1).** For each gather order, take the `node_pool` (default 6) nearest known,
reachable nodes with room. For each node n draw θ_n ~ Beta(1 + s_n, 1 + f_n) where s_n = deposits made from n
so far and f_n = orders to n that the engine refused (prior Beta(1,1)). Score = θ_n · exp(−d_n / τ), d_n = walking
distance in tiles (8-neighbour breadth-first search over walkable tiles, unit cost per step, to the nearest tile
next to n), τ = ts_tau (default 8 tiles, coordinate 110). Try nodes in descending score; a refusal adds 1 to f_n
and the next is tried. Updates: after every deposit s_n += 1 for the node the villager returns to; after every
refusal f_n += 1. Per player, kept for the whole game, no forgetting. Caveat: s counts trips and f counts refused
orders, so θ is a heuristic credit score, not a calibrated success probability.

**Cost of the walking-distance search.** One BFS over the 120×120 map per gather order when node_choice = 1 or a
drop-distance cap is on. Measured on the same 25 games (v7): mean CPU per 1-hour game 11.6 s (nearest node, no
BFS) vs 11.8–12.9 s with Thompson sampling (pool 12 / pool 6) → +1% to +11%, and part of that is different play.

**Worker limit per node — where the numbers came from, and the fix.** mechanics.json had worker_slots: tree,
gold tile, stone tile, berry bush, farm, fish 1; sheep 6; boar 8; deer 4. They were inherited from the first
Python model's data file with no source (the file's own label says the berry/gold/stone/wood block was "carried
from the previous json, not re-verified"). The real game has no per-node cap: villagers crowd around a resource
until there is no room. So 1 was wrong, and "2 is best, 3 worse" was a tuning artefact of a wrong model (3 per
tree let more villagers pile onto the nearest trees and walk less... but stacked on the same tile, which the real
game forbids). Fix (v11, in progress): capacity from free standing room around each node, not its type.

**Gather reach limit (Q39).** v9 rule: within 0.1 tile of the tile's edge (standing 0.05 out). Smaller is
possible (any value > 0); the limit that keeps every reachable node reachable is "the standing spot must be on a
walkable neighbour tile", which any edge distance < 1 tile satisfies. It does not make reachable nodes
unreachable: the walk target is the nearest point of a walkable neighbour tile.

**Do sheep, deer and boar block movement? (Q40).** In our engine no unit blocks movement (no unit collision).
In the real game animals and units are solid (they have a collision radius) but are pushed aside or walked around,
so they rarely block a path completely. Unit collision is item W2 (in progress).

**Hunting range (Q41).** A villager attacks an animal from within hunt_range() = 1.0 tile + 0.2 slack of its
centre (villager melee reach); it then gathers the carcass with the 1.8-tile rule for passable nodes.

**Do civilization and technology bonuses stack, additively or multiplicatively? (Q42).** In the game data every
work-rate bonus is an "attribute multiply" effect (type 5), so they multiply: Celts ×1.15 lumberjacks and
Double-Bit Axe ×1.2 → ×1.38 (our engine multiplies too: correct). Carry is different: a civ carry bonus is an
"attribute add" (type 4, e.g. Aztecs +3) applied at game start, and Wheelbarrow is a multiply ×1.2695 (not 1.25).
The game therefore gives Aztecs (10 + 3) × 1.2695 = 16.5; v10 and earlier computed 10 × 1.25 + 3 = 15.5. Fixed in v10.

**How farms work (Q43).** A farm is a 3×3 building (60 wood; reseed 60 wood) holding 175 food (Chinese 192.5
since v10). One farmer works it at 0.32 food/s, standing on it (farms are walkable), carrying 10 food to the
nearest Mill or Town Center (Khmer: deposited in place, ×0.95 work rate since v10). When empty it must be reseeded.
Not modelled: Horse Collar / Heavy Plow / Crop Rotation (+75/+125/+175 food), farm build time variations.

## B. Civilizations (W21, W23)
Read straight from the installed game's data file (effects decoded by name), not from memory:
- Chinese: +3 villagers but −200 food and −50 wood (the penalty was missing: games started 0 food / 150 wood now);
  research cost ×0.95/0.90/0.85 from Feudal/Castle/Imperial, which includes Castle and Imperial Age (760F/190G and
  900F/720G); Town Center population 15 (the in-game text says "+15", the data sets 15); TC line of sight +7;
  farms +10% food (team bonus, which applies to the player too). All missing before v10.
- Goths: hunters carry +15; hunter work rate ×0.813 but ×1.23 food credited (same food per second, animals last
  longer); +10 population in Imperial. Missing before v10.
- Aztecs: +50 starting gold (missing). Khmer: farmers ×0.95 (missing). Britons: Town Centers −50% wood from Castle
  Age (missing). Huns: scouting horse from the first TC on nomad starts (missing; modelled as a scout).
- Effect on the 25 benchmark games (v10 vs v9 table): start vector 0.567 → 0.551 and 6 → 5 Wonders; all fixes
  0.729 → 0.733, 7 → 7. Chinese games: Castle 130–240 s later, Wonder up to 209 s later.
