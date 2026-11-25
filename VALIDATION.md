# Validation

Compared against Python 3.13 (`random.Random`, `aoe2_revised`) on this machine. Event hash is SHA-256 of `kind \t round(time*1e6) \t actor \n` for each event, in order. `round` is Python half-to-even; with tick 0.5 every event time is an exact multiple of 0.5, so the microsecond count is exact.

Entry point: `MacroEnv(seed).run_prior(seconds)` with tick 0.5, interval 20 s, horizon 1800 s, map 96, water `none`, one player, `legacy_gather_reach=True`.

## 1. Random

`Random(7000)` then five `random()`, `getrandbits(32)`, and `randrange(10)`:

| call | value |
|---|---|
| random | 0.32245340231603203 |
| random | 0.33955395652292353 |
| random | 0.22368546883478369 |
| random | 0.5283204904891827 |
| random | 0.05819249003461835 |
| getrandbits(32) | 2389094363 |
| randrange(10) | 2 |

C++ matched those bits, plus `Random(7000).shuffle(range(20))`, seeds 0, 1, -5, 7001, and `2**40+3`, and one `math.hypot` value that differs from `sqrt(dx*dx+dy*dy)` (`0x1.96210a7491dd5p+4`).

## 2. Paths

`tools/dump_ref.py paths` wrote 22 `find_path` cases (synthetic corner cut, offset start, multi-goal, blocked goal, already-there, and generated maps for seeds 7000, 7001, 42, 7, 99). C++ paths were identical on all 22, including lengths 0, 4, and up to 92.

## 3. Mapgen

`generate(seed, 96, n_players=1, water="none", wolves=0)`, which is what `MacroEnv` uses (`map_size=96`, `water="none"`).

- seed 7000: 117 resources, same id, kind, position, amount, passable, alive, owner
- seed 7001: 118 resources, same fields

Town Center placement matched as well.

## 4. Prior-rule games, seed 7000

Event triples `(kind, time_us, actor)` were identical, not only the hash.

| limit | events | sha256 | villagers | food | wood | gold | stone |
|---|---|---|---|---|---|---|---|
| 120 s | 115 | `a1708d774119df3ded70c52b8edf4680c212ce28a14a03b619082ff925fac452` | 7 | 6.259999999999244 | 50 | 100 | 200 |
| 300 s | 422 | `bf3b042171949b46ecb4fbfb99930e851061bb7ebeec567f72afe08e65cc0f42` | 11 | 76.49999999999851 | 55 | 100 | 200 |

No feudal or castle click in either game. Stockpile doubles matched Python (not just the printed rounding).

## 5. Through feudal, or 1200 s

Same prior game continued to 1200 s (feudal finished first, at 969 s). Full event list still matched.

| | |
|---|---|
| events | 4093 |
| sha256 | `9e2507afd82254752ffc413ccb22a99a5b32db953c395ffd110fc3d822ea1618` |
| feudal click | 800 s |
| feudal done | 969 s |
| castle | not reached |
| villagers | 38 |
| food / wood / gold / stone | 622.9049999999929 / 1583.0850000000012 / 225.38 / 200 |
| age | feudal |

600 s is a prefix of this run (same horizon 1800). Its hash is `7abfda7d216198bccb1a9d71c7083063b65e3b456993f6525b4ef81b49624b70` on both sides. Feudal has not been clicked yet at 600 s.

## Not claimed

`aoe2sim boom` (`Simulation.run_until` + boom_30 `MacroEco`) does not implement the automatic camp, farm, eco-tech, and age-up logic, so it was not compared. MCTS was not run.
