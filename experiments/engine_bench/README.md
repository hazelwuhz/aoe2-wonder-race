# Engine benchmark (issue #189)

This folder holds the first baseline from `tools/engine_bench` and
`tools/engine_bench_suite.py`. It answers three questions from #189: how fast the
headless engine runs at 2, 4 and 8 seats, where the time goes, and what the live
frame interface costs a viewer.

## What we found

- **The scripted controllers cost far more than the engine.** At every size the
  controllers (`Policy::update` for all seats) take 79–92% of the game loop. The
  engine's own step stays under 1 ms per 0.5 s tick up to about 400 units on the
  map and grows roughly in line with population (left panel of
  `cost_vs_population.png`). The controllers grow faster than that and come in
  bursts: their median per tick is well under 1 ms, but the 95th percentile reaches
  20 ms at 8 seats on the open map and 60 ms on the walled map.
- **The controllers search for paths 8–30 times as often as the engine does.**
  On the walled map with 8 seats they made 316,246 path requests and 7.5 million
  A* expansions in 40 game minutes, against 11,120 requests and 264,291
  expansions inside the engine step. No search hit the 20,000-expansion cap.
- **Inside the engine step, fog and villagers lead.** Fog is the largest phase at
  8 seats (28–49%), followed by villagers, unit separation and Town Center
  arrows. The resource phase is larger than expected (3–13%).
- **Speed at 40 game minutes, headless, one CPU core:** about 620 game seconds per
  wall second with 2 seats on the open map, 265 with 4 and 123 with 8. The walled
  map with 8 seats is the slowest case at 48, because its population is highest
  (668 at the end).
- **Live frames are cheap to build but large.** Building and copying a frame takes
  0.14–0.6 ms. A frame is 110–330 KiB, so a 40-minute game recorded every tick is
  0.5–1.5 GB raw and 60–140 MB with zlib. A replay format should store commands
  (#183) rather than frames.
- **Timing does not change the game.** For every case the run with timers and
  counters on and the run with them off end in the same state digest.

The full tables are in `results_2026-12-16/summary.md`.

## First limit and target

The first limit is the scripted controllers, then fog inside the engine step.
The initial target in #189, real time at eight seats, is already met with room
to spare: the slowest case runs at 48 game seconds per wall second, and its
worst live tick (60 ms at the 95th percentile, controllers included) still fits
inside a 0.5 s tick. A target for training speed is still open.

## How it was measured

- Host: one cloud container, Intel Xeon at 2.30 GHz, GCC 13.3, optimized build.
  Each case ran three times; the tables show medians.
- Maps: three exported editor maps from the 8-seat cache. `open` is acclivity#1,
  `walled` is fortress#0 and `transport` is graupel#0. The 2- and 4-seat versions
  keep seats 1..N and Gaia from the 8-seat export, so a 2-seat game is not a
  hand-made 1v1 map.
- Controllers: the `boom` policy for every seat, 2400 game seconds, 0.5 s ticks,
  fog on.
- Build: main does not yet load 4- and 8-seat editor maps (#178, fixed in #194).
  These numbers come from a local build of main with #194 merged in. The
  2-seat open map on main alone runs at 606 game seconds per wall second, within
  2% of the integrated build.
- Not measured: drawing in the SDL or pygame viewer. This container has no display
  and no sprite package, so the live columns cover frame building and copying only.

## Reproduce

```sh
cmake -S . -B build -DAOE2_REVISED_DIR=/path/to/aoe2_revised
cmake --build build --target engine_bench aoe2live
cd build
python3 ../tools/engine_bench_suite.py --bench ./engine_bench \
  --cache /path/to/named_map_cache_8p.json --out bench_out --seconds 2400 --repeats 3
```

The cache is the 8-seat named map cache (`named_map_cache_8p_tiny_real.json.gz`
on the `results/comprehensive-textbook-benchmarks` branch). The suite reads it
zipped or unzipped. A single
run looks like this:

```sh
./engine_bench --map fortress#0 --players 8 --seconds 2400 --policy boom --mode headless --check
```

`--check` runs the game twice, with and without the timers, and fails if the
final states differ.

## Files

- `results_2026-12-16/summary.md`: all tables.
- `results_2026-12-16/runs.jsonl.gz`: one JSON record per run (schema
  `engine_bench_v1`), with counters, phase times and 30-second samples.
- `results_2026-12-16/cost_vs_population.csv` and `.png`: wall time per tick
  against population.
- `results_2026-12-16/checks.jsonl`: the timer on/off comparisons.
