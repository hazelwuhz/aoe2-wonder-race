#!/usr/bin/env python3
"""Read-only reference dumps from aoe2_revised. Does not modify that package."""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from pathlib import Path

reference = os.environ.get("AOE2_REVISED_DIR")
if reference:
    sys.path.insert(0, str(Path(reference).resolve().parent))
else:
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from aoe2_revised.mapgen import WorldMap, generate  # noqa: E402
from aoe2_revised.model import Building, Point  # noqa: E402
from aoe2_revised.pathfinding import find_path  # noqa: E402
from aoe2_revised.macro_actions import MacroEnv, game_metrics  # noqa: E402


def event_hash(events) -> str:
    h = hashlib.sha256()
    for e in events:
        micros = int(round(e.time * 1_000_000))
        h.update(f"{e.kind}\t{micros}\t{e.actor}\n".encode())
    return h.hexdigest()


def dump_rng(path: Path) -> None:
    lines = []
    r = random.Random(7000)
    vals = [r.random() for _ in range(5)]
    lines.append("five " + " ".join(v.hex() for v in vals))
    lines.append(f"bits {r.getrandbits(32)}")
    lines.append(f"rr {r.randrange(10)}")
    r = random.Random(7000)
    xs = list(range(20))
    r.shuffle(xs)
    lines.append("shuffle " + " ".join(map(str, xs)))
    for s in (0, 1, -5, 7000, 7001, 2**40 + 3):
        r = random.Random(s)
        lines.append(f"seed {s} {r.random().hex()} {r.getrandbits(32)}")
    path.write_text("\n".join(lines) + "\n")


def dump_map(seed: int, path: Path) -> None:
    world = generate(seed, 96, n_players=1, water="none", wolves=0)
    lines = [f"size {world.width} {world.height} next {world.next_id}"]
    for b in world.buildings.values():
        lines.append(
            f"building {b.id} {b.kind} {float(b.position.x).hex()} {float(b.position.y).hex()} {b.width} {b.height} {b.owner} {float(b.hp).hex()}"
        )
    for n in world.resources.values():
        lines.append(
            f"res {n.id} {n.kind} {float(n.position.x).hex()} {float(n.position.y).hex()} {float(n.amount).hex()} {int(n.passable)} {int(n.alive)} {n.owner}"
        )
    lines.append(f"count {len(world.resources)}")
    path.write_text("\n".join(lines) + "\n")


def dump_paths(path: Path) -> None:
    cases = []

    def add(world, start, goals, tag):
        p = find_path(world, start, set(goals))
        blocked = sorted((int(t.x), int(t.y)) for t in world.blocked_tiles())
        cases.append(
            {
                "tag": tag,
                "w": world.width,
                "h": world.height,
                "blocked": blocked,
                "start": [start.x, start.y],
                "goals": [[g.x, g.y] for g in goals],
                "path": [[pt.x, pt.y] for pt in p],
            }
        )

    # synthetic corner-cut map
    w = WorldMap(8, 8)
    w.buildings[1] = Building(1, "house", Point(3, 3), 1, 1, owner=1, hp=1)
    w.invalidate()
    add(w, Point(2, 2), [Point(4, 4)], "corner")
    add(w, Point(0, 0), [Point(7, 7)], "open")
    add(w, Point(1.2, 1.4), [Point(6, 2)], "offset-start")
    add(w, Point(3, 2), [Point(3, 4), Point(4, 3)], "multi")
    # blocked goal
    add(w, Point(0, 3), [Point(3, 3)], "into-block")
    # already there
    add(w, Point(1, 1), [Point(1, 1)], "there")

    rng = random.Random(1)
    for i, seed in enumerate([7000, 7001, 42, 7, 99]):
        world = generate(seed, 96, n_players=1, water="none", wolves=0)
        tiles = [(x, y) for x in range(world.width) for y in range(world.height)]
        for k in range(3):
            rng.shuffle(tiles)
            # pick a walkable start and a walkable goal far-ish
            start = None
            goal = None
            for x, y in tiles:
                if Point(x, y) not in world.blocked_tiles():
                    if start is None:
                        start = Point(x, y)
                    elif abs(x - start.x) + abs(y - start.y) > 15:
                        goal = Point(x, y)
                        break
            if start and goal:
                sx = start.x + (0.3 if k == 1 else 0.0)
                sy = start.y - (0.2 if k == 2 else 0.0)
                add(world, Point(sx, sy), [goal], f"map{seed}-{k}")
    # one impossible: goal is a wood tile
    world = generate(7000, 96, n_players=1, water="none", wolves=0)
    wood = next(n for n in world.resources.values() if n.kind == "wood")
    add(world, Point(48, 48), [wood.position], "wood-goal")
    path.write_text(json.dumps(cases))
    print(f"paths {len(cases)}", file=sys.stderr)


def run_prior(seed: int, seconds: float, tick: float, legacy: bool) -> dict:
    env = MacroEnv(seed, horizon=max(1800.0, seconds), interval=20.0, tick=tick)
    if not legacy:
        env.sim.legacy_gather_reach = False
    env.run_prior(seconds)
    sim = env.sim
    pl = sim.players[1]
    ev = sim.events
    def t_of(kind, research):
        for e in ev:
            if e.kind == kind and e.detail.get("research") == research:
                return e.time
        return None
    from aoe2_revised.model import Resource
    out = {
        "seed": seed,
        "seconds": seconds,
        "tick": tick,
        "legacy": legacy,
        "end_time": sim.time,
        "villagers": sum(v.owner == 1 for v in sim.villagers.values()),
        "food": pl.stockpile[Resource.FOOD],
        "wood": pl.stockpile[Resource.WOOD],
        "gold": pl.stockpile[Resource.GOLD],
        "stone": pl.stockpile[Resource.STONE],
        "age": pl.age,
        "feudal_click": t_of("research_started", "feudal_age"),
        "feudal_done": t_of("research_completed", "feudal_age"),
        "castle_click": t_of("research_started", "castle_age"),
        "castle_done": t_of("research_completed", "castle_age"),
        "n_events": len(ev),
        "sha256": event_hash(ev),
        "events": [[e.kind, int(round(e.time * 1_000_000)), e.actor, e.detail.get("research", "")] for e in ev],
    }
    return out


def main() -> None:
    cmd = sys.argv[1]
    out = Path(sys.argv[2])
    if cmd == "rng":
        dump_rng(out)
    elif cmd == "map":
        dump_map(int(sys.argv[3]), out)
    elif cmd == "paths":
        dump_paths(out)
    elif cmd == "prior":
        seed = int(sys.argv[3])
        seconds = float(sys.argv[4])
        tick = float(sys.argv[5])
        legacy = bool(int(sys.argv[6]))
        data = run_prior(seed, seconds, tick, legacy)
        # summary without full events, plus events file
        summary = {k: v for k, v in data.items() if k != "events"}
        out.write_text(json.dumps(summary, indent=2) + "\n")
        ev_path = out.with_suffix(".events")
        with ev_path.open("w") as f:
            for kind, micros, actor, research in data["events"]:
                f.write(f"{kind}\t{micros}\t{actor}\t{research}\n")
        print(json.dumps(summary, indent=2))
    else:
        raise SystemExit("usage")


if __name__ == "__main__":
    main()
