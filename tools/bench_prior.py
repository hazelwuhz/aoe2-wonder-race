#!/usr/bin/env python3
"""Time MacroEnv.run_prior. Read-only with respect to aoe2_revised."""
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/w/strategy-games-ai")
from aoe2_revised.macro_actions import MacroEnv  # noqa: E402


def once(seconds: float) -> float:
    t0 = time.perf_counter()
    env = MacroEnv(7000, horizon=1800.0, interval=20.0, tick=0.5)
    env.run_prior(seconds)
    return time.perf_counter() - t0


def main() -> None:
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 600.0
    repeats = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    times = [once(seconds) for _ in range(repeats)]
    print("seconds", seconds)
    print("repeats", times)
    print("min", min(times))


if __name__ == "__main__":
    main()
