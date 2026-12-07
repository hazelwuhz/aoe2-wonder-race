#!/usr/bin/env python3
"""8-player Tiny FFA Scenario Editor importer wrapper (delegates to unified import_scenarios.py)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import import_scenarios as imp  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Import 8-player Tiny FFA scenarios via unified import_scenarios.py.")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--dedup", action="store_true")
    args = ap.parse_args()
    imp.run_import(mode="8p", jobs=args.jobs, rebuild=args.rebuild, dedup=args.dedup)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
