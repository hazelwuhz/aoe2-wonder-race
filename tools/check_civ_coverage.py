#!/usr/bin/env python3
"""Compare the simulator roster with a local standard-mode civilization index."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def names(rows, era):
    return {
        {"indians": "hindustanis"}.get(row["internal_name"].lower(), row["internal_name"].lower())
        for row in rows if row["era"] == era and row["internal_name"].lower() != "gaia"
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("civilizations", type=Path, help="installed standard-mode civilizations.json")
    parser.add_argument("--engine", type=Path, required=True)
    args = parser.parse_args()
    try:
        raw = args.civilizations.read_bytes()
        rows = json.loads(raw)["civilization_list"]
        standard, antiquity = names(rows, "base"), names(rows, "antiquity")
        if not standard or standard & antiquity:
            raise ValueError("invalid civilization index")
        engine = args.engine.resolve()
        modern = set(subprocess.check_output([str(engine), "civ-list"], text=True).split())
        legacy = set(subprocess.check_output([str(engine), "civ-list", "--legacy", "1"], text=True).split())
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    print(json.dumps({
        "civilizations_sha256": hashlib.sha256(raw).hexdigest(),
        "standard_count": len(standard),
        "standard_selectable_count": len(standard & modern),
        "selectable": sorted(standard & modern),
        "unimplemented": sorted(standard - modern),
        "legacy_selectable_count": len(standard & legacy),
        "alternate_ruleset": sorted(antiquity),
        "other_selectable": sorted(modern - standard),
    }, indent=2))


if __name__ == "__main__":
    main()
