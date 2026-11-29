#!/usr/bin/env python3
"""Inspect one effect used to verify a Wonder Race economy profile."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dat", type=Path, help="standard-mode empires2_x2_p1.dat")
    parser.add_argument("--civilization", required=True, help="internal civilization name from civilizations.json")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--technology", type=int, help="DAT technology index")
    source.add_argument("--tech-tree", action="store_true")
    source.add_argument("--team-bonus", action="store_true")
    args = parser.parse_args()
    try:
        from genieutils.datfile import DatFile
    except ImportError:
        parser.error("install genieutils-py==0.1.2 in a local Python environment")
    try:
        rows = json.loads(args.dat.with_name("civilizations.json").read_bytes())["civilization_list"]
        matching = [i for i, row in enumerate(rows) if row["era"] == "base"
                    and row["internal_name"].lower() == args.civilization.lower()]
        if len(matching) != 1:
            raise ValueError(f"expected exactly one standard civilization matching {args.civilization!r}")
        raw_hash = hashlib.sha256(args.dat.read_bytes()).hexdigest()
        data = DatFile.parse(args.dat)
        if data.version != "VER 8.9" or len(rows) != len(data.civs):
            raise ValueError("this verifier expects the standard VER 8.9 roster and DAT")
        index = matching[0]
        civ = data.civs[index]
        if args.technology is not None:
            if not 0 <= args.technology < len(data.techs):
                raise ValueError("technology index is outside the DAT")
            tech = data.techs[args.technology]
            if tech.civ != index:
                raise ValueError("technology does not belong to this civilization")
            effect_id = tech.effect_id
        else:
            effect_id = civ.team_bonus_id if args.team_bonus else civ.tech_tree_id
        if not 0 <= effect_id < len(data.effects):
            raise ValueError("specified source has no effect block")
        effect = data.effects[effect_id]
    except (OSError, ValueError, IndexError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps({
        "dat_sha256": raw_hash,
        "civilization": rows[index]["internal_name"],
        "dat_civilization_index": index,
        "technology_index": args.technology,
        "effect_index": effect_id,
        "effect_name": effect.name,
        "commands": [{"opcode": x.type, "target": x.a, "field_b": x.b,
                      "field_c": x.c, "value": round(x.d, 6)} for x in effect.effect_commands],
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
