#!/usr/bin/env python3
"""Verify WONDER_RACE_MDP.md against macro_actions.json and src/policy.cpp."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "WONDER_RACE_MDP.md"
POLICY = ROOT / "src" / "policy.cpp"
EXPECTED_CATALOG_SHA256 = "6b4bfcb60eef6f2c0be3028144a815ccfb294fc0a89fdc22b1bfc434e99b115a"


def find_data_dir() -> Path:
    env_dir = os.environ.get("AOE2_REVISED_DIR")
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir) / "data")
    candidates.extend([
        ROOT.parent / "aoe2_revised" / "data",
        ROOT.parent / "strategy-games-ai" / "aoe2_revised" / "data",
        Path("/home/w/strategy-games-ai/aoe2_revised/data"),
    ])
    for cand in candidates:
        if (cand / "macro_actions.json").is_file():
            return cand
    raise FileNotFoundError("Could not locate aoe2_revised/data/macro_actions.json")


def parse_spec_actions(text: str) -> list[tuple[int, str]]:
    section_idx = text.find("## 59 Macro Actions")
    if section_idx < 0:
        raise ValueError("Missing '## 59 Macro Actions' section in WONDER_RACE_MDP.md")
    rows = []
    for line in text[section_idx:].splitlines():
        m = re.match(r"^\|\s*(\d+)\s*\|\s*`([a-z0-9_]+)`\s*\|", line)
        if m:
            rows.append((int(m.group(1)), m.group(2)))
    return rows


def main() -> int:
    data_dir = find_data_dir()
    actions = json.loads((data_dir / "macro_actions.json").read_text())
    if len(actions) != 59:
        print(f"Expected 59 macro actions, got {len(actions)}", file=sys.stderr)
        return 1
    joined_hash = hashlib.sha256("\n".join(actions).encode("utf-8")).hexdigest()
    if joined_hash != EXPECTED_CATALOG_SHA256:
        print(f"Catalog SHA-256 mismatch: {joined_hash} != {EXPECTED_CATALOG_SHA256}", file=sys.stderr)
        return 1

    spec_text = SPEC.read_text()
    if "wonder-race-mdp-1" not in spec_text or EXPECTED_CATALOG_SHA256 not in spec_text:
        print("WONDER_RACE_MDP.md missing revision id or catalog SHA-256", file=sys.stderr)
        return 1

    rows = parse_spec_actions(spec_text)
    if len(rows) != 59:
        print(f"Expected 59 action table rows in WONDER_RACE_MDP.md, got {len(rows)}", file=sys.stderr)
        return 1
    for expected_idx, (idx, name) in enumerate(rows):
        if idx != expected_idx or name != actions[expected_idx]:
            print(f"Row {expected_idx} mismatch: got ({idx}, {name}), expected ({expected_idx}, {actions[expected_idx]})",
                  file=sys.stderr)
            return 1

    policy_src = POLICY.read_text()
    for name in actions:
        if name.startswith("priority_"):
            assert 'action.rfind("priority_", 0) == 0' in policy_src
        elif name.startswith("market_"):
            assert 'action.rfind("market_", 0) == 0' in policy_src
        else:
            if f'"{name}"' not in policy_src:
                print(f"Action {name} not handled in src/policy.cpp", file=sys.stderr)
                return 1

    print(f"WONDER_RACE_MDP.md verified: 59 actions, catalog SHA-256 {joined_hash}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
