#!/usr/bin/env python3
"""1v1 (2-Player Tiny) Scenario Editor Collector wrapper around unified collect_8p_tiny_maps.py."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collect_8p_tiny_maps as collector  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(collector.main(default_mode="1v1"))
