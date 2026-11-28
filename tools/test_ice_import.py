#!/usr/bin/env python3
"""Importer masks for Ice, Ice (Soft), and Ice, Navigable."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from import_scenarios import apply_terrain, entry


def main():
    # grass, deep water, shallows, Ice 35, Ice (Soft) 127, Ice Navigable 26
    water, amph, unbuildable, nofarm = apply_terrain([0, 1, 4, 35, 127, 26])
    expect = {
        "water": "010000",
        "amph": "001001",
        "unbuildable": "000111",
        "nofarm": "001111",
    }
    got = {"water": water, "amph": amph, "unbuildable": unbuildable, "nofarm": nofarm}
    for key, want in expect.items():
        if got[key] != want:
            print("terrain", key, got[key], "want", want)
            return 1
    blank = {"v": 0, "scout": 0, "ship": 0, "fish": 0}
    cached = entry({
        "size": 1,
        "water": "0",
        "amph": "1",
        "nofarm": "1",
        "unbuildable": "1",
        "res1": [],
        "res2": [],
        "blds": [],
        "starts": {},
        "su": {1: dict(blank), 2: dict(blank)},
    }, 1)
    if cached["unbuildable"] != "1" or cached["amphibious"] != "1" or cached["nofarm"] != "1" or cached["water"] != "0":
        print("cache dropped ice masks", cached["water"], cached["amphibious"], cached["unbuildable"], cached["nofarm"])
        return 1
    print("ice import masks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
