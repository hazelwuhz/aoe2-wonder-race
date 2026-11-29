#!/usr/bin/env python3
"""Verify the timing effects used by the Spanish and Malay benchmark profiles."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import zlib


COMMAND = struct.Struct("<Bhhhf")
STRING_TAG = b"\x60\x0a"


def effect_commands(data, name, matches):
    encoded = name.encode("ascii")
    marker = STRING_TAG + struct.pack("<H", len(encoded)) + encoded
    candidates = []
    offset = 0
    while (offset := data.find(marker, offset)) != -1:
        start = offset + len(marker)
        offset = start
        count = struct.unpack_from("<H", data, start)[0]
        first = start + 2
        end = first + count * COMMAND.size
        if not 0 < count <= 500 or data[end:end + 2] != STRING_TAG:
            continue
        commands = list(COMMAND.iter_unpack(data[first:end]))
        values = [(target, amount) for opcode, target, group, attribute, amount in commands
                  if matches(opcode, target, group, attribute)]
        if values:
            candidates.append(values)
    if len(candidates) != 1:
        raise ValueError(f"expected one matching effect block for {name!r}, found {len(candidates)}")
    return candidates[0]


def uniform_multiplier(commands, targets, name):
    if sorted(target for target, _ in commands) != sorted(targets):
        raise ValueError(f"unexpected {name} targets in {commands}")
    rate = commands[0][1]
    if not 0 < rate < 3 or any(value != rate for _, value in commands):
        raise ValueError(f"unexpected {name} command values {commands}")
    return round(rate, 6)


def read_timing(raw):
    data = zlib.decompress(raw, -15)
    if data[:8] != b"VER 8.9\0":
        raise ValueError(f"unsupported DAT format {data[:8]!r}")
    spanish = effect_commands(data, "Spanish Tech Tree",
                              lambda op, target, group, attr: op == 5 and target in (118, 212)
                              and group == -1 and attr == 13)
    malay = effect_commands(data, "C-Bonus, Age up faster",
                            lambda op, target, group, attr: op == 103 and target in (101, 102, 103)
                            and group == 0 and attr == 2)
    return {
        "dat_sha256": hashlib.sha256(raw).hexdigest(),
        "dat_version": "VER 8.9",
        "spanish": {"construction_rate_mul": uniform_multiplier(spanish, (118, 212), "builder work rate")},
        "malay": {"age_research_time_mul": uniform_multiplier(malay, (101, 102, 103), "age research time")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dat", type=Path, help="base, standard-mode empires2_x2_p1.dat")
    args = parser.parse_args()
    try:
        print(json.dumps(read_timing(args.dat.read_bytes()), indent=2))
    except (OSError, ValueError, struct.error, zlib.error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
