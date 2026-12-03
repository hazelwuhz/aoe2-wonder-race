#!/usr/bin/env python3
"""Run one FFA match and retain its last resource snapshots on timeout."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

PREFIX = "match_progress "


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--interval", type=float, default=15)
    parser.add_argument("ffa_flags", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.timeout <= 0 or args.interval <= 0:
        parser.error("timeout and interval must be positive")
    flags = args.ffa_flags
    if flags and flags[0] == "--":
        flags = flags[1:]
    if "--out" in flags or "--diagnostic-interval" in flags:
        parser.error("use the wrapper's --output or --interval options")
    engine = args.engine.resolve(strict=True)
    command = [str(engine), "ffa", *flags, "--diagnostic-interval", str(args.interval)]
    with engine.open("rb") as executable:
        fingerprint = hashlib.file_digest(executable, "sha256").hexdigest()
    record = {"command": command, "engine_sha256": fingerprint, "wall_limit_s": args.timeout}
    started = time.monotonic()
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=args.timeout)
        stderr = result.stderr
        record["returncode"] = result.returncode
        if result.returncode == 0:
            record["result"] = json.loads(result.stdout)
            record["status"] = "returned"
        else:
            record["status"] = "engine_error"
    except subprocess.TimeoutExpired as exc:
        stderr = (exc.stderr or b"").decode(errors="replace")
        record["status"] = "wall_timeout"
    record["wall_s"] = time.monotonic() - started
    record["progress"] = [
        json.loads(line.removeprefix(PREFIX)) for line in stderr.splitlines(keepends=True)
        if line.startswith(PREFIX) and line.endswith("\n")
    ]
    if record["status"] == "engine_error":
        record["stderr"] = stderr[-2000:]
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(record, output, indent=2)
        output.write("\n")
    print(f"{record['status']} after {record['wall_s']:.2f}s. Saved {len(record['progress'])} snapshots.")
    return 0 if record["status"] == "returned" else 124 if record["status"] == "wall_timeout" else 1


if __name__ == "__main__":
    raise SystemExit(main())
