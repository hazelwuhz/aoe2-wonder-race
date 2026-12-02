#!/usr/bin/env python3
"""Native Windows C++17 build script for aoe2sim.exe, libaoe2live.dll, and aoe2selftest.exe."""

from __future__ import annotations

import concurrent.futures
import glob
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "build_win"
OBJ = OUT / "obj"
DATA_DIR = "C:/Users/hongz/.gemini/antigravity/scratch/aoe2_revised"

ENGINE_SRCS = [
    "src/world.cpp",
    "src/named_maps.cpp",
    "src/engine.cpp",
    "src/engine_ai.cpp",
    "src/policy.cpp",
    "src/policy_grad.cpp",
    "src/rl_chapter.cpp",
    "src/online_ch9.cpp",
    "src/snapshot.cpp",
]
EXTRA_SRCS = [
    "src/main.cpp",
    "src/rl_train.cpp",
    "src/live_api.cpp",
    "src/selftest.cpp",
]


def find_gxx() -> Path:
    local = Path(os.environ.get("LOCALAPPDATA", ""))
    cands = sorted(local.glob("Microsoft/WinGet/Packages/**/g++.exe"), reverse=True)
    for c in cands:
        if "mingw64" in str(c).lower() or "bin" in str(c).lower():
            return c
    if cands:
        return cands[0]
    raise FileNotFoundError("Could not find g++.exe under WinGet Packages")


def compile_one(gxx: Path, env: dict[str, str], rel: str) -> tuple[str, Path, float]:
    src = REPO / rel
    obj = OBJ / (src.stem + ".o")
    if obj.is_file() and obj.stat().st_mtime >= src.stat().st_mtime:
        return rel, obj, 0.0
    t0 = time.perf_counter()
    cmd = [
        str(gxx),
        "-std=c++17",
        "-O2",
        "-ffp-contract=off",
        "-Wall",
        "-Wno-unused-function",
        "-Wno-unused-variable",
        f"-I{REPO / 'src'}",
        f'-DAOE2_REVISED_DIR="{DATA_DIR}"',
        "-pthread",
        "-c",
        str(src),
        "-o",
        str(obj),
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Compile failed for {rel}:\n{proc.stderr}")
    return rel, obj, dt


def link_target(gxx: Path, env: dict[str, str], objs: list[Path], out_path: Path, shared: bool = False) -> float:
    t0 = time.perf_counter()
    cmd = [str(gxx), "-O2", "-pthread"]
    if shared:
        cmd.extend(["-shared", "-Wl,--export-all-symbols"])
    cmd.extend(str(o) for o in objs)
    cmd.extend(["-static", "-static-libgcc", "-static-libstdc++", "-o", str(out_path)])
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Link failed for {out_path.name}:\n{proc.stderr}")
    return time.perf_counter() - t0


def main() -> int:
    gxx = find_gxx()
    env = os.environ.copy()
    env["PATH"] = str(gxx.parent) + os.pathsep + env.get("PATH", "")
    OUT.mkdir(parents=True, exist_ok=True)
    OBJ.mkdir(parents=True, exist_ok=True)
    print(f"Compiler: {gxx}")
    ver = subprocess.run([str(gxx), "--version"], env=env, capture_output=True, text=True).stdout.splitlines()[0]
    print(f"Version:  {ver}")

    t_all = time.perf_counter()
    all_srcs = ENGINE_SRCS + EXTRA_SRCS
    obj_map: dict[str, Path] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(compile_one, gxx, env, s) for s in all_srcs]
        for fut in concurrent.futures.as_completed(futs):
            rel, obj, dt = fut.result()
            obj_map[rel] = obj
            print(f"  compiled {rel:24s} ({dt:.1f}s)")

    eng_objs = [obj_map[s] for s in ENGINE_SRCS]
    t1 = link_target(gxx, env, [obj_map["src/main.cpp"], obj_map["src/rl_train.cpp"]] + eng_objs, OUT / "aoe2sim.exe")
    print(f"  linked   aoe2sim.exe              ({t1:.1f}s)")
    t2 = link_target(gxx, env, [obj_map["src/live_api.cpp"]] + eng_objs, OUT / "libaoe2live.dll", shared=True)
    print(f"  linked   libaoe2live.dll          ({t2:.1f}s)")
    t3 = link_target(gxx, env, [obj_map["src/selftest.cpp"]] + eng_objs, OUT / "aoe2selftest.exe")
    print(f"  linked   aoe2selftest.exe         ({t3:.1f}s)")
    print(f"Total build wall time: {time.perf_counter() - t_all:.1f}s")

    # Quick smoke checks
    sha_res = subprocess.run([str(OUT / "aoe2sim.exe"), "sha-selftest"], capture_output=True, text=True, check=True)
    print("sha-selftest:", sha_res.stdout.strip())
    sv_res = subprocess.run([str(OUT / "aoe2sim.exe"), "startvec"], capture_output=True, text=True, check=True)
    print("startvec len:", len(sv_res.stdout.split()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
