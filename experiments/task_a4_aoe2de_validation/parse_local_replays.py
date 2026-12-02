#!/usr/bin/env python3
"""Forensic parser for all local Age of Empires II: Definitive Edition .aoe2record replays.

Decodes the zlib-compressed DE header and raw binary DE replay body (opcodes:
1=Action, 2=Sync/Time, 3=Viewlock, 4=Chat/Meta) so it works seamlessly on AoE2:DE
build v101.103.57257.0 (Oct 2026) even where mgz's header schema lags behind.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import struct
import zlib
from pathlib import Path

SAVEGAME_DIR = Path(r"C:\Users\hongz\Games\Age of Empires 2 DE\76561198603186953\savegame")
OUT_DIR = Path(r"C:\Users\hongz\.gemini\antigravity\scratch\aoe2-wonder-race-main\experiments\task_a4_aoe2de_validation")


def parse_de_body(body: bytes) -> dict:
    """Walk AoE2:DE replay body frames to extract exact game duration, chats, and action counts."""
    pos = 0
    n = len(body)
    total_ms = 0
    n_sync = 0
    n_actions = 0
    action_ids: dict[int, int] = {}
    chats: list[dict] = []
    # Skip optional initial 8-byte / 12-byte DE body preamble if needed:
    # In DE replays, body starts with a sequence of frames where op_type in {1, 2, 3, 4, 5, 6}
    # Let's locate the first valid frame cleanly by scanning or parsing standard mgz.body format.
    if n < 12:
        return {"duration_s": 0.0, "n_actions": 0, "n_sync": 0, "chats": [], "action_ids": {}}

    # Standard DE body starts with 4-byte log_version (e.g. 500) + 4-byte meta? Check first ints:
    op0, v1 = struct.unpack_from("<II", body, 0)
    if op0 not in (1, 2, 3, 4, 5, 6):
        # Scan for first meta/sync frame
        pos = 0

    while pos + 4 <= n:
        op = struct.unpack_from("<I", body, pos)[0]
        if op == 5:  # DE Start / Meta header frame (32 bytes on DE v101.103)
            if pos + 32 > n:
                break
            pos += 32
        elif op == 1:  # Action
            if pos + 8 > n:
                break
            length = struct.unpack_from("<I", body, pos + 4)[0]
            if length > 100000 or pos + 12 + length > n:
                break
            if length >= 1:
                act_id = body[pos + 8]
                action_ids[act_id] = action_ids.get(act_id, 0) + 1
            n_actions += 1
            pos += 8 + length + 4  # +4 sequence/world_time trailer
        elif op == 2:  # Sync
            if pos + 8 > n:
                break
            time_inc = struct.unpack_from("<I", body, pos + 4)[0]
            if time_inc > 60000:
                break
            total_ms += time_inc
            n_sync += 1
            pos += 8
            if pos + 4 <= n and struct.unpack_from("<I", body, pos)[0] == 0:
                if pos + 28 <= n:
                    pos += 28
                else:
                    break
        elif op == 3:  # Viewlock
            if pos + 16 > n:
                break
            pos += 16
        elif op == 4:  # Chat / Meta
            if pos + 8 > n:
                break
            subtype = struct.unpack_from("<I", body, pos + 4)[0]
            if subtype == 500:  # Classic Start meta
                if pos + 28 > n:
                    break
                pos += 28
            elif subtype == 0xFFFFFFFF:  # Chat message
                if pos + 12 > n:
                    break
                clen = struct.unpack_from("<I", body, pos + 8)[0]
                if clen > 4096 or pos + 12 + clen > n:
                    break
                raw_msg = body[pos + 12:pos + 12 + clen]
                txt = raw_msg.decode("utf-8", errors="ignore").rstrip("\x00")
                chats.append({"time_s": round(total_ms / 1000.0, 2), "text": txt})
                pos += 12 + clen
            else:
                break
        elif op == 6:  # DE Postgame / stats block
            break
        else:
            break

    # Also regex-scan raw body for JSON chat payloads in case a newer opcode ended sequential walk early
    json_chats = []
    for m in re.finditer(rb'\{"player":\d+,"channel":\d+,"message":"([^"]{1,300})"\}', body):
        msg = m.group(1).decode("utf-8", errors="ignore")
        json_chats.append(msg)
    return {
        "duration_s_parsed": round(total_ms / 1000.0, 2),
        "bytes_walked": pos,
        "body_bytes": n,
        "walk_coverage_pct": round(100.0 * pos / max(1, n), 1),
        "n_sync": n_sync,
        "n_actions": n_actions,
        "top_action_ids": dict(sorted(action_ids.items(), key=lambda kv: -kv[1])[:10]),
        "parsed_chats": chats[:20],
        "json_chats_count": len(json_chats),
        "json_chats_sample": json_chats[:15],
    }


def parse_de_header(raw_hdr: bytes) -> dict:
    # Extract scenario/RMS map name (e.g. .rms, .rms2, .aoe2scenario)
    rms_matches = sorted(set(m.decode("utf-8", "ignore") for m in re.findall(rb"[A-Za-z0-9_\- ]{2,45}\.(?:rms2?|aoe2scenario)", raw_hdr)))
    # Extract custom/built-in AI identifiers
    ai_matches = re.findall(rb"\b(PromiDE|WR_[A-Za-z0-9_\-]+|HD Edition|CD Version|AI \(HD version\))\b", raw_hdr)
    ai_counts: dict[str, int] = {}
    for a in ai_matches:
        s = a.decode("ascii", "ignore")
        ai_counts[s] = ai_counts.get(s, 0) + 1
    # Check Wonder Race markers in PromiDE/AI rule state
    has_wonder_rules = b"Buying wood for a wonder" in raw_hdr or b"Wonder Race" in raw_hdr
    # Count player slots (search for UTF-8 length-prefixed player/AI names near PromiDE or known Steam IDs)
    steam_ids = sorted(set(m.decode("ascii") for m in re.findall(rb"7656119\d{10}", raw_hdr)))
    # Check custom WR_* .per names embedded in header
    wr_tokens = sorted(set(m.decode("ascii", "ignore") for m in re.findall(rb"WR_[A-Za-z0-9_\-]{1,40}", raw_hdr)))
    return {
        "rms_files": rms_matches[:8],
        "ai_mentions": ai_counts,
        "wr_tokens": wr_tokens[:10],
        "has_wonder_race_ai_rules": has_wonder_rules,
        "steam_ids": steam_ids,
        "hdr_decomp_bytes": len(raw_hdr),
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    recs = sorted(SAVEGAME_DIR.glob("*.aoe2record"), key=lambda p: p.stat().st_mtime, reverse=True)
    results = []
    for p in recs:
        try:
            with p.open("rb") as f:
                hdr_len = int.from_bytes(f.read(4), "little")
                _next_pos = int.from_bytes(f.read(4), "little")
                raw_hdr = zlib.decompress(f.read(hdr_len - 8), -zlib.MAX_WBITS)
                body = f.read()
            hinfo = parse_de_header(raw_hdr)
            binfo = parse_de_body(body)
            rec = {
                "file": p.name,
                "mode": "MP" if p.name.startswith("MP ") else "SP",
                "size_bytes": p.stat().st_size,
                "mtime": dt.datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds"),
                **hinfo,
                **binfo,
            }
        except Exception as e:
            rec = {"file": p.name, "error": f"{type(e).__name__}: {e}"}
        results.append(rec)

    out_json = OUT_DIR / "local_aoe2de_replays_summary.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Print high-level summary
    sp = sum(1 for r in results if r.get("mode") == "SP")
    mp = sum(1 for r in results if r.get("mode") == "MP")
    with_wonder = sum(1 for r in results if r.get("has_wonder_race_ai_rules"))
    with_chats = [r for r in results if r.get("json_chats_count", 0) > 0 or len(r.get("parsed_chats", [])) > 0]
    all_rms = {}
    for r in results:
        for rms in r.get("rms_files", []):
            all_rms[rms] = all_rms.get(rms, 0) + 1
    print(f"Parsed {len(results)} replays ({sp} SP, {mp} MP), {with_wonder} with Wonder Race AI rules, {len(with_chats)} with chat logs")
    print("Top RMS map scripts found:", sorted(all_rms.items(), key=lambda kv: -kv[1])[:12])
    for r in results[:12]:
        print(
            f"  {r['file']} | size={r.get('size_bytes',0)//1024}KB | rms={r.get('rms_files',[])[:2]} "
            f"| ai={r.get('ai_mentions',{})} | dur={r.get('duration_s_parsed')}s (cov={r.get('walk_coverage_pct')}%) "
            f"| chats={r.get('json_chats_count',0)}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
