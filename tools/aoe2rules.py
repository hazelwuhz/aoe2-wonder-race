#!/usr/bin/env python3
"""Ruleset catalogs for the simulator and for Age of Empires II: DE (#182).

A catalog is one JSON file in the format aoe2rules_v1. It lists units, buildings and
technologies under stable keys, with the same field names whatever the source, and it
names every standard field the source does not give in an explicit "unknown" list.

    catalog   mechanics.json from the aoe2_revised package -> catalog of the rules the engine uses
    import    a data.json from SiegeEngineers/aoe2techtree (one per DE patch) -> catalog keyed by DE id
    subset    keep only some entries of a catalog (the bundled regression dataset is made this way)
    diff      readable differences between two catalogs, for example two DE patches
    matrix    which DE units and technologies the engine implements, and where its numbers differ
    hash      print a catalog's ruleset hash

The ruleset hash is the SHA-256 of the catalog's entries in canonical JSON. It ignores
where and when the catalog was made, so two catalogs with the same rules have the same
hash. A mechanics catalog also records the SHA-256 of the mechanics.json file it was
made from; the command log (aoe2cmd_v1) records the same file hash as mechanics_sha256,
which ties every logged match to its catalog.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

SCHEMA = "aoe2rules_v1"

# Standard fields per kind. A source that does not give a field lists it under "unknown".
UNIT_FIELDS = [
    "hp", "cost", "train_time", "population", "producer", "speed", "los", "range", "min_range",
    "reload", "attack_delay", "frame_delay", "accuracy", "blast_width", "projectile",
    "attack", "attacks_by_class", "armor_melee", "armor_pierce", "armor_by_class", "garrison",
]
BUILDING_FIELDS = [
    "hp", "cost", "build_time", "population", "footprint", "los", "range", "reload", "attack",
    "attacks_by_class", "armor_melee", "armor_pierce", "armor_by_class", "garrison", "age",
    "prerequisites",
]
TECH_FIELDS = ["cost", "research_time", "producer", "age", "prerequisites", "effects", "repeatable"]
FIELDS = {"unit": UNIT_FIELDS, "building": BUILDING_FIELDS, "tech": TECH_FIELDS}
KINDS = ("unit", "building", "tech")


# ---------------------------------------------------------------- helpers

def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def ruleset_hash(cat: dict) -> str:
    return hashlib.sha256(canonical({"schema": cat["schema"], "entries": cat["entries"]}).encode()).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def num(v):
    """Ints stay ints; floats that are whole become ints, so 25 and 25.0 compare and hash alike."""
    if isinstance(v, bool):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def cost(d) -> dict:
    out = {}
    for k, v in (d or {}).items():
        v = num(v)
        if v:
            out[k.lower()] = v
    return dict(sorted(out.items()))


def by_class(rows) -> dict:
    out = {}
    for r in rows or []:
        out[str(r["Class"])] = num(r["Amount"])
    return dict(sorted(out.items(), key=lambda kv: int(kv[0])))


def finish(entry: dict) -> dict:
    """Drop empty fields, list the standard fields that are missing, sort keys."""
    kind = entry["kind"]
    fields = {k: v for k, v in entry.get("fields", {}).items() if v is not None}
    entry["fields"] = dict(sorted(fields.items()))
    entry["unknown"] = [f for f in FIELDS[kind] if f not in fields]
    return dict(sorted(entry.items()))


def make_catalog(source: dict, entries: dict) -> dict:
    cat = {"schema": SCHEMA, "source": source, "entries": dict(sorted(entries.items(), key=lambda kv: sort_key(kv[0])))}
    cat["ruleset_sha256"] = ruleset_hash(cat)
    return cat


def load(path) -> dict:
    with open(path) as f:
        cat = json.load(f)
    if cat.get("schema") != SCHEMA:
        raise SystemExit(f"{path}: not an {SCHEMA} catalog")
    return cat


def write(cat: dict, path) -> None:
    text = json.dumps(cat, indent=1, sort_keys=False) + "\n"
    if path in (None, "-"):
        sys.stdout.write(text)
    else:
        Path(path).write_text(text)


# ---------------------------------------------------------------- mechanics.json

def dark(v):
    """mechanics.json gives some scout values per age; the catalog keeps the Dark Age value
    and records the others under the field name with an _by_age suffix."""
    return v["dark"] if isinstance(v, dict) and "dark" in v else v


def label_of(section) -> str:
    """Short provenance class of a mechanics.json section: game data (read from the
    installed game's data file), sourced (a cited page or post), assumed or measured.
    The full note stays in mechanics.json, which the catalog names by hash."""
    text = section.get("_label", "") if isinstance(section, dict) else ""
    low = text.lower()
    if not text:
        return ""
    if ".dat" in low or "installed game data" in low:
        return "game data"
    for word in ("assumed", "measured"):
        if low.startswith(word):
            return word
    return "sourced"


def mech_unit(key: str, sec: dict, label: str, de_id) -> dict:
    f = {
        "hp": num(sec.get("hp")),
        "cost": cost(sec.get("cost")) if "cost" in sec else None,
        "train_time": num(sec.get("train_time")),
        "population": num(sec.get("population")),
        "speed": num(dark(sec.get("speed", sec.get("speed_walk")))),
        "los": num(dark(sec.get("los"))),
        "reload": num(sec.get("reload")) if sec.get("reload") else None,
        "attack": num(dark(sec.get("attack"))),
        "armor_melee": num(sec.get("armor_melee")),
        "armor_pierce": num(sec.get("armor_pierce")),
        "garrison": num(sec.get("garrison_capacity")),
    }
    for name in ("speed", "los", "attack"):
        if isinstance(sec.get(name), dict):
            f[name + "_by_age"] = {k: num(v) for k, v in sec[name].items()}
    return finish({"kind": "unit", "name": key, "de_id": de_id, "label": label, "fields": f})


def mech_building(key: str, sec: dict, label: str, de_id, tc: dict | None) -> dict:
    f = {
        "hp": num(sec.get("hp")),
        "cost": cost(sec.get("cost")),
        "build_time": num(sec.get("build_time")),
        "population": num(sec.get("population")),
        "footprint": sec.get("footprint"),
        "los": num(sec.get("los")),
        "age": sec.get("age", "dark"),
        "prerequisites": sec.get("requires"),
    }
    if tc is not None:  # the Town Center's attack lives in its own section
        f.update({"range": num(tc.get("range")), "reload": num(tc.get("reload")),
                  "attack": num(tc.get("arrow_attack")), "garrison": num(tc.get("garrison_capacity"))})
    return finish({"kind": "building", "name": key, "de_id": de_id, "label": label, "fields": f})


def mech_tech(key: str, sec: dict, label: str, de_id) -> dict:
    prereq = list(sec.get("requires", []))
    if sec.get("requires_age"):
        prereq.append(sec["requires_age"] + "_age")
    effects = {k: num(v) for k, v in sec.items()
               if ("_bonus" in k or "_multiplier" in k) and not k.startswith("_")}
    f = {
        "cost": cost(sec.get("cost")),
        "research_time": num(sec.get("time")),
        "producer": sec.get("building"),
        "prerequisites": prereq or None,
        "effects": effects or None,
    }
    return finish({"kind": "tech", "name": key, "de_id": de_id, "label": label, "fields": f})


def catalog_from_mechanics(path: Path, ids: dict) -> dict:
    mech = json.loads(path.read_text())
    entries = {}
    units = {k: mech[k] for k in ("villager", "scout", "monk", "wolf") if k in mech}
    units.update({k: v for k, v in mech.get("extensions", {}).items() if isinstance(v, dict) and "hp" in v})
    for key, sec in units.items():
        entries[f"unit:{key}"] = mech_unit(key, sec, label_of(sec) or label_of(mech.get(key, {})),
                                           ids.get("unit", {}).get(key))
    blabel = label_of(mech["buildings"])
    for key, sec in mech["buildings"].items():
        if key.startswith("_") or not isinstance(sec, dict):
            continue
        entries[f"building:{key}"] = mech_building(key, sec, blabel, ids.get("building", {}).get(key),
                                                   mech.get("tc") if key == "town_center" else None)
    rlabel = label_of(mech["research"])
    for key, sec in mech["research"].items():
        if key.startswith("_") or not isinstance(sec, dict):
            continue
        entries[f"tech:{key}"] = mech_tech(key, sec, label_of(sec) or rlabel, ids.get("tech", {}).get(key))
    source = {
        "kind": "mechanics",
        "file": path.name,
        "file_sha256": file_sha256(path),
        "note": "Rules the simulator uses. 'label' classes each mechanics.json section as game data, "
                "sourced, assumed or measured; the full notes are in the file this hash names. "
                "'unknown' lists standard fields the file does not record.",
    }
    return make_catalog(source, entries)


# ---------------------------------------------------------------- aoe2techtree data.json

def tt_unit(v: dict) -> dict:
    f = {
        "hp": num(v.get("HP")),
        "cost": cost(v.get("Cost")),
        "train_time": num(v.get("TrainTime")),
        "speed": num(v.get("Speed")),
        "los": num(v.get("LineOfSight")),
        "range": num(v.get("Range")),
        "min_range": num(v.get("MinRange")),
        "reload": num(v.get("ReloadTime")),
        "attack_delay": num(v.get("AttackDelaySeconds")),
        "frame_delay": num(v.get("FrameDelay")),
        "accuracy": num(v.get("AccuracyPercent")),
        "blast_width": num(v.get("BlastWidth")),
        "attack": num(v.get("Attack")),
        "attacks_by_class": by_class(v.get("Attacks")),
        "armor_melee": num(v.get("MeleeArmor")),
        "armor_pierce": num(v.get("PierceArmor")),
        "armor_by_class": by_class(v.get("Armours")),
        "garrison": num(v.get("GarrisonCapacity")),
    }
    return f


def tt_building(v: dict) -> dict:
    return {
        "hp": num(v.get("HP")),
        "cost": cost(v.get("Cost")),
        "build_time": num(v.get("TrainTime")),
        "los": num(v.get("LineOfSight")),
        "range": num(v.get("Range")),
        "reload": num(v.get("ReloadTime")),
        "attack": num(v.get("Attack")),
        "attacks_by_class": by_class(v.get("Attacks")),
        "armor_melee": num(v.get("MeleeArmor")),
        "armor_pierce": num(v.get("PierceArmor")),
        "armor_by_class": by_class(v.get("Armours")),
        "garrison": num(v.get("GarrisonCapacity")),
    }


def tt_tech(v: dict) -> dict:
    return {
        "cost": cost(v.get("Cost")),
        "research_time": num(v.get("ResearchTime")),
        "repeatable": True if v.get("Repeatable") else None,
    }


# aoe2techtree's strings.json keys a unit or building name at LanguageNameId + 9000 and a
# technology name at LanguageNameId + 10000; a few names sit at the id itself.
NAME_OFFSET = {"unit": 9000, "building": 9000, "tech": 10000}


def english_name(strings: dict, kind: str, v: dict) -> str:
    lid = v.get("LanguageNameId")
    if lid is not None:
        for key in (lid + NAME_OFFSET[kind], lid):
            if strings.get(str(key)):
                return " ".join(strings[str(key)].replace("<br>", " ").split())
    return v.get("internal_name", "")


def catalog_from_techtree(path: Path, origin: str, patch: str, commit: str, strings_path: Path | None = None) -> dict:
    doc = json.loads(path.read_text())
    data = doc["data"]
    strings = json.loads(strings_path.read_text()) if strings_path else {}
    entries = {}
    for section, kind, conv in (("Unit", "unit", tt_unit), ("Building", "building", tt_building),
                                ("Tech", "tech", tt_tech)):
        for sid, v in data[section].items():
            entries[f"{kind}:{int(sid)}"] = finish({"kind": kind, "de_id": int(sid),
                                                    "name": english_name(strings, kind, v),
                                                    "internal_name": v.get("internal_name", ""),
                                                    "fields": conv(v)})
    source = {
        "kind": "aoe2techtree",
        "file": path.name,
        "file_sha256": file_sha256(path),
        "strings_sha256": file_sha256(strings_path) if strings_path else None,
        "origin": origin,
        "commit": commit,
        "de_patch": patch,
        "license": "MIT (c) 2018 HSZemi, aoe2techtree; game data (c) Microsoft Corporation",
        "note": "Values are the generic (no civilization) data. Producers, prerequisites, "
                "research effects and projectile attributes are not in this file.",
    }
    return make_catalog(source, entries)


# ---------------------------------------------------------------- subset, diff, matrix

def subset(cat: dict, keys: list[str]) -> dict:
    missing = [k for k in keys if k not in cat["entries"]]
    if missing:
        raise SystemExit("not in catalog: " + ", ".join(missing))
    source = dict(cat["source"])
    source["subset_of"] = cat["ruleset_sha256"]
    return make_catalog(source, {k: cat["entries"][k] for k in keys})


def fmt(v) -> str:
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {fmt(x)}" for k, x in v.items()) + "}"
    if isinstance(v, list):
        return "[" + ", ".join(fmt(x) for x in v) + "]"
    return json.dumps(v) if isinstance(v, str) else str(v)


def field_changes(a: dict, b: dict) -> list[str]:
    out = []
    for f in sorted(set(a) | set(b)):
        if f not in a:
            out.append(f"{f}: added {fmt(b[f])}")
        elif f not in b:
            out.append(f"{f}: removed (was {fmt(a[f])})")
        elif a[f] != b[f]:
            if isinstance(a[f], dict) and isinstance(b[f], dict):
                parts = []
                prefix = "class " if f.endswith("_by_class") else ""
                for k in sorted(set(a[f]) | set(b[f]), key=lambda s: (len(s), s)):
                    x, y = a[f].get(k), b[f].get(k)
                    if x != y:
                        parts.append(f"{prefix}{k} {fmt(x) if x is not None else '-'} -> {fmt(y) if y is not None else '-'}")
                out.append(f"{f}: " + ", ".join(parts))
            else:
                out.append(f"{f}: {fmt(a[f])} -> {fmt(b[f])}")
    return out


def describe(cat: dict) -> str:
    s = cat["source"]
    tag = s.get("de_patch") or s.get("file")
    return f"{tag} ({cat['ruleset_sha256'][:12]})"


def diff(a: dict, b: dict) -> str:
    ea, eb = a["entries"], b["entries"]
    lines = [f"# Ruleset diff: {describe(a)} -> {describe(b)}", ""]
    if a["ruleset_sha256"] == b["ruleset_sha256"]:
        lines.append("The rules are identical.")
        return "\n".join(lines) + "\n"
    for kind in KINDS:
        ka = {k for k, e in ea.items() if e["kind"] == kind}
        kb = {k for k, e in eb.items() if e["kind"] == kind}
        added, removed = sorted(kb - ka, key=sort_key), sorted(ka - kb, key=sort_key)
        changed = sorted((k for k in ka & kb if ea[k]["fields"] != eb[k]["fields"]), key=sort_key)
        if not (added or removed or changed):
            continue
        lines.append(f"## {kind.capitalize()}s: {len(changed)} changed, {len(added)} added, {len(removed)} removed")
        lines.append("")
        for k in changed:
            lines.append(f"- {title(eb[k], k)}: " + "; ".join(field_changes(ea[k]["fields"], eb[k]["fields"])))
        for k in added:
            lines.append(f"- {title(eb[k], k)}: added")
        for k in removed:
            lines.append(f"- {title(ea[k], k)}: removed")
        lines.append("")
    return "\n".join(lines)


def sort_key(k: str):
    kind, _, rest = k.partition(":")
    return (kind, int(rest) if rest.isdigit() else 1 << 30, rest)


def title(e: dict, key: str) -> str:
    if e.get("de_id") is not None and e.get("name"):
        return f"{e['name']} ({e['de_id']})"
    return e.get("name") or key


# Fields compared between the engine and DE. mechanics.json speeds, distances and times
# use the same units as the DE data (tiles, tiles per second, seconds).
COMPARED = {
    "unit": ["hp", "cost", "train_time", "speed", "los", "reload", "attack", "armor_melee", "armor_pierce"],
    "building": ["hp", "cost", "build_time", "los", "range", "reload", "attack", "garrison"],
    "tech": ["cost", "research_time"],
}


def matrix(mech: dict, ref: dict, wanted: dict) -> str:
    """wanted: {"unit": {de_id: name}, ...} DE entries the reference cases need."""
    rows = {k: [] for k in KINDS}
    covered = set()
    differs_total = same_total = 0
    for key, e in mech["entries"].items():
        kind = e["kind"]
        did = e.get("de_id")
        if did is None:
            rows[kind].append((e["name"], "-", "engine only", "", ""))
            continue
        covered.add(f"{kind}:{did}")
        r = ref["entries"].get(f"{kind}:{did}")
        if r is None:
            rows[kind].append((e["name"], str(did), "not in reference", "", ""))
            continue
        same, diffs = [], []
        for f in COMPARED[kind]:
            ours, theirs = e["fields"].get(f), r["fields"].get(f)
            if ours is None or theirs is None:
                continue
            if f == "cost":
                theirs = {k: v for k, v in theirs.items() if v}
            if ours == theirs:
                same.append(f)
            else:
                diffs.append(f"{f} {fmt(ours)} vs {fmt(theirs)}")
        same_total += len(same)
        differs_total += len(diffs)
        status = "same" if not diffs else f"{len(diffs)} differ"
        rows[kind].append((e["name"], str(did), status, ", ".join(same), "; ".join(diffs)))
    lines = [
        f"# Supported units and technologies: engine {describe(mech)} vs DE {describe(ref)}",
        "",
        f"{same_total} compared values match and {differs_total} differ. "
        "Differences are listed as engine value vs DE value. Values are generic DE data "
        "with no civilization bonus; the engine applies its civilization table separately.",
        "",
    ]
    for kind in KINDS:
        lines += [f"## {kind.capitalize()}s in the engine", "",
                  "| Engine name | DE id | Status | Same | Differs (engine vs DE) |", "|---|---|---|---|---|"]
        lines += [f"| {a} | {b} | {c} | {d} | {f} |" for a, b, c, d, f in rows[kind]]
        lines.append("")
    missing = []
    for kind in KINDS:
        for did, name in wanted.get(kind, {}).items():
            if f"{kind}:{did}" not in covered:
                r = ref["entries"].get(f"{kind}:{did}")
                missing.append(f"| {kind} | {name} | {did} | {'yes' if r else 'no'} |")
    if missing:
        lines += ["## Needed by the reference cases but not in the engine", "",
                  "| Kind | Name | DE id | In reference |", "|---|---|---|---|"] + missing + [""]
    return "\n".join(lines)


# ---------------------------------------------------------------- CLI

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("catalog", help="catalog of mechanics.json")
    c.add_argument("mechanics", type=Path)
    c.add_argument("--ids", type=Path, help="JSON mapping of engine names to DE ids")
    c.add_argument("-o", "--out")

    i = sub.add_parser("import", help="catalog of an aoe2techtree data.json")
    i.add_argument("data", type=Path)
    i.add_argument("--patch", required=True, help="DE patch the file describes, e.g. 188329")
    i.add_argument("--commit", default="", help="aoe2techtree commit the file came from")
    i.add_argument("--strings", type=Path, help="aoe2techtree data/locales/en/strings.json for English names")
    i.add_argument("--origin", default="https://github.com/SiegeEngineers/aoe2techtree/blob/<commit>/data/data.json")
    i.add_argument("-o", "--out")

    s = sub.add_parser("subset", help="keep only some entries")
    s.add_argument("catalog")
    s.add_argument("--keys", type=Path, help="JSON list of entry keys, or a mapping like --ids gives")
    s.add_argument("--ids", type=Path, help="keep the DE ids named in this mapping (values) and in 'wanted'")
    s.add_argument("-o", "--out")

    d = sub.add_parser("diff", help="readable differences between two catalogs")
    d.add_argument("old")
    d.add_argument("new")

    m = sub.add_parser("matrix", help="engine coverage of DE units and technologies")
    m.add_argument("mechanics_catalog")
    m.add_argument("reference_catalog")
    m.add_argument("--ids", type=Path, help="mapping whose 'wanted' lists the DE entries reference cases need")

    h = sub.add_parser("hash", help="print a catalog's ruleset hash (recomputed)")
    h.add_argument("catalog")

    a = p.parse_args(argv)
    if a.cmd == "catalog":
        ids = json.loads(a.ids.read_text()) if a.ids else {}
        write(catalog_from_mechanics(a.mechanics, ids), a.out)
    elif a.cmd == "import":
        origin = a.origin.replace("<commit>", a.commit or "master")
        write(catalog_from_techtree(a.data, origin, a.patch, a.commit, a.strings), a.out)
    elif a.cmd == "subset":
        cat = load(a.catalog)
        keys = []
        if a.keys:
            keys += json.loads(a.keys.read_text())
        if a.ids:
            ids = json.loads(a.ids.read_text())
            for kind in KINDS:
                for did in list(ids.get(kind, {}).values()) + [int(x) for x in ids.get("wanted", {}).get(kind, {})]:
                    k = f"{kind}:{did}"
                    if k in cat["entries"] and k not in keys:
                        keys.append(k)
        write(subset(cat, sorted(keys, key=sort_key)), a.out)
    elif a.cmd == "diff":
        sys.stdout.write(diff(load(a.old), load(a.new)))
    elif a.cmd == "matrix":
        ids = json.loads(a.ids.read_text()) if a.ids else {}
        wanted = {k: {int(x): n for x, n in v.items()} for k, v in ids.get("wanted", {}).items()}
        sys.stdout.write(matrix(load(a.mechanics_catalog), load(a.reference_catalog), wanted))
    elif a.cmd == "hash":
        cat = load(a.catalog)
        got = ruleset_hash(cat)
        print(got)
        if cat.get("ruleset_sha256") not in (None, got):
            print(f"stored hash {cat['ruleset_sha256']} does not match", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
