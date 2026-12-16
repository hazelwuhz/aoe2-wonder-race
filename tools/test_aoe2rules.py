#!/usr/bin/env python3
"""Tests for tools/aoe2rules.py and the bundled ruleset files in experiments/ruleset."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import aoe2rules as R  # noqa: E402

BUNDLE = HERE.parent / "experiments" / "ruleset"

MECH = {
    "_status": "test",
    "villager": {"_label": "sourced: test page", "speed": 0.8, "train_time": 25.0, "cost": {"food": 50},
                 "hp": 25, "attack": 3, "reload": 2.0, "armor_melee": 0, "armor_pierce": 0, "los": 4},
    "scout": {"_label": "sourced: test", "hp": 45, "attack": {"dark": 3, "feudal": 5}, "reload": 2.0,
              "armor_melee": 0, "armor_pierce": 2, "speed": {"dark": 1.2, "feudal": 1.55}, "los": 4},
    "tc": {"range": 6.0, "reload": 2.0, "arrow_attack": 5, "garrison_capacity": 15},
    "buildings": {"_label": "sourced: table",
                  "town_center": {"footprint": [4, 4], "build_time": 150, "cost": {"wood": 275, "stone": 100},
                                  "population": 5, "hp": 2400, "los": 8},
                  "house": {"footprint": [2, 2], "build_time": 25, "cost": {"wood": 25}, "population": 5,
                            "hp": 550, "los": 2}},
    "research": {"_label": "sourced: guide",
                 "loom": {"time": 25, "cost": {"gold": 50}, "building": "town_center", "hp_bonus": 15},
                 "wheelbarrow": {"time": 75, "cost": {"food": 175, "wood": 50}, "requires_age": "feudal",
                                 "building": "town_center", "carry_multiplier": 1.25,
                                 "carry_multiplier_dat": 1.2695, "_carry_multiplier_dat": "note"}},
    "extensions": {"trade_cart": {"_label": "From empires2_x2_p1.dat unit 128", "hp": 70, "speed": 1.25,
                                  "cost": {"wood": 100, "gold": 50}, "train_time": 51},
                   "market_trade": {"lot": 100}},
}
IDS = {"unit": {"villager": 83, "scout": 448, "trade_cart": 128},
       "building": {"town_center": 109, "house": 70}, "tech": {"loom": 22, "wheelbarrow": 213},
       "wanted": {"unit": {"38": "Knight"}, "tech": {"67": "Forging"}}}


def tt_unit(uid, name, lang, **kw):
    v = {"ID": uid, "internal_name": name, "LanguageNameId": lang, "HP": 25, "Cost": {"Food": 50},
         "TrainTime": 25, "Speed": 0.8, "LineOfSight": 4, "Range": 0, "MinRange": 0, "ReloadTime": 2,
         "AttackDelaySeconds": 0, "FrameDelay": 0, "AccuracyPercent": 100, "BlastWidth": 0, "Attack": 3,
         "Attacks": [{"Amount": 3, "Class": 4}], "MeleeArmor": 0, "PierceArmor": 0,
         "Armours": [{"Amount": 0, "Class": 4}, {"Amount": 0, "Class": 3}], "GarrisonCapacity": 0}
    v.update(kw)
    return v


def techtree(knight_hp=100):
    return {"data": {
        "Unit": {"83": tt_unit(83, "VMBAS", 5121),
                 "448": tt_unit(448, "SCOUT", 5326, HP=45, Speed=1.2, PierceArmor=2, Cost={"Food": 80}),
                 "128": tt_unit(128, "TCART", 5245, HP=70, Speed=1.25, Cost={"Wood": 100, "Gold": 50},
                                TrainTime=51),
                 "38": tt_unit(38, "KNGHT", 5068, HP=knight_hp, Cost={"Food": 60, "Gold": 75})},
        "Building": {"109": {"ID": 109, "internal_name": "RTWC", "LanguageNameId": 5164, "HP": 2400,
                             "Cost": {"Wood": 275, "Stone": 100}, "TrainTime": 100, "LineOfSight": 8,
                             "Range": 6, "ReloadTime": 2, "Attack": 5, "GarrisonCapacity": 15},
                     "70": {"ID": 70, "internal_name": "HOUS", "LanguageNameId": 5344, "HP": 550,
                            "Cost": {"Wood": 25}, "TrainTime": 25, "LineOfSight": 2}},
        "Tech": {"22": {"ID": 22, "internal_name": "Loom", "LanguageNameId": 7022, "Cost": {"Gold": 50},
                        "ResearchTime": 25},
                 "213": {"ID": 213, "internal_name": "Wheel Barrow", "LanguageNameId": 7213,
                         "Cost": {"Food": 175, "Wood": 50}, "ResearchTime": 75},
                 "67": {"ID": 67, "internal_name": "Forging", "LanguageNameId": 7067, "Cost": {"Food": 150},
                        "ResearchTime": 50}}}}


STRINGS = {"14121": "Villager", "14068": "Knight", "5164": "Town Center", "17022": "Loom",
           "14326": "Scout<br>\nCavalry"}


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def put(self, name, obj, indent=None):
        p = self.dir / name
        p.write_text(json.dumps(obj, indent=indent))
        return p

    def mech_catalog(self, mech=MECH, indent=None):
        return R.catalog_from_mechanics(self.put("mechanics.json", mech, indent), IDS)

    def de_catalog(self, patch="1", **kw):
        return R.catalog_from_techtree(self.put(f"data_{patch}.json", techtree(**kw)), "origin", patch, "c0ffee",
                                       self.put("strings.json", STRINGS))


class CatalogTests(Base):
    def test_mechanics_entries_fields_and_unknowns(self):
        cat = self.mech_catalog()
        e = cat["entries"]
        self.assertEqual(set(e), {"unit:villager", "unit:scout", "unit:trade_cart", "building:town_center",
                                  "building:house", "tech:loom", "tech:wheelbarrow"})
        v = e["unit:villager"]
        self.assertEqual(v["de_id"], 83)
        self.assertEqual(v["fields"]["train_time"], 25)  # 25.0 is stored as 25
        self.assertIsInstance(v["fields"]["train_time"], int)
        self.assertIn("producer", v["unknown"])
        self.assertIn("attacks_by_class", v["unknown"])
        self.assertNotIn("hp", v["unknown"])
        s = e["unit:scout"]["fields"]
        self.assertEqual((s["attack"], s["speed"]), (3, 1.2))  # Dark Age value, other ages kept beside it
        self.assertEqual(s["attack_by_age"]["feudal"], 5)
        tc = e["building:town_center"]["fields"]
        self.assertEqual((tc["range"], tc["attack"], tc["garrison"]), (6, 5, 15))
        wb = e["tech:wheelbarrow"]["fields"]
        self.assertEqual(wb["prerequisites"], ["feudal_age"])
        self.assertEqual(wb["effects"], {"carry_multiplier": 1.25, "carry_multiplier_dat": 1.2695})
        self.assertEqual(e["unit:trade_cart"]["label"], "game data")
        self.assertEqual(v["label"], "sourced")
        self.assertEqual(cat["source"]["file_sha256"], R.file_sha256(self.dir / "mechanics.json"))

    def test_hash_ignores_formatting_but_not_values(self):
        a = self.mech_catalog(indent=None)
        b = self.mech_catalog(indent=3)
        self.assertNotEqual(a["source"]["file_sha256"], b["source"]["file_sha256"])
        self.assertEqual(a["ruleset_sha256"], b["ruleset_sha256"])
        changed = json.loads(json.dumps(MECH))
        changed["villager"]["hp"] = 26
        self.assertNotEqual(a["ruleset_sha256"], self.mech_catalog(changed)["ruleset_sha256"])
        self.assertEqual(R.ruleset_hash(a), a["ruleset_sha256"])

    def test_techtree_import(self):
        cat = self.de_catalog()
        k = cat["entries"]["unit:38"]
        self.assertEqual((k["name"], k["internal_name"], k["de_id"]), ("Knight", "KNGHT", 38))
        self.assertEqual(cat["entries"]["unit:448"]["name"], "Scout Cavalry")  # markup removed
        self.assertEqual(cat["entries"]["building:109"]["name"], "Town Center")  # name at the id itself
        self.assertEqual(cat["entries"]["tech:213"]["name"], "Wheel Barrow")  # no string: internal name
        self.assertEqual(k["fields"]["cost"], {"food": 60, "gold": 75})
        self.assertEqual(k["fields"]["attacks_by_class"], {"4": 3})
        self.assertEqual(k["fields"]["armor_by_class"], {"3": 0, "4": 0})
        self.assertEqual(k["unknown"], ["population", "producer", "projectile"])
        self.assertEqual(cat["entries"]["tech:22"]["unknown"], ["producer", "age", "prerequisites", "effects",
                                                                "repeatable"])
        self.assertEqual(cat["source"]["de_patch"], "1")
        self.assertIn("MIT", cat["source"]["license"])

    def test_subset(self):
        cat = self.de_catalog()
        sub = R.subset(cat, ["unit:38", "tech:22"])
        self.assertEqual(list(sub["entries"]), ["tech:22", "unit:38"])  # sorted by kind, then id
        self.assertEqual(sub["source"]["subset_of"], cat["ruleset_sha256"])
        self.assertEqual(sub["entries"]["unit:38"], cat["entries"]["unit:38"])
        with self.assertRaises(SystemExit):
            R.subset(cat, ["unit:999"])


class DiffMatrixTests(Base):
    def test_diff(self):
        a = self.de_catalog("1")
        b = self.de_catalog("2", knight_hp=110)
        del b["entries"]["tech:67"]
        b["entries"]["unit:999"] = R.finish({"kind": "unit", "de_id": 999, "name": "New", "fields": {"hp": 1}})
        b["ruleset_sha256"] = R.ruleset_hash(b)
        text = R.diff(a, b)
        self.assertIn("## Units: 1 changed, 1 added, 0 removed", text)
        self.assertIn("- Knight (38): hp: 100 -> 110", text)
        self.assertIn("- New (999): added", text)
        self.assertIn("- Forging (67): removed", text)
        self.assertIn("Ruleset diff: 1 (", text)
        self.assertIn("The rules are identical.", R.diff(a, self.de_catalog("3")))

    def test_diff_by_class(self):
        a = self.de_catalog("1")
        b = json.loads(json.dumps(a))
        b["entries"]["unit:38"]["fields"]["attacks_by_class"] = {"4": 3, "8": 2}
        b["ruleset_sha256"] = R.ruleset_hash(b)
        self.assertIn("attacks_by_class: class 8 - -> 2", R.diff(a, b))

    def test_matrix(self):
        text = R.matrix(self.mech_catalog(), self.de_catalog(), {"unit": {38: "Knight"}, "tech": {67: "Forging"}})
        self.assertIn("| villager | 83 | same |", text)
        self.assertIn("| town_center | 109 | 1 differ |", text)
        self.assertIn("build_time 150 vs 100", text)
        self.assertIn("| scout | 448 | same |", text)  # no cost in mechanics: not compared
        self.assertIn("| unit | Knight | 38 | yes |", text)
        self.assertIn("| tech | Forging | 67 | yes |", text)
        mech = self.mech_catalog()
        mech["entries"]["unit:wolf"] = R.finish({"kind": "unit", "name": "wolf", "de_id": 126, "fields": {}})
        self.assertIn("| wolf | 126 | not in reference |", R.matrix(mech, self.de_catalog(), {}))


class CliTests(Base):
    def run_cli(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = R.main([str(a) for a in args])
        return code, out.getvalue()

    def test_hash_checks_stored_value(self):
        p = self.put("cat.json", self.de_catalog())
        code, out = self.run_cli("hash", p)
        self.assertEqual(code, 0)
        bad = json.loads(p.read_text())
        bad["entries"]["unit:38"]["fields"]["hp"] = 1
        q = self.put("bad.json", bad)
        self.assertEqual(self.run_cli("hash", q)[0], 1)

    def test_import_and_subset_by_ids(self):
        data = self.put("data.json", techtree())
        out = self.dir / "de.json"
        self.assertEqual(self.run_cli("import", data, "--patch", "9", "--commit", "abc", "-o", out)[0], 0)
        self.assertIn("/abc/", R.load(out)["source"]["origin"])
        ids = self.put("ids.json", IDS)
        sub = self.dir / "sub.json"
        self.run_cli("subset", out, "--ids", ids, "-o", sub)
        self.assertEqual(set(R.load(sub)["entries"]),
                         {"unit:83", "unit:448", "unit:128", "unit:38", "building:109", "building:70",
                          "tech:22", "tech:213", "tech:67"})


class BundleTests(unittest.TestCase):
    """The files in experiments/ruleset are consistent with each other and with this tool."""

    def test_stored_hashes(self):
        for name in ("engine_catalog.json", "reference_de_177723.json", "reference_de_188329.json"):
            cat = R.load(BUNDLE / name)
            self.assertEqual(R.ruleset_hash(cat), cat["ruleset_sha256"], name)

    def test_reference_covers_mapping(self):
        ids = json.loads((BUNDLE / "de_ids.json").read_text())
        ref = R.load(BUNDLE / "reference_de_188329.json")
        for kind in R.KINDS:
            for name, did in ids[kind].items():
                if name != "wolf":  # not trainable, so not in aoe2techtree
                    self.assertIn(f"{kind}:{did}", ref["entries"], name)
            for did in ids["wanted"].get(kind, {}):
                self.assertIn(f"{kind}:{did}", ref["entries"])
        self.assertEqual(ref["source"]["de_patch"], "188329")

    def test_matrix_is_current(self):
        ids = json.loads((BUNDLE / "de_ids.json").read_text())
        wanted = {k: {int(x): n for x, n in v.items()} for k, v in ids["wanted"].items()}
        text = R.matrix(R.load(BUNDLE / "engine_catalog.json"), R.load(BUNDLE / "reference_de_188329.json"), wanted)
        self.assertEqual(text, (BUNDLE / "matrix.md").read_text())


if __name__ == "__main__":
    unittest.main()
