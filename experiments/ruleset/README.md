# Ruleset catalog and reference data (#182)

This folder pins which Age of Empires II rules the simulator uses and compares them with
the rules of a named DE patch. It covers the first acceptance item of #182. The DE captures
(archer vs. knight, spearman bonus, blacksmith upgrade, archer opening) and the calculator
recordings need the game installed and are not here yet.

## What is here

| File | What it is |
|---|---|
| `de_ids.json` | Engine names (mechanics.json keys) mapped to DE unit, building and technology ids, plus the DE entries the first reference cases need. |
| `engine_catalog.json` | Catalog of the mechanics.json the engine uses: 7 units, 17 buildings and 8 technologies. |
| `reference_de_188329.json` | DE patch 188329 values for the 39 entries in `de_ids.json` (the regression dataset). |
| `reference_de_177723.json` | The same 39 entries in DE patch 177723. They did not change between the two patches. |
| `matrix.md` | Supported unit and technology matrix: which DE entries the engine has, and where its numbers differ. |
| `diff_177723_to_188329.md` | Readable diff of the full DE catalogs for the two patches. |
| `make.sh` | Rebuilds every file above. |
| `LICENSE-aoe2techtree.txt` | License of the source of the DE values. |

All catalogs use one format, `aoe2rules_v1`, written and read by `tools/aoe2rules.py`.
Each entry has the same field names whatever the source (hp, cost, train_time, speed, los,
range, reload, attack_delay, attacks and armor by class, and so on). Fields a source does
not give are listed under `unknown` rather than left out silently. A DE catalog does not
know producers, prerequisites, research effects or projectile attributes yet.

## Findings

- 123 of the 124 compared values match DE patch 188329: hit points, costs, train and
  build times, speeds, line of sight, reload, attack and armor for every unit, building
  and technology the engine has.
- One differs. The engine builds a Town Center in 150 s (from the wiki); the DE data for
  patch 188329 lists 100 s. A timed build in DE would settle which is right.
- The wolf is in the engine but not in this DE source, because it cannot be trained.
- The first reference cases need the Archer, Knight, Spearman, Militia, the Castle,
  Fletching, Forging and Scale Barding Armor. None of them is in the engine yet; their DE
  values are in the regression dataset so the cases can start from them.
- Between patches 177723 and 188329, 49 units and 1 building changed, 10 units and 8
  technologies were added (The Viking Sagas), and Bearded Axe was removed. None of the
  changes touch an entry the engine uses.

## Commands

```
# Catalog of the rules the engine uses
python3 tools/aoe2rules.py catalog ../aoe2_revised/data/mechanics.json --ids experiments/ruleset/de_ids.json -o engine.json

# Catalog of a DE patch, from aoe2techtree's data.json for that patch
python3 tools/aoe2rules.py import data.json --strings strings.json --patch 188329 --commit <aoe2techtree commit> -o de.json

# Matrix, diff and hash
python3 tools/aoe2rules.py matrix engine.json de.json --ids experiments/ruleset/de_ids.json
python3 tools/aoe2rules.py diff de_old.json de_new.json
python3 tools/aoe2rules.py hash engine.json

# Rebuild this folder
experiments/ruleset/make.sh /path/to/aoe2_revised /path/to/aoe2techtree-clone

# Tests
python3 tools/test_aoe2rules.py
```

## Hashes and matches

Each catalog stores two hashes. `ruleset_sha256` is the SHA-256 of its entries in canonical
JSON, so it changes only when a rule changes, not when a file is reformatted or moved.
`source.file_sha256` is the SHA-256 of the exact file the catalog came from.

The command log from #183 (`aoe2cmd_v1`, PR #195) writes `mechanics_sha256` in its header
line. That is the same file hash as `engine_catalog.json`'s `source.file_sha256`, so every
logged match names the catalog of the rules it used. The current file is
`31bd6888271f2f3a988c2700b6ae4d17fbd819d0145b7fb40b23a21d69630f7d`.

## Sources and terms

Each part is tracked separately, as #182 asks.

- **Code** (`tools/aoe2rules.py`, tests, `make.sh`): this repository.
- **Engine rules** (`engine_catalog.json`): derived from mechanics.json in the owner's
  aoe2_revised package. Each entry's `label` says whether its section was read from the
  installed game's data file, taken from a cited page (sourced), assumed or measured.
- **DE values** (`reference_de_*.json`): normalized from
  [SiegeEngineers/aoe2techtree](https://github.com/SiegeEngineers/aoe2techtree)
  `data/data.json` and `data/locales/en/strings.json` at commit `e56728e` (DE update
  188329, 27 Oct 2026) and `daf5fa1` (DE update 177723, 3 Jun 2026). The catalogs record
  the commit and both file hashes. aoe2techtree is MIT licensed (copy in
  `LICENSE-aoe2techtree.txt`). The game data itself is (c) Microsoft Corporation;
  aoe2techtree publishes it under Microsoft's Game Content Usage Rules. Only a 39-entry
  subset is bundled; full catalogs are rebuilt locally with `make.sh`.
- **Graphics and replays**: none are bundled here.

## Not done yet

- Reading the installed game's data file directly. aoe2techtree's maintainers generate
  its data.json from the game for every patch, which is why this uses it; a local reader
  would remove the wait for their update and add producers, prerequisites and effects.
- The DE captures and controlled recordings in the second and third acceptance items.
