import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from editor_provenance import sha256, validate_game, validate_inputs
from fit_leaf_classifier import first_snapshot_indices, match_weights


class EditorProvenanceTests(unittest.TestCase):
    def test_equal_weight_per_match_despite_unequal_snapshot_counts(self):
        rows = [(None, None, None, "first"), (None, None, None, "first"),
                (None, None, None, "second")]
        weights = match_weights(rows)
        self.assertAlmostEqual(float(weights[0] + weights[1]), float(weights[2]))

    def test_selects_first_snapshot_after_requested_time(self):
        rows = [([900], None, None, "a"), ([300], None, None, "b"),
                ([600], None, None, "a"), ([700], None, None, "b")]
        self.assertEqual(set(first_snapshot_indices(rows, 600)), {2, 3})

    def test_checks_cache_data_and_explicit_success(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cache, matches, provenance = root / "cache", root / "matches", root / "run.json"
            cache.write_text("editor data")
            matches.write_text("match data")
            metadata = {"cache_sha256": sha256(cache), "engine_sha256": "a" * 64,
                        "editor_scenarios": [{"key": "arabia#0", "sha256": "b" * 64, "in_cache": "1"}],
                        "input_sha256": {str(matches.resolve()): sha256(matches)}}
            provenance.write_text(json.dumps(metadata))
            _, allowed, _ = validate_inputs([str(matches)], provenance, cache)
            validate_game({"map": "arabia#0", "status": "played", "end_time": 100, "wonder": None}, allowed, 100, 100)
            for game in ({"map": "gen", "status": "played"},
                         {"map": "arabia#0", "status": "failed"},
                         {"map": "arabia#0"},
                         {"map": "arabia#0", "status": "played", "end_time": 99, "wonder": None}):
                with self.assertRaises(ValueError):
                    validate_game(game, allowed, 100, 100)
            matches.write_text("modified")
            with self.assertRaises(ValueError):
                validate_inputs([str(matches)], provenance, cache)
            matches.write_text("match data")
            cache.write_text("other cache")
            with self.assertRaises(ValueError):
                validate_inputs([str(matches)], provenance, cache)


if __name__ == "__main__":
    unittest.main()
