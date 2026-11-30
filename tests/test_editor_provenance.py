import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from editor_provenance import sha256, validate_game, validate_inputs


class EditorProvenanceTests(unittest.TestCase):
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
