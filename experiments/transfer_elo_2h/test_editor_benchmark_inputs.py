import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from editor_benchmark_inputs import (
    UnavailableLayout, artifact_sha256, claim_run, editor_input, map_seed, verify_split, with_map_seed,
)


class EditorBenchmarkTests(unittest.TestCase):
    def test_editor_seed_resolves_to_exact_key(self):
        self.assertEqual(with_map_seed('arabia#0', 2), 'arabia#2')
        self.assertEqual(map_seed('arabia#2'), 2)
        for key in ('arabia', 'gen', 'arabia#', 'arabia#2@7000'):
            with self.assertRaises(ValueError):
                map_seed(key)

    def test_cache_hash_and_second_player_are_verified(self):
        with TemporaryDirectory() as folder:
            cache, manifest = (Path(folder) / name for name in ('cache.json', 'manifest.json'))
            cache.write_text('{}')
            manifest.write_text(json.dumps({
                'cache_sha256': artifact_sha256(cache),
                'map_files': {'arabia#2': dict(solo_layout_sha256='solo', duel_layout_sha256='duel', editor_sha256='original')},
                'modes': {'1': {'zero_wood': []}, '2': {'zero_wood': [], 'missing_player_two_start': ['arabia#2']}},
            }))
            self.assertEqual(editor_input(cache, manifest, 'arabia#2', 1)['layout_sha256'], 'solo')
            with self.assertRaises(UnavailableLayout):
                editor_input(cache, manifest, 'arabia#2', 2)
            with self.assertRaises(UnavailableLayout):
                editor_input(cache, manifest, 'arabia#0', 1)
            cache.write_text('[1, 2, 3]')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                editor_input(cache, manifest, 'arabia#2', 1)

    def test_duplicate_layout_and_stale_results(self):
        with self.assertRaisesRegex(ValueError, 'identical editor layouts'):
            verify_split({'train': ['a#0'], 'test': ['b#2']}, lambda key, n: {'layout_sha256': 'same'})
        with TemporaryDirectory() as folder:
            out = Path(folder) / 'old'
            out.mkdir()
            (out / 'matches.jsonl').touch()
            with self.assertRaisesRegex(ValueError, 'historical'):
                claim_run(out, {'seed': 2})
            out = Path(folder) / 'new'
            claim_run(out, {'seed': 2})
            claim_run(out, {'seed': 2})
            with self.assertRaisesRegex(ValueError, 'changed'):
                claim_run(out, {'seed': 0})


if __name__ == '__main__':
    unittest.main()
