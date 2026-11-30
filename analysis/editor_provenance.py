"""Validate provenance for fitting rollout models on editor-map matches."""
import hashlib
import json
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_inputs(inputs, provenance_path, cache_path):
    metadata = json.loads(Path(provenance_path).read_text())
    if metadata.get("cache_sha256") != sha256(cache_path):
        raise ValueError("map cache hash does not match run provenance")
    if not isinstance(metadata.get("engine_sha256"), str) or len(metadata["engine_sha256"]) != 64:
        raise ValueError("run provenance must identify the simulator binary")
    scenarios = metadata.get("editor_scenarios", [])
    allowed = set()
    for item in scenarios:
        key, source_hash = item.get("key"), item.get("sha256")
        if (not isinstance(key, str) or "#" not in key or key.startswith("gen#") or
            not isinstance(source_hash, str) or len(source_hash) != 64 or
            str(item.get("in_cache")) != "1"):
            raise ValueError("invalid saved-editor-scenario provenance")
        allowed.add(key)
    if not allowed:
        raise ValueError("no editor scenarios in provenance")
    files = metadata.get("input_sha256", {})
    actual_hashes = {}
    for name in inputs:
        path = str(Path(name).resolve())
        digest = sha256(path)
        if files.get(path) != digest:
            raise ValueError(f"match data hash does not match run provenance: {path}")
        actual_hashes[path] = digest
    return metadata, allowed, actual_hashes


def validate_game(game, allowed):
    if game.get("map") not in allowed:
        raise ValueError(f"match is not from a listed editor scenario: {game.get('map')}")
    if game.get("status") != "played":
        raise ValueError(f"match did not explicitly complete normally: {game.get('map')}")
