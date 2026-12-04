"""Validate the exact Scenario Editor inputs used by the benchmark runners."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re


class UnavailableLayout(ValueError):
    """The verified map data cannot support this benchmark match."""


def map_seed(key: str) -> int:
    match = re.fullmatch(r"[a-z0-9_]+#([0-9]+)", key)
    if not match:
        raise ValueError(f"expected an exact Scenario Editor key, got {key!r}")
    return int(match[1])


def with_map_seed(key: str, seed: int) -> str:
    map_seed(key)
    return f"{key.rsplit('#', 1)[0]}#{seed}"


@lru_cache(maxsize=1024)
def _sha256(path: Path, size: int, modified_ns: int) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact_sha256(filename: str | Path) -> str:
    path = Path(filename).resolve(strict=True)
    status = path.stat()
    return _sha256(path, status.st_size, status.st_mtime_ns)


@lru_cache(maxsize=4)
def read_manifest(path: Path, digest: str) -> dict:
    return json.loads(path.read_text())


def editor_input(cache: Path, manifest: Path, key: str, players: int) -> dict:
    """Identify the exact layout in the cache whose full checksum was verified."""
    seed = map_seed(key)
    cache_digest = artifact_sha256(cache)
    info = read_manifest(manifest, artifact_sha256(manifest))
    if cache_digest != info["cache_sha256"]:
        raise ValueError(f"map cache checksum disagrees with {manifest}")
    item = info["map_files"].get(key)
    if item is None:
        raise UnavailableLayout(f"{key} is missing from the verified cache")
    if players == 2 and key in info["modes"]["2"]["missing_player_two_start"]:
        raise UnavailableLayout(f"{key} has no Player 2 start")
    if key in info["modes"][str(players)]["zero_wood"]:
        raise UnavailableLayout(f"{key} has no imported wood")
    if key in {"ctr_monsoon#1", "ctr_monsoon#2"} and any(
            row[0] == key for row in info["modes"][str(players)]["low_wood_1_5"]):
        raise UnavailableLayout(f"{key} still has the audited missing-wood problem")
    return {"editor_seed": seed, "cache_sha256": cache_digest,
            "layout_sha256": item["solo_layout_sha256" if players == 1 else "duel_layout_sha256"],
            "editor_file_sha256": item["editor_sha256"]}


def verify_split(groups: dict[str, list[str]], lookup) -> None:
    for players in (1, 2):
        seen = {}
        for split, keys in groups.items():
            for key in keys:
                digest = lookup(key, players)["layout_sha256"]
                if digest in seen:
                    previous_split, previous_key = seen[digest]
                    raise ValueError(f"identical editor layouts: {previous_split}/{previous_key} and {split}/{key}")
                seen[digest] = split, key


def claim_run(directory: Path, inputs: dict) -> None:
    """Reject outputs from pre-verification runs or runs with different inputs."""
    directory.mkdir(parents=True, exist_ok=True)
    record = directory / "RUN_INPUTS.json"
    payload = json.dumps(inputs, indent=2, sort_keys=True) + "\n"
    if record.exists():
        if record.read_text() != payload:
            raise ValueError(f"inputs changed; choose a new output directory: {directory}")
    elif any(directory.iterdir()):
        raise ValueError(f"unverified historical results; choose a new output directory: {directory}")
    else:
        record.write_text(payload)


def controller_input(spec: dict) -> dict:
    return {**spec, **{field + "_sha256": artifact_sha256(spec[field])
                     for field in ("path", "micro") if spec.get(field)}}
