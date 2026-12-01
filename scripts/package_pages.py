"""Stage GitHub Pages files with compressed browser data and enforce its size limit."""

import argparse
import gzip
import json
import os
import shutil
import subprocess
from pathlib import Path

LEGACY_API_SNAPSHOTS = (
    Path(__file__).resolve().parents[1] / "config/pages_legacy_api_snapshots.json"
)
PAGES_MAX_BYTES = 1_000_000_000
BROWSER_DATA_DIRECTORIES = (
    "distributions",
    "snapshots",
    "team-seasons",
    "team-trajectories",
    "week-games",
)


def _encode(value: dict) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode()


def _tar_entry_bytes(relative: str, size: int = 0) -> int:
    size_with_header = 512 + (size + 511) // 512 * 512
    name_length = len(f"./{relative}".encode())
    if name_length > 100:
        # GNU tar stores a separate record for names longer than its header field.
        size_with_header += 512 + (name_length + 512) // 512 * 512
    return size_with_header


def _bulk_api_path(relative: str, compressed: set[str]) -> bool:
    parts = relative.split("/")
    return (
        len(parts) >= 3
        and parts[0] == "rankings"
        and parts[1] in compressed
        and parts[2] != "weeks.json"
    )


def _api_payload(value: dict, compressed: set[str]) -> bytes:
    def update_links(links: dict) -> None:
        weeks = links.get("weeks")
        if weeks and "week" not in links:
            week = weeks.removesuffix("weeks.json") + "weeks/{week}.json"
            if _bulk_api_path(week, compressed):
                links["week"] = week
        for key, path in links.items():
            if _bulk_api_path(path, compressed):
                links[key] = f"{path}.gz"

    if "links" in value:
        update_links(value["links"])
    if "publication" in value:
        update_links(value["publication"]["links"])
    for publication in value.get("publications", []):
        update_links(publication["links"])
    return _encode(value)


def _stage_api(
    source: Path,
    output: Path,
    publications: set[str],
    sample: set[str],
) -> int:
    if not (source / "publications.json").is_file():
        if source.exists():
            shutil.copytree(source, output)
        return 0
    legacy = set(json.loads(LEGACY_API_SNAPSHOTS.read_text(encoding="utf-8")))
    compressed = publications - legacy
    reserve = 0
    for path in source.rglob("*"):
        relative = path.relative_to(source).as_posix()
        target = output / relative
        parts = path.relative_to(source).parts
        snapshot = parts[1].removesuffix(".json") if len(parts) > 1 else None
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            if snapshot in sample:
                reserve += _tar_entry_bytes(f"api/v1/{relative}/")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        bulk = _bulk_api_path(relative, compressed)
        if bulk or relative == "publications.json" or snapshot in compressed:
            value = json.loads(path.read_bytes())
            payload = _api_payload(value, compressed)
            if bulk:
                target = target.with_name(target.name + ".gz")
                payload = gzip.compress(payload, compresslevel=6, mtime=0)
            target.write_bytes(payload)
        else:
            shutil.copyfile(path, target)
        if snapshot in sample:
            payload = _api_payload(json.loads(path.read_bytes()), compressed | sample)
            if _bulk_api_path(relative, sample):
                payload = gzip.compress(payload, compresslevel=6, mtime=0)
                relative += ".gz"
            reserve += _tar_entry_bytes(f"api/v1/{relative}", len(payload))
    return reserve


def _shared_team_seasons(site: Path, snapshots: list[dict]) -> dict[str, str]:
    """Share an archive file only when its paired Context payload matches."""
    by_id = {entry["snapshot_id"]: entry for entry in snapshots}
    contexts = {}
    shared = {}
    for entry in snapshots:
        if entry["ranking_family"] not in {"performance", "priorless"}:
            continue
        path = entry["team_seasons_path"]
        artifact = json.loads((site / path).read_bytes())
        context_id = artifact.get("source_context_snapshot_id")
        context_entry = by_id.get(context_id)
        if (
            context_entry is None
            or context_entry.get("prior_family") != "context"
            or context_entry["publication_slot"] != entry["publication_slot"]
            or artifact.get("snapshot_id") != entry["snapshot_id"]
        ):
            continue
        context_path = context_entry["team_seasons_path"]
        if context_path not in contexts:
            contexts[context_path] = json.loads((site / context_path).read_bytes())
        if {**artifact, "snapshot_id": context_id} == contexts[context_path]:
            shared[path] = context_path
            entry["team_seasons_source_snapshot_id"] = context_id
    return shared


def stage_pages(site: Path, output: Path, *, reserve_next: bool = False) -> int:
    site = site.resolve()
    output = output.resolve()
    if output.is_relative_to(site):
        raise ValueError("Stage the Pages archive outside the source site")
    data = site / "data"
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    # Preserve browser paths exposed in existing public API metadata.
    public_paths = {
        entry.get("preseason_distribution_path") for entry in manifest["snapshots"]
    }
    sources = {
        source: relative
        for folder in BROWSER_DATA_DIRECTORIES
        for source in (data / folder).glob("*.json")
        if (relative := source.relative_to(site).as_posix()) not in public_paths
    }
    snapshots = manifest["snapshots"]
    shared_paths = _shared_team_seasons(site, snapshots)
    compressed_paths = {relative: f"{relative}.gz" for relative in sources.values()}
    compressed_paths.update(
        {
            alias: compressed_paths[canonical]
            for alias, canonical in shared_paths.items()
        }
    )

    def ignore(directory: str, names: list[str]) -> set[str]:
        folder = Path(directory)
        if folder == site:
            return {"api"}
        if folder.parent == data:
            return {name for name in names if folder / name in sources}
        return set()

    def update_paths(artifact: dict) -> None:
        for key, value in artifact.items():
            if (
                key.endswith("_path")
                and isinstance(value, str)
                and value in compressed_paths
            ):
                artifact[key] = compressed_paths[value]

    shutil.copytree(site, output, ignore=ignore)
    latest = max(
        (entry for entry in snapshots if entry.get("snapshot_type") == "weekly"),
        key=lambda entry: entry["effective_cutoff"],
        default=None,
    )
    sample = [
        entry
        for entry in snapshots
        if reserve_next
        and latest
        and entry["publication_slot"] == latest["publication_slot"]
    ]
    sample_paths = {
        entry[key]
        for entry in sample
        for key in (
            "data_path",
            "distribution_path",
            "team_seasons_path",
            "week_games_path",
            "season_trajectory_path",
        )
        if entry.get(key)
    }
    reserve = 0
    for source, relative in sources.items():
        if relative in shared_paths:
            continue
        target = output / compressed_paths[relative]
        if source.parent.name in {"snapshots", "team-trajectories"}:
            artifact = json.loads(source.read_text(encoding="utf-8"))
            update_paths(artifact)
            for point in artifact.get("points", []):
                update_paths(point)
            payload = _encode(artifact)
        else:
            payload = source.read_bytes()
        packed = gzip.compress(payload, compresslevel=6, mtime=0)
        target.write_bytes(packed)
        if relative in sample_paths:
            reserve += _tar_entry_bytes(compressed_paths[relative], len(packed))

    for entry in (*manifest["snapshots"], *manifest.get("build_dependencies", [])):
        update_paths(entry)
    manifest["artifact_transport_version"] = "2.0"
    (output / "data/manifest.json").write_bytes(_encode(manifest))
    reserve += _stage_api(
        site / "api/v1",
        output / "api/v1",
        {entry["snapshot_id"] for entry in snapshots},
        {entry["snapshot_id"] for entry in sample},
    )
    if reserve_next and sample:
        # Inventory growth, tar end padding, and differences in future path lengths.
        reserve += 100_000
    return reserve


def check_pages_size(directory: Path) -> int:
    # Match actions/upload-pages-artifact's uncompressed tar, including headers.
    result = subprocess.run(
        [
            "tar",
            "--dereference",
            "--hard-dereference",
            "--exclude=.git",
            "--exclude=.github",
            "--totals",
            "-C",
            str(directory),
            "-cf",
            os.devnull,
            ".",
        ],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "LC_ALL": "C"},
    )
    size = int(result.stderr.split("Total bytes written: ")[1].split()[0])
    if size > PAGES_MAX_BYTES:
        raise ValueError(
            f"GitHub Pages archive is {size:,} bytes, above the {PAGES_MAX_BYTES:,}-byte limit"
        )
    return size


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reserve-next-publication", action="store_true")
    args = parser.parse_args()
    reserve = stage_pages(
        args.source, args.output, reserve_next=args.reserve_next_publication
    )
    size = check_pages_size(args.output)
    print(f"GitHub Pages archive size is {size:,} bytes.")
    if reserve:
        print(
            f"Another weekly publication comparable to the latest would add {reserve:,} bytes."
        )
        if size + reserve > PAGES_MAX_BYTES:
            raise ValueError(
                "GitHub Pages archive cannot fit another comparable weekly publication"
            )
