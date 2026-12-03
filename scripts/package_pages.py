"""Stage GitHub Pages files with compressed browser data and enforce its size limit."""

import argparse
import gzip
import json
import os
import shutil
import subprocess
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from gippyrank.publication_artifacts import _parse_datetime
from gippyrank.publication_export import INVENTORY_FILE, prediction_path, ranking_path
from gippyrank.ranking_variants import PERFORMANCE_VARIANTS, ranking_variant

PAGES_MAX_BYTES = 1_000_000_000
BROWSER_DATA_DIRECTORIES = (
    "distributions",
    "snapshots",
    "team-seasons",
    "team-trajectories",
    "week-games",
)
PUBLICATION_METHODOLOGIES = {
    ("predictive", "context"),
    ("predictive", "history"),
} | {
    (family, variant)
    for family in ("performance", "priorless")
    for variant in PERFORMANCE_VARIANTS
}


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


def _stage_publication_export(
    source: Path,
    output: Path,
    manifest: dict,
    sample_ids: set[str],
) -> int:
    """Stage exactly the ranking and weekly files in the export inventory."""
    inventory = json.loads((source / INVENTORY_FILE).read_bytes())
    entries = inventory["publications"]
    snapshots = manifest["snapshots"]
    if (
        [entry["snapshot_id"] for entry in entries]
        != [entry["snapshot_id"] for entry in snapshots]
        or inventory["default_publication_slot"] != manifest["default_publication_slot"]
        or inventory["default_season"] != max(entry["season"] for entry in snapshots)
    ):
        raise ValueError(
            "Publication export inventory does not match the site manifest"
        )

    resources = {INVENTORY_FILE: None}
    for entry, snapshot in zip(entries, snapshots, strict=True):
        snapshot_id = snapshot["snapshot_id"]
        rankings = ranking_path(snapshot_id)
        if entry["rankings_path"] != rankings:
            raise ValueError(f"{snapshot_id}: invalid export ranking path")
        resources[rankings] = snapshot_id
        if snapshot["ranking_family"] != "predictive":
            if "prediction_weeks" in entry:
                raise ValueError(f"{snapshot_id}: unexpected weekly export")
            continue
        weeks = entry["prediction_weeks"]
        if len(weeks) != snapshot["week_count"]:
            raise ValueError(f"{snapshot_id}: weekly export count does not match")
        for week, path in weeks.items():
            if path != prediction_path(snapshot_id, week):
                raise ValueError(f"{snapshot_id}: invalid weekly export path")
            resources[path] = snapshot_id

    source_root = source.resolve()
    reserve = 0
    sample_directories = set()
    resource_bytes = 0
    for relative, snapshot_id in resources.items():
        original = source / relative
        if original.is_symlink() or not original.resolve().is_relative_to(source_root):
            raise ValueError(f"Unsafe publication export path: {original}")
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, target)
        size = target.stat().st_size
        resource_bytes += size
        if snapshot_id in sample_ids:
            reserve += _tar_entry_bytes(f"api/{relative}", size)
            if target.parent != output / "rankings":
                sample_directories.add(target.parent.relative_to(output).as_posix())
    summary = manifest["publication_export"]
    if (
        summary["publications_path"] != f"api/{INVENTORY_FILE}"
        or summary["publication_count"] != len(entries)
        or summary["resource_count"] != len(resources)
        or summary["resource_bytes"] != resource_bytes
    ):
        raise ValueError(
            "Publication export resource totals do not match the site manifest"
        )
    return reserve + sum(
        _tar_entry_bytes(f"api/{path}/") for path in sample_directories
    )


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


def _latest_complete_official_slot(snapshots: list[dict]) -> list[dict]:
    """Choose the retained Official weekly slot used to estimate archive growth."""
    slots = defaultdict(list)
    for entry in snapshots:
        if (
            entry["snapshot_type"] == "weekly"
            and entry["publication_status"] == "official"
        ):
            slots[entry["season"], entry["publication_slot"]].append(entry)

    complete_slots = (
        entries
        for entries in slots.values()
        if PUBLICATION_METHODOLOGIES.issubset(
            (
                entry["ranking_family"],
                entry.get("prior_family") or ranking_variant(entry),
            )
            for entry in entries
        )
    )
    earliest = datetime.min.replace(tzinfo=UTC)
    return max(
        complete_slots,
        key=lambda entries: max(
            _parse_datetime(entry["effective_cutoff"]) or earliest for entry in entries
        ),
        default=[],
    )


def stage_pages(site: Path, output: Path, *, reserve_next: bool = False) -> int:
    site = site.resolve()
    output = output.resolve()
    if output.is_relative_to(site):
        raise ValueError("Stage the Pages archive outside the source site")
    data = site / "data"
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    sources = {
        source: source.relative_to(site).as_posix()
        for folder in BROWSER_DATA_DIRECTORIES
        for source in (data / folder).glob("*.json")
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
            # Rebuilds can leave temporary trees beside api/ during a swap.
            return {
                name
                for name in names
                if name == "api"
                or name.startswith((".publication-export-", ".weekly-export-"))
            }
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
    sample = _latest_complete_official_slot(snapshots) if reserve_next else []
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
    reserve += _stage_publication_export(
        site / "api",
        output / "api",
        manifest,
        {entry["snapshot_id"] for entry in sample},
    )
    if sample:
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
            f"Estimated growth for another complete Official weekly publication is {reserve:,} bytes."
        )
        if size + reserve > PAGES_MAX_BYTES:
            raise ValueError(
                "GitHub Pages archive cannot fit another comparable weekly publication"
            )
