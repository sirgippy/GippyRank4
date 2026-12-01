"""Stage GitHub Pages files with compressed browser data and enforce its size limit."""

import argparse
import gzip
import json
import os
import shutil
import subprocess
from pathlib import Path

PAGES_MAX_BYTES = 1_000_000_000
BROWSER_DATA_DIRECTORIES = (
    "distributions",
    "snapshots",
    "team-seasons",
    "team-trajectories",
    "week-games",
)


def stage_pages(site: Path, output: Path) -> None:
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
    compressed_paths = {relative: f"{relative}.gz" for relative in sources.values()}

    def ignore(directory: str, names: list[str]) -> set[str]:
        folder = Path(directory)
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

    def encode(artifact: dict) -> bytes:
        return (
            json.dumps(artifact, sort_keys=True, separators=(",", ":")) + "\n"
        ).encode()

    shutil.copytree(site, output, ignore=ignore)
    for source, relative in sources.items():
        target = output / compressed_paths[relative]
        if source.parent.name in {"snapshots", "team-trajectories"}:
            artifact = json.loads(source.read_text(encoding="utf-8"))
            update_paths(artifact)
            for point in artifact.get("points", []):
                update_paths(point)
            payload = encode(artifact)
        else:
            payload = source.read_bytes()
        target.write_bytes(gzip.compress(payload, compresslevel=6, mtime=0))

    for entry in (*manifest["snapshots"], *manifest.get("build_dependencies", [])):
        update_paths(entry)
    (output / "data/manifest.json").write_bytes(encode(manifest))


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
    args = parser.parse_args()
    stage_pages(args.source, args.output)
    print(f"GitHub Pages archive size is {check_pages_size(args.output):,} bytes.")
