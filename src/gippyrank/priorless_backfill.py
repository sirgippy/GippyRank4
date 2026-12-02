"""Reconstruct the retained 2026 Priorless publication history from frozen inputs."""

import json
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from gippyrank.performance_snapshot import (
    _as_snapshot,
    _read_json,
    validate_performance_against_context,
)
from gippyrank.posterior.snapshots import Snapshot, _read_included_game_rows, sha256
from gippyrank.priorless import PRIORLESS_EVIDENCE_MODES, PRIORLESS_POLICY
from gippyrank.priorless_snapshot import (
    build_priorless_snapshots,
    priorless_directory,
    validate_priorless_against_context,
)
from gippyrank.ranking_variants import performance_variant
from gippyrank.site_data import _parse_publish_config, _retained_publications

PRIORLESS_BACKFILL_SEASON = 2026


def _replace_json(
    path: Path, value: dict[str, Any], *, original: bytes | None = None
) -> None:
    data = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    if data == original:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        candidate = Path(staging) / path.name
        candidate.write_bytes(data)
        if original is not None and path.read_bytes() != original:
            raise ValueError(f"{path} changed during reconstruction")
        candidate.replace(path)


def backfill_priorless(*, root: Path) -> dict[str, Any]:
    config_path = root / "site/publish_config.json"
    original = config_path.read_bytes()
    config = json.loads(original)
    selected, _ = _parse_publish_config(config, root, check_source_directories=False)
    sources = []
    registered_outputs = defaultdict(set)
    snapshot_root = root / "data/processed/snapshots"
    for item in selected:
        # Derive retention from the frozen inputs even if an output was removed.
        path = item.source
        if path.parent.parent.parent == snapshot_root / str(
            PRIORLESS_BACKFILL_SEASON
        ) and (
            path.parent.name == "priorless" and path.name in PRIORLESS_EVIDENCE_MODES
        ):
            registered_outputs[item.publication_slot].add(path)
        else:
            sources.append(item)
    manifest_path = root / "data/processed/priorless_backfill/manifest.json"
    report: dict[str, Any] = {
        "schema_version": "1.0",
        "season": PRIORLESS_BACKFILL_SEASON,
        "prior_policy": PRIORLESS_POLICY,
        "retired_interim_slots_excluded": None,
        "publications": [],
        "blockers": [],
    }
    metadata = {}
    blocked_slots = {}
    for item in sources:
        path = item.source / "metadata.json"
        try:
            value = _read_json(path)
            if type(value.get("season")) is not int:
                raise ValueError("season must be an integer")
        except (OSError, ValueError) as error:
            slot = item.publication_slot
            reason = f"{path.relative_to(root)}: cannot read source metadata: {error}"
            blocked_slots.setdefault(slot, (item, []))[1].append(reason)
        else:
            metadata[item.source] = value
    if blocked_slots:
        # Retention depends on the season of every configured Official.
        for slot, (item, errors) in blocked_slots.items():
            reason = "\n".join(errors)
            report["blockers"].append(f"{slot}: {reason}")
            report["publications"].append(
                {
                    "publication_slot": slot,
                    "publication_status": item.publication_status,
                    "publication_order": item.publication_order,
                    "validation_status": "blocked",
                    "error": reason,
                }
            )
        report["status"] = "blocked"
        _replace_json(manifest_path, report)
        return report

    retained, retired = _retained_publications(sources, metadata)
    report["retired_interim_slots_excluded"] = len(
        {
            item.publication_slot
            for item in retired
            if metadata[item.source]["season"] == PRIORLESS_BACKFILL_SEASON
        }
    )
    by_slot = defaultdict(list)
    for item in sorted(retained, key=lambda entry: entry.publication_order):
        if metadata[item.source]["season"] == PRIORLESS_BACKFILL_SEASON:
            by_slot[item.publication_slot].append(item)
    for slot, entries in by_slot.items():
        if all(
            metadata[item.source].get("snapshot_type") == "preseason"
            for item in entries
        ):
            continue
        audit: dict[str, Any] = {
            "publication_slot": slot,
            "publication_status": entries[0].publication_status,
            "publication_order": entries[0].publication_order,
        }
        try:
            (item,) = [
                item
                for item in entries
                if metadata[item.source]["ranking_family"] == "predictive"
                and metadata[item.source].get("prior_family") == "context"
            ]
            context = _as_snapshot(item.source)
            audit.update(
                source_context_snapshot_id=context.snapshot_id,
                source_context_metadata_sha256=sha256(item.source / "metadata.json"),
                effective_cutoff=context.metadata["effective_cutoff"],
                historical_likelihood_sha256=context.metadata[
                    "historical_likelihood_sha256"
                ],
                included_game_count=context.metadata["included_game_count"],
            )
            context_rows = _read_included_game_rows(item.source / "included_games.csv")
            performance = {
                variant: entry.source
                for entry in entries
                if (variant := performance_variant(metadata[entry.source])) is not None
            }
            for variant in PRIORLESS_EVIDENCE_MODES:
                source = performance[variant]
                try:
                    validate_performance_against_context(context, _as_snapshot(source))
                except ValueError as error:
                    raise ValueError(f"{variant}: {error}") from error
                if (
                    _read_included_game_rows(source / "included_games.csv")
                    != context_rows
                ):
                    raise ValueError(
                        f"{variant} Performance evidence differs from Context"
                    )
            destination = priorless_directory(context, snapshot_root)
            expected_paths = {
                variant: destination / variant for variant in PRIORLESS_EVIDENCE_MODES
            }
            if registered_outputs[slot].difference(expected_paths.values()):
                raise ValueError(
                    "Registered Priorless output does not match frozen Context"
                )
            results: dict[str, Snapshot] = {}
            for variant, path in expected_paths.items():
                if not path.exists():
                    continue
                result = _as_snapshot(path)
                if result.metadata.get("ranking_variant") != variant:
                    raise ValueError(
                        f"{variant}: Priorless directory and variant disagree"
                    )
                validate_priorless_against_context(context, result, root=root)
                results[variant] = result
            missing = tuple(
                variant for variant in expected_paths if variant not in results
            )
            if missing:
                destination.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
                    generated = build_priorless_snapshots(
                        context,
                        root=root,
                        output_root=Path(staging),
                        generation_timestamp=datetime.fromisoformat(
                            context.metadata["generation_timestamp"]
                        ),
                        variants=missing,
                    )
                    if destination.exists():
                        for result in generated:
                            result.directory.rename(destination / result.directory.name)
                    else:
                        generated[0].directory.parent.rename(destination)
                for variant in missing:
                    results[variant] = _as_snapshot(expected_paths[variant])
            audit["variants"] = {
                result.metadata["ranking_variant"]: {
                    "snapshot_id": result.snapshot_id,
                    "source": result.directory.relative_to(root).as_posix(),
                    "metadata_sha256": sha256(result.directory / "metadata.json"),
                    "artifact_sha256": result.metadata["artifact_sha256"],
                    "posterior_pmfs_sha256": result.metadata["posterior_pmfs_sha256"],
                    "included_game_rows_sha256": result.metadata[
                        "included_game_rows_sha256"
                    ],
                    "convergence": {
                        key: _read_json(result.directory / "diagnostics.json")[key]
                        for key in ("converged", "iterations", "max_message_delta")
                    },
                }
                for result in results.values()
            }
            for variant in expected_paths:
                result = results[variant]
                if result.directory not in registered_outputs[slot]:
                    config["snapshots"].append(
                        {
                            "source": result.directory.relative_to(root).as_posix(),
                            "display_label": item.display_label,
                            "publication_slot": slot,
                        }
                    )
            audit["validation_status"] = "valid"
        except (ValueError, KeyError, TypeError, OSError, RuntimeError) as error:
            audit["validation_status"] = "blocked"
            audit["error"] = str(error)
            report["blockers"].append(f"{slot}: {error}")
        report["publications"].append(audit)
    report["status"] = "blocked" if report["blockers"] else "complete"
    _replace_json(config_path, config, original=original)
    _replace_json(manifest_path, report)
    return report
