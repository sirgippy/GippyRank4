"""Transactional preparation of a reviewed weekly GippyRank publication."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

from gippyrank.artifact_hashes import posterior_pmfs_sha256
from gippyrank.data.cfbd import fetch_current_season, update_processed_game_corpus
from gippyrank.performance_snapshot import (
    _pmfs,
    build_performance_snapshot,
    validate_performance_against_context,
)
from gippyrank.posterior.parity import parity
from gippyrank.posterior.snapshots import Snapshot, build_snapshot
from gippyrank.priorless_snapshot import (
    build_priorless_snapshots,
    validate_priorless_against_context,
    validate_priorless_replay,
)
from gippyrank.publication_export import validate_publication_export_destination
from gippyrank.quality_of_record_snapshot import (
    build_quality_of_record_snapshot,
    validate_quality_of_record_against_context,
)
from gippyrank.quality_of_results import (
    QUALITY_OF_RESULTS_DIRECTORY,
    QUALITY_OF_RESULTS_VARIANT,
)
from gippyrank.quality_of_results_snapshot import (
    build_quality_of_results_snapshot,
    validate_quality_of_results_against_context,
)
from gippyrank.ranking_variants import PERFORMANCE_VARIANTS, ranking_variant
from gippyrank.site_data import (
    PublicationComparison,
    _ranking_rows,
    build_site_data,
    publication_slot_metadata,
    resolve_previous_official,
)
from gippyrank.snapshot_artifacts import (
    read_matching_rankings,
    retained_configuration,
    validate_snapshot_convergence,
)

# Slot IDs are used in report paths and automation branch names.  Keep explicit
# IDs conservative while retaining compatibility with the existing date and
# named forms (for example, ``2026-preseason``).
SLOT_PATTERN = re.compile(
    r"^(?P<season>\d{4})-(?!.*(?:\.\.|@\{))[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$"
)
CENTRAL_TIME = ZoneInfo("America/Chicago")


@dataclass(frozen=True)
class WeeklyUpdate:
    season: int
    publication_slot: str
    display_label: str
    requested_cutoff: datetime
    effective_cutoff: datetime
    context: Snapshot
    history: Snapshot
    performance: Snapshot
    quality_of_record: Snapshot
    quality_of_results: Snapshot
    corpus: dict[str, int]
    published: bool
    report: dict[str, Any]
    candidate_paths: PublicationCandidatePaths | None = None
    priorless: tuple[Snapshot, ...] = ()


@dataclass(frozen=True)
class PublicationCandidatePaths:
    """Exact durable files and directories produced for a publishable update."""

    fbs_schedule: Path
    fbs_provenance: Path
    fcs_schedule: Path
    fcs_provenance: Path
    processed_games: Path
    context_snapshot: Path
    history_snapshot: Path
    performance_snapshot: Path
    quality_of_record_snapshot: Path
    quality_of_results_snapshot: Path
    priorless_snapshots: Path
    report_md: Path
    report_json: Path
    publish_config: Path
    site_data: Path


def _root() -> Path:
    """Locate the repository from this module's checked-in project markers.

    The CLI is installed/imported from ``src/gippyrank`` in both local and
    GitHub Actions environments, so searching upward is less brittle than a
    fixed ``parents[n]`` index.  A valid root owns both the Python project and
    the explicit site publication configuration.
    """
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "pyproject.toml").is_file() and (
            candidate / "site/publish_config.json"
        ).is_file():
            return candidate
    raise RuntimeError("Cannot locate repository root from weekly_update.py")


def _label(value: datetime) -> str:
    local = value.astimezone(CENTRAL_TIME)
    return (
        f"{local.strftime('%b. ')}{local.day} · "
        f"{local.strftime('%I').lstrip('0')}:{local.strftime('%M %p')} CT"
    )


def _automatic_slot(season: int, value: datetime) -> str:
    """Keep the complete UTC timestamp and prefix the season across year boundaries."""
    timestamp = value.astimezone(UTC)
    slot = timestamp.strftime("%Y-%m-%dT%H-%M-%S")
    if timestamp.microsecond:
        slot += f".{timestamp.microsecond:06d}"
    if timestamp.year != season:
        slot = f"{season}-{slot}"
    return f"{slot}Z"


def _validate_slot(season: int, slot: str) -> str:
    matched = SLOT_PATTERN.fullmatch(slot)
    if not matched or int(matched["season"]) != season:
        raise ValueError(
            "publication_slot must be a safe identifier in the selected season"
        )
    return slot


def _publication_status(official: bool) -> str:
    return "official" if official else "temporary"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _tree_hash(directory: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            digest.update(path.relative_to(directory).as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _github_output_lines(update: WeeklyUpdate, *, root: Path) -> list[str]:
    """Return Action outputs, including exact paths only for a real candidate.

    Snapshot names contain the actual successful generation timestamp.  Keeping
    those values here avoids a workflow independently re-creating a path that
    can diverge from the snapshot directory produced by the orchestration.
    """
    lines = [
        f"published={'true' if update.published else 'false'}",
        f"slot={update.publication_slot}",
        f"branch=automation/rankings-{update.publication_slot}",
        # Kept for existing callers that use the Markdown report as the PR body.
        f"report_path=data/processed/weekly_updates/{update.publication_slot}.md",
    ]
    if not update.published:
        return lines
    if update.candidate_paths is None:
        raise ValueError("A publishable weekly update must include candidate paths")
    for name, path in (
        ("fbs_schedule_path", update.candidate_paths.fbs_schedule),
        ("fbs_provenance_path", update.candidate_paths.fbs_provenance),
        ("fcs_schedule_path", update.candidate_paths.fcs_schedule),
        ("fcs_provenance_path", update.candidate_paths.fcs_provenance),
        ("processed_games_path", update.candidate_paths.processed_games),
        ("context_snapshot_path", update.candidate_paths.context_snapshot),
        ("history_snapshot_path", update.candidate_paths.history_snapshot),
        ("performance_snapshot_path", update.candidate_paths.performance_snapshot),
        (
            "quality_of_record_snapshot_path",
            update.candidate_paths.quality_of_record_snapshot,
        ),
        (
            "quality_of_results_snapshot_path",
            update.candidate_paths.quality_of_results_snapshot,
        ),
        ("priorless_snapshots_path", update.candidate_paths.priorless_snapshots),
        ("report_md_path", update.candidate_paths.report_md),
        ("report_json_path", update.candidate_paths.report_json),
        ("publish_config_path", update.candidate_paths.publish_config),
        ("site_data_path", update.candidate_paths.site_data),
    ):
        lines.append(f"{name}={path.relative_to(root).as_posix()}")
    return lines


def _same_evidence(context: Snapshot, history: Snapshot) -> None:
    fields = (
        "requested_cutoff",
        "effective_cutoff",
        "source_mode",
        "source_kind",
        "source_retrieved_at",
        "source_retrieval_times",
        "source_response_hashes",
        "game_corpus_sha256",
        "included_game_count",
        "included_game_ids",
        "included_game_rows_sha256",
        "game_evidence_exclusions",
        "game_evidence_exclusions_sha256",
        "excluded_lower_division_games",
        "fcs_fallback_team_ids",
        "fcs_population_size",
        "fcs_population_source",
        "combined_source_available_at",
        "source_retrieved_at_contract",
        "historical_likelihood_sha256",
    )
    for field in fields:
        if context.metadata[field] != history.metadata[field]:
            raise ValueError(f"Context/History evidence mismatch: {field}")
    if not context.metadata["valid"] or not history.metadata["valid"]:
        raise ValueError(
            "Both Context and History snapshots must converge and be valid"
        )


def _ranking_signature(snapshot: Snapshot) -> tuple[bytes, bytes]:
    return (
        (snapshot.directory / "rankings.csv").read_bytes(),
        (snapshot.directory / "included_games.csv").read_bytes(),
    )


def _validate_retained_rankings(
    retained: Snapshot,
    candidate: Snapshot,
    retained_pmfs: dict[str, np.ndarray],
    fresh_pmfs: dict[str, np.ndarray],
) -> None:
    retained_rows, fresh_rows = (
        {
            row["team_id"]: row
            for row in _ranking_rows(
                snapshot.directory / "rankings.csv", snapshot.metadata
            )
        }
        for snapshot in (retained, candidate)
    )
    if retained_rows.keys() != fresh_rows.keys() or any(
        retained_rows[team]["rated"] != row["rated"] for team, row in fresh_rows.items()
    ):
        raise ValueError(
            f"{retained.snapshot_id}: retained ranking population or rated status differs"
        )
    for team, row in fresh_rows.items():
        for field in ("eligible_games", "eligible_evidence_count"):
            if retained_rows[team][field] != row[field]:
                raise ValueError(
                    f"{retained.snapshot_id}: retained {field} disagrees with replay for {team}"
                )
    retained_ranks = {team: row["display_rank"] for team, row in retained_rows.items()}
    fresh_ranks = {team: row["display_rank"] for team, row in fresh_rows.items()}
    if retained_ranks == fresh_ranks:
        return
    rated = {team for team, row in fresh_rows.items() if row["rated"]}
    match = parity(
        {team: retained_pmfs[team] for team in fresh_ranks},
        {team: fresh_pmfs[team] for team in fresh_ranks},
        {team: team in rated for team in fresh_ranks},
    )
    ties = {(tie["first"], tie["second"]) for tie in match["numerical_ties"]}
    for first, second in combinations(sorted(rated), 2):
        retained_first = retained_ranks[first] < retained_ranks[second]
        fresh_first = fresh_ranks[first] < fresh_ranks[second]
        if retained_first != fresh_first and (first, second) not in ties:
            raise ValueError(
                f"{retained.snapshot_id}: retained display ranks disagree with replay for {first} and {second}"
            )


def _retained_snapshot(candidate: Snapshot, directory: Path) -> Snapshot:
    """Reuse a retained snapshot after verifying its frozen inputs and replay."""
    if not directory.exists():
        return candidate
    retained = _load_json(directory / "metadata.json")
    variant = candidate.metadata.get("ranking_variant")
    replay_fields = {
        "posterior_pmfs_sha256": "posterior_pmfs.csv",
        "blended_context_posterior_pmfs_sha256": "blended_context_posterior_pmfs.csv",
    }
    # The binary anchored PMFs are transient and only their published transform
    # is available for numerical replay. Context diagnostics contain runtime.
    transient_fields = {
        "source_context_diagnostics_sha256",
        "binary_context_posterior_pmfs_sha256",
    }
    generated_files = {
        "diagnostics.json",
        "rankings.csv",
        "rankings.json",
        *replay_fields.values(),
    }

    def frozen(metadata: dict[str, Any]) -> dict[str, Any]:
        return {
            **{
                key: value
                for key, value in metadata.items()
                if key
                not in replay_fields.keys() | transient_fields | {"artifact_sha256"}
            },
            "artifact_sha256": {
                name: digest
                for name, digest in metadata.get("artifact_sha256", {}).items()
                if name not in generated_files
            },
        }

    retained_snapshot = Snapshot(candidate.snapshot_id, directory, retained)
    if (
        frozen(retained) != frozen(candidate.metadata)
        or (directory / "included_games.csv").read_bytes()
        != (candidate.directory / "included_games.csv").read_bytes()
    ):
        raise ValueError(
            f"Snapshot {candidate.snapshot_id} already exists with different frozen metadata"
        )

    if variant is not None:
        validate_priorless_replay(directory, candidate.directory)
        return retained_snapshot

    if retained["ranking_family"] == "predictive":
        validate_snapshot_convergence(
            retained_snapshot, retained_configuration(retained_snapshot)
        )

    for key, filename in replay_fields.items():
        if key != "posterior_pmfs_sha256" and key not in candidate.metadata:
            continue
        previous = _pmfs(directory / filename)
        current = _pmfs(candidate.directory / filename)
        if key in candidate.metadata and retained.get(key) != posterior_pmfs_sha256(
            previous
        ):
            raise ValueError(
                f"Snapshot {candidate.snapshot_id} retained PMF hash mismatch"
            )
        if previous.keys() != current.keys() or any(
            pmf.shape != current[team].shape
            or not np.allclose(pmf, current[team], atol=1e-8, rtol=0)
            for team, pmf in previous.items()
        ):
            raise ValueError(f"Snapshot {candidate.snapshot_id} PMF replay differs")
        if key == "posterior_pmfs_sha256":
            _validate_retained_rankings(retained_snapshot, candidate, previous, current)
    read_matching_rankings(directory)
    return retained_snapshot


def _configured_snapshot(
    root: Path, config: dict[str, Any], family: str
) -> Path | None:
    slot = config.get("default_publication_slot")
    suffix = {
        "context": "/predictive/context",
        "history": "/predictive/history",
        "performance": "/performance",
        "quality_of_record": "/performance/quality_of_record",
        QUALITY_OF_RESULTS_VARIANT: f"/performance/{QUALITY_OF_RESULTS_DIRECTORY}",
        **{
            f"priorless/{variant}": f"/priorless/{variant}"
            for variant in PERFORMANCE_VARIANTS
        },
    }.get(family)
    if suffix is None:
        raise ValueError(f"Unsupported publication family: {family}")
    for entry in config.get("snapshots", []):
        if entry.get("publication_slot") == slot and entry.get("source", "").endswith(
            suffix
        ):
            return root / entry["source"]
    return None


def _is_publishable_change(
    root: Path,
    config: dict[str, Any],
    context: Snapshot,
    history: Snapshot,
    performance: Snapshot,
    quality_of_record: Snapshot,
    quality_of_results: Snapshot,
    *,
    publication_slot: str,
    publication_status: str,
    priorless: tuple[Snapshot, ...] = (),
) -> bool:
    slot_exists = False
    for entry in config.get("publication_slots", []):
        if isinstance(entry, dict) and entry.get("id") == publication_slot:
            slot_exists = True
            if entry.get("status") != publication_status:
                return True
            break
    if not slot_exists:
        return True
    for family, snapshot in (
        ("context", context),
        ("history", history),
        ("performance", performance),
        ("quality_of_record", quality_of_record),
        ("quality_of_results", quality_of_results),
        *(
            (f"priorless/{snapshot.metadata['ranking_variant']}", snapshot)
            for snapshot in priorless
        ),
    ):
        previous = _configured_snapshot(root, config, family)
        if previous is None or not previous.is_dir():
            return True
        if family == QUALITY_OF_RESULTS_VARIANT:
            previous_metadata = _load_json(previous / "metadata.json")
            if any(
                previous_metadata.get(field) != snapshot.metadata[field]
                for field in ("model", "model_version", "margin_weight")
            ):
                return True
        if family.startswith("priorless/"):
            previous_metadata = _load_json(previous / "metadata.json")
            if any(
                previous_metadata.get(field) != snapshot.metadata.get(field)
                for field in (
                    "model",
                    "prior_policy",
                    "evidence_mode",
                    "margin_weight",
                    "posterior_pmfs_sha256",
                )
            ):
                return True
        if _ranking_signature(snapshot) != (
            (previous / "rankings.csv").read_bytes(),
            (previous / "included_games.csv").read_bytes(),
        ):
            return True
    return False


def _upsert_publication(
    *,
    root: Path,
    config_path: Path,
    context: Snapshot,
    history: Snapshot,
    slot: str,
    label: str,
    performance: Snapshot | None = None,
    quality_of_record: Snapshot | None = None,
    quality_of_results: Snapshot | None = None,
    priorless: tuple[Snapshot, ...] = (),
    official: bool = False,
) -> None:
    config = _load_json(config_path)
    slot_entries = config.get("publication_slots")
    if not isinstance(slot_entries, list):
        raise TypeError(
            "Publish configuration needs explicit publication_slots metadata before updates"
        )
    status = _publication_status(official)
    for entry in slot_entries:
        if isinstance(entry, dict) and entry.get("id") == slot:
            entry["status"] = status
            if status == "official":
                entry.pop("pinned", None)
            break
    else:
        slot_entries.append({"id": slot, "status": status})
    config["publication_slots"] = slot_entries
    retained = [
        entry for entry in config["snapshots"] if entry.get("publication_slot") != slot
    ]
    snapshots = [context, history]
    if performance is not None:
        snapshots.append(performance)
    if quality_of_record is not None:
        snapshots.append(quality_of_record)
    if quality_of_results is not None:
        snapshots.append(quality_of_results)
    for snapshot in (*snapshots, *priorless):
        retained.append(
            {
                "source": snapshot.directory.relative_to(root).as_posix(),
                "display_label": label,
                "publication_slot": slot,
            }
        )
    config["snapshots"] = retained
    config["default_publication_slot"] = slot
    config_path.write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _export_weekly_publication(
    root: Path, config_path: Path, **publication: Any
) -> None:
    """Validate both exports before replacing the current publication files."""
    site_data = root / "site/data"
    site_export = root / "site/api"
    validate_publication_export_destination(site_export)
    with tempfile.TemporaryDirectory(
        prefix=".weekly-export-", dir=config_path.parent
    ) as temp:
        staging = Path(temp)
        staged_config = staging / config_path.name
        original = config_path.read_bytes()
        staged_config.write_bytes(original)
        _upsert_publication(root=root, config_path=staged_config, **publication)

        staged_data, staged_export = staging / "data", staging / "api"
        if site_data.exists():
            shutil.copytree(site_data, staged_data, symlinks=True)
        export = {
            "root": root,
            "config_path": staged_config,
            "output_directory": staged_data,
            "publication_export_directory": staged_export,
        }
        build_site_data(**export)
        first_export = (_tree_hash(staged_data), _tree_hash(staged_export))
        build_site_data(**export)
        if (_tree_hash(staged_data), _tree_hash(staged_export)) != first_export:
            raise ValueError("Website and publication exports are not deterministic")
        if config_path.read_bytes() != original:
            raise ValueError("Publish configuration changed during export")

        validate_publication_export_destination(site_export)
        with ExitStack() as rollback:
            for candidate, target in (
                (staged_data, site_data),
                (staged_export, site_export),
                (staged_config, config_path),
            ):
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    backup = staging / f"previous-{target.name}"
                    target.rename(backup)
                    rollback.callback(backup.rename, target)
                candidate.rename(target)
                rollback.callback(target.rename, candidate)
            rollback.pop_all()


def _rows(snapshot: Snapshot) -> list[dict[str, str]]:
    with (snapshot.directory / "rankings.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        return [row for row in csv.DictReader(handle) if row["subdivision"] == "fbs"]


def _top25(snapshot: Snapshot) -> str:
    return "\n".join(
        f"{row['display_rank']}. {row['team_name']}"
        for row in sorted(
            (row for row in _rows(snapshot) if row["display_rank"] != "NR"),
            key=lambda row: int(row["display_rank"]),
        )[:25]
    )


def _diagnostics(snapshot: Snapshot) -> dict[str, Any]:
    return _load_json(snapshot.directory / "diagnostics.json")


def _performance_differences(
    context: Snapshot, performance: Snapshot
) -> list[dict[str, object]]:
    context_rows = {row["team_id"]: row for row in _rows(context)}
    values = []
    for row in _rows(performance):
        if row["team_id"] not in context_rows or row.get("rated", "True") != "True":
            continue
        context_row = context_rows[row["team_id"]]
        difference = float(row["expected_rank"]) - float(context_row["expected_rank"])
        values.append(
            {
                "team": row["team_name"],
                "performance_expected_rank": float(row["expected_rank"]),
                "context_expected_rank": float(context_row["expected_rank"]),
                "difference": difference,
                "absolute_difference": abs(difference),
            }
        )
    return sorted(
        values,
        key=lambda item: (-float(item["absolute_difference"]), str(item["team"])),
    )[:10]


def _broadest_performance(performance: Snapshot) -> list[dict[str, object]]:
    values = [
        {
            "team": row["team_name"],
            "team_id": row["team_id"],
            "interval_80_width": int(float(row["interval_80_width"])),
            "interval_80": [
                int(float(row["interval_80_low"])),
                int(float(row["interval_80_high"])),
            ],
        }
        for row in _rows(performance)
        if row.get("rated", "True") == "True"
    ]
    return sorted(
        values, key=lambda item: (-int(item["interval_80_width"]), str(item["team"]))
    )[:10]


def _performance_counts(performance: Snapshot) -> dict[str, int]:
    rows = _rows(performance)
    return {
        "rated_count": sum(row.get("rated", "True") == "True" for row in rows),
        "unrated_count": sum(row.get("rated", "True") != "True" for row in rows),
    }


def _newly_rated(performance: Snapshot, previous: list[dict[str, str]]) -> list[str]:
    previous_rated = {row["team_id"] for row in previous if row.get("rated") == "True"}
    return [
        row["team_name"]
        for row in _rows(performance)
        if row.get("rated") == "True" and row["team_id"] not in previous_rated
    ]


def _report(
    context: Snapshot,
    history: Snapshot,
    performance: Snapshot,
    quality_of_record: Snapshot,
    quality_of_results: Snapshot,
    *,
    slot: str,
    label: str,
    corpus: dict[str, int],
    publication_status: str,
) -> dict[str, Any]:
    metadata = context.metadata
    return {
        "season": metadata["season"],
        "publication_slot": slot,
        "display_label": label,
        "publication_status": publication_status,
        "requested_cutoff": metadata["requested_cutoff"],
        "effective_cutoff": metadata["effective_cutoff"],
        "source_retrieved_at": metadata["source_retrieved_at"],
        "source_retrieval_times": metadata["source_retrieval_times"],
        "eligible_game_count": metadata["included_game_count"],
        "game_evidence_exclusions": metadata.get("game_evidence_exclusions", []),
        "excluded_lower_division_games": metadata["excluded_lower_division_games"],
        "fcs_population_size": metadata["fcs_population_size"],
        "fcs_fallback_count": metadata["fcs_fallback_count"],
        "schedule_overlap_count": corpus["overlap_count"],
        "context": {**_diagnostics(context), "top25": _top25(context)},
        "history": {**_diagnostics(history), "top25": _top25(history)},
        "performance": {
            **_diagnostics(performance),
            "top25": _top25(performance),
            **_performance_counts(performance),
            "largest_expected_rank_differences": _performance_differences(
                context, performance
            ),
            "broadest_distributions": _broadest_performance(performance),
        },
        "quality_of_record": {
            **_diagnostics(quality_of_record),
            **_performance_counts(quality_of_record),
            "top25": _top25(quality_of_record),
            "broadest_distributions": _broadest_performance(quality_of_record),
        },
        "quality_of_results": {
            **_diagnostics(quality_of_results),
            **_performance_counts(quality_of_results),
            "top25": _top25(quality_of_results),
            "model_version": quality_of_results.metadata["model_version"],
            "margin_weight": quality_of_results.metadata["margin_weight"],
            "validation": "passed",
        },
        "validation": "passed",
    }


def _publication_comparisons(
    root: Path, config: dict[str, Any], *, current_slot: str | None = None
) -> tuple[list[PublicationComparison], dict[str, Path]]:
    slots = publication_slot_metadata(config)
    comparisons: list[PublicationComparison] = []
    sources: dict[str, Path] = {}
    for entry in config.get("snapshots", []):
        source = root / entry["source"]
        metadata_path = source / "metadata.json"
        if entry["publication_slot"] == current_slot and not metadata_path.is_file():
            continue
        metadata = _load_json(metadata_path)
        status, order, _ = slots[entry["publication_slot"]]
        snapshot_id = str(metadata["snapshot_id"])
        comparisons.append(
            PublicationComparison(
                season=int(metadata["season"]),
                ranking_family=str(metadata["ranking_family"]),
                performance_variant=ranking_variant(metadata),
                prior_family=(
                    str(metadata["prior_family"])
                    if metadata["ranking_family"] == "predictive"
                    else None
                ),
                publication_slot=entry["publication_slot"],
                publication_status=status,
                publication_order=order,
                snapshot_id=snapshot_id,
                display_label=entry["display_label"],
                prior_model_version=(
                    str(metadata.get("prior_model_version"))
                    if metadata["ranking_family"] == "predictive"
                    else None
                ),
                context_prior_model_version=(
                    str(metadata["model_versions"]["context_prior"])
                    if metadata["ranking_family"] == "predictive"
                    and isinstance(metadata.get("model_versions"), dict)
                    and metadata["model_versions"].get("context_prior") is not None
                    else None
                ),
            )
        )
        sources[snapshot_id] = source
    return comparisons, sources


def _previous_rows(
    root: Path,
    config: dict[str, Any],
    family: str,
    *,
    season: int,
    publication_slot: str,
) -> list[dict[str, str]]:
    previous_comparison = _previous_official_comparison(
        root, config, family, season=season, publication_slot=publication_slot
    )
    if previous_comparison is None:
        return []
    _, sources = _publication_comparisons(root, config, current_slot=publication_slot)
    previous = sources[previous_comparison.snapshot_id]
    with (previous / "rankings.csv").open(newline="", encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle) if row["subdivision"] == "fbs"]


def _previous_official_comparison(
    root: Path,
    config: dict[str, Any],
    family: str,
    *,
    season: int,
    publication_slot: str,
) -> PublicationComparison | None:
    comparisons, _ = _publication_comparisons(
        root, config, current_slot=publication_slot
    )
    slot_metadata = publication_slot_metadata(config)
    if publication_slot in slot_metadata:
        status, order, _ = slot_metadata[publication_slot]
    else:
        status, order = "temporary", len(slot_metadata)
    priorless = family.startswith("priorless/")
    ranking_family = (
        "priorless"
        if priorless
        else "performance"
        if family
        in {"performance", "quality_of_play", "quality_of_record", "quality_of_results"}
        else "predictive"
    )
    prior_family = family if ranking_family == "predictive" else None
    current = PublicationComparison(
        season=season,
        ranking_family=ranking_family,
        prior_family=prior_family,
        performance_variant=(
            family.split("/", 1)[1]
            if priorless
            else family
            if family in {"quality_of_record", "quality_of_results"}
            else "quality_of_play"
        )
        if ranking_family != "predictive"
        else None,
        publication_slot=publication_slot,
        publication_status=status,
        publication_order=order,
        snapshot_id=f"candidate:{publication_slot}:{ranking_family}:{prior_family}",
        display_label=publication_slot,
    )
    previous = resolve_previous_official(current, comparisons)
    if previous is not None or not comparisons or ranking_family != "predictive":
        return previous

    # A caller may be preparing a report against a legacy configuration that
    # predates explicit prior-version metadata.  If the configured family has
    # exactly one lineage, use it; mixed Context 1.2/1.3 configurations remain
    # fail-closed and require an explicit candidate version.
    family_comparisons = [
        comparison
        for comparison in comparisons
        if comparison.ranking_family == ranking_family
        and comparison.prior_family == prior_family
    ]
    if prior_family == "context":
        versions = {comparison.prior_model_version for comparison in family_comparisons}
        if len(versions) == 1:
            current = replace(current, prior_model_version=next(iter(versions)))
    else:
        versions = {
            comparison.context_prior_model_version for comparison in family_comparisons
        }
        if len(versions) == 1:
            current = replace(
                current,
                context_prior_model_version=next(iter(versions)),
            )
    return resolve_previous_official(current, comparisons)


def _movement(
    current: Snapshot, previous: list[dict[str, str]]
) -> list[dict[str, object]]:
    old = {row["team_id"]: int(row["display_rank"]) for row in previous}
    changes = []
    for row in _rows(current):
        if row["team_id"] in old:
            delta = old[row["team_id"]] - int(row["display_rank"])
            changes.append({"team": row["team_name"], "rank_change": delta})
    return sorted(
        changes, key=lambda item: (-abs(int(item["rank_change"])), str(item["team"]))
    )[:10]


def _disagreements(context: Snapshot, history: Snapshot) -> list[dict[str, object]]:
    history_ranks = {row["team_id"]: int(row["display_rank"]) for row in _rows(history)}
    values = [
        {
            "team": row["team_name"],
            "context_rank": int(row["display_rank"]),
            "history_rank": history_ranks[row["team_id"]],
            "difference": abs(int(row["display_rank"]) - history_ranks[row["team_id"]]),
        }
        for row in _rows(context)
        if row["team_id"] in history_ranks
    ]
    return sorted(
        values, key=lambda item: (-int(item["difference"]), str(item["team"]))
    )[:10]


def render_review_markdown(report: dict[str, Any]) -> str:
    newly_rated = report["newly_rated_teams"]
    newly_rated_summary = f"{len(newly_rated)} teams"
    if newly_rated:
        preview = ", ".join(newly_rated[:20])
        newly_rated_summary += f": {preview}"
        if len(newly_rated) > 20:
            newly_rated_summary += ", …"

    def section(name: str, values: dict[str, Any]) -> str:
        runtime = values.get("runtime_seconds")
        runtime_text = f" · runtime: `{runtime:.2f}s`" if runtime is not None else ""
        return (
            f"## {name}\n\n"
            f"Converged: `{values['converged']}` · iterations: `{values['iterations']}`{runtime_text}\n\n"
            f"### Top 25\n\n{values['top25']}\n"
        )

    return (
        "# GippyRank weekly publication candidate\n\n"
        f"- Publication slot: `{report['publication_slot']}` ({report['display_label']})\n"
        f"- Publication status: `{report['publication_status'].title() if report['publication_status'] == 'official' else 'Interim'}`\n"
        f"- Acquisition/effective cutoff: `{report['source_retrieved_at']}` / `{report['effective_cutoff']}`\n"
        f"- Source retrieval times: FBS `{report['source_retrieval_times'].get('fbs')}`; FCS `{report['source_retrieval_times'].get('fcs')}`\n"
        f"- Eligible games: `{report['eligible_game_count']}`; lower-division excluded: `{report['excluded_lower_division_games']}`\n"
        f"- Completed-game evidence exclusions: `{len(report.get('game_evidence_exclusions', []))}`\n"
        f"- Newly eligible games since previous publication: `{report['new_eligible_game_count']}`\n"
        f"- FCS population/fallbacks: `{report['fcs_population_size']}` / `{report['fcs_fallback_count']}`\n"
        "- Validation: `passed` (shared cutoff, corpus, and eligible game set)\n\n"
        + section("Context", report["context"])
        + "\n"
        + section("History", report["history"])
        + "\n## Quality of Play\n\n"
        + f"Rated teams: `{report['performance']['rated_count']}` · unrated/NR teams: `{report['performance']['unrated_count']}` · "
        + f"transformation runtime: `{report['performance']['transformation_runtime_seconds']:.4f}s`\n\n"
        + "### Top 25\n\n"
        + report["performance"]["top25"]
        + "\n\n"
        + "### Largest Quality of Play / Predictive Context expected-rank differences\n\n"
        + "\n".join(
            f"- {item['team']}: Quality of Play {item['performance_expected_rank']:.1f}, Context {item['context_expected_rank']:.1f} (Δ {item['difference']:+.1f})"
            for item in report["performance"]["largest_expected_rank_differences"]
        )
        + "\n\n### Broadest Quality of Play distributions\n\n"
        + "\n".join(
            f"- {item['team']}: 80% interval {item['interval_80'][0]}–{item['interval_80'][1]} ({item['interval_80_width']} ranks)"
            for item in report["performance"]["broadest_distributions"]
        )
        + "\n\n### Newly rated teams\n\n"
        + newly_rated_summary
        + (
            "\n"
            + section("Quality of Record", report["quality_of_record"])
            + f"\nRated teams: `{report['quality_of_record']['rated_count']}` · unrated/NR teams: `{report['quality_of_record']['unrated_count']}`\n"
            if "quality_of_record" in report
            else ""
        )
        + (
            "\n"
            + section("Quality of Results", report["quality_of_results"])
            + f"\nλ: `{report['quality_of_results']['margin_weight']:.2f}` · validation: `{report['quality_of_results']['validation']}` · rated teams: `{report['quality_of_results']['rated_count']}` · unrated/NR teams: `{report['quality_of_results']['unrated_count']}`\n"
            + f"Previous comparable official publication: `{report['quality_of_results'].get('movement_baseline') or 'none'}`\n"
            if "quality_of_results" in report
            else ""
        )
        + "".join(
            "\n"
            + section(f"Priorless {PERFORMANCE_VARIANTS[variant]}", details)
            + f"\nEvidence: `{details['evidence_mode']}` · rated teams: `{details['rated_count']}` · "
            + f"previous comparable official publication: `{details.get('movement_baseline') or 'none'}`\n"
            for variant, details in report.get("priorless", {}).items()
        )
        + "\n## Review diagnostics\n\n"
        + "### Completed-game evidence exclusions\n\n"
        + (
            "No suspicious or replaced completed-game records were excluded.\n\n"
            if not report.get("game_evidence_exclusions")
            else "\n".join(
                f"- Game `{item['game_id']}`: {item['reason']}"
                + (
                    f"; replacement ID(s): {', '.join(item['replacement_game_ids'])}"
                    if item.get("replacement_game_ids")
                    else ""
                )
                + (
                    "; investigation required"
                    if item.get("investigation_required")
                    else ""
                )
                for item in report["game_evidence_exclusions"]
            )
            + "\n\n"
        )
        + f"### Context biggest movers (vs {report.get('context_movement_baseline') or 'no earlier official baseline'})\n\n"
        + "\n".join(
            f"- {item['team']}: {item['rank_change']:+d} display ranks"
            for item in report["context_movers"]
        )
        + f"\n\n### History biggest movers (vs {report.get('history_movement_baseline') or 'no earlier official baseline'})\n\n"
        + "\n".join(
            f"- {item['team']}: {item['rank_change']:+d} display ranks"
            for item in report["history_movers"]
        )
        + "\n\n### Largest Context/History disagreements\n\n"
        + "\n".join(
            f"- {item['team']}: Context {item['context_rank']}, History {item['history_rank']} (Δ {item['difference']})"
            for item in report["h_c_disagreements"]
        )
        + "\n"
    )


def refresh_frozen_weekly_report(
    *,
    root: Path,
    season: int,
    publication_slot: str,
    context_snapshot: Path,
    history_snapshot: Path,
    performance_snapshot: Path,
    quality_of_record_snapshot: Path | None = None,
) -> dict[str, Any]:
    """Refresh a committed report from already-materialized snapshots only.

    This is intentionally separate from ``prepare_weekly_update``: report
    lineage can change after a retrospective publication is added, while the
    current-season corpus and the frozen weekly posterior must not be rebuilt.
    """
    config = _load_json(root / "site/publish_config.json")
    report_path = root / "data/processed/weekly_updates" / f"{publication_slot}.json"
    report_md_path = report_path.with_suffix(".md")
    report = _load_json(report_path)
    if report.get("publication_slot") != publication_slot:
        raise ValueError(
            f"{report_path}: report publication slot does not match request"
        )

    def load_snapshot(path: Path) -> Snapshot:
        metadata = _load_json(path / "metadata.json")
        if int(metadata["season"]) != season:
            raise ValueError(f"{path}: snapshot season does not match report request")
        return Snapshot(str(metadata["snapshot_id"]), path, metadata)

    context = load_snapshot(context_snapshot)
    history = load_snapshot(history_snapshot)
    performance = load_snapshot(performance_snapshot)
    _same_evidence(context, history)
    if context.metadata.get("snapshot_type") != "weekly":
        raise ValueError(
            f"{context_snapshot}: report refresh requires a weekly snapshot"
        )

    previous_context = _previous_rows(
        root, config, "context", season=season, publication_slot=publication_slot
    )
    previous_history = _previous_rows(
        root, config, "history", season=season, publication_slot=publication_slot
    )
    previous_performance = _previous_rows(
        root, config, "performance", season=season, publication_slot=publication_slot
    )
    context_baseline = _previous_official_comparison(
        root, config, "context", season=season, publication_slot=publication_slot
    )
    history_baseline = _previous_official_comparison(
        root, config, "history", season=season, publication_slot=publication_slot
    )

    report.update(
        {
            "season": context.metadata["season"],
            "requested_cutoff": context.metadata["requested_cutoff"],
            "effective_cutoff": context.metadata["effective_cutoff"],
            "source_retrieved_at": context.metadata["source_retrieved_at"],
            "source_retrieval_times": context.metadata["source_retrieval_times"],
            "eligible_game_count": context.metadata["included_game_count"],
            "excluded_lower_division_games": context.metadata[
                "excluded_lower_division_games"
            ],
            "fcs_population_size": context.metadata["fcs_population_size"],
            "fcs_fallback_count": context.metadata["fcs_fallback_count"],
            "context": {**_diagnostics(context), "top25": _top25(context)},
            "history": {**_diagnostics(history), "top25": _top25(history)},
            "performance": {
                **_diagnostics(performance),
                "top25": _top25(performance),
                **_performance_counts(performance),
                "largest_expected_rank_differences": _performance_differences(
                    context, performance
                ),
                "broadest_distributions": _broadest_performance(performance),
            },
            "context_movement_baseline": (
                context_baseline.display_label if context_baseline else None
            ),
            "history_movement_baseline": (
                history_baseline.display_label if history_baseline else None
            ),
            "context_movers": _movement(context, previous_context),
            "history_movers": _movement(history, previous_history),
            "h_c_disagreements": _disagreements(context, history),
            "newly_rated_teams": _newly_rated(performance, previous_performance),
        }
    )
    if context_baseline is None:
        report["new_eligible_game_count"] = len(context.metadata["included_game_ids"])
    else:
        _, sources = _publication_comparisons(root, config)
        previous_path = sources[context_baseline.snapshot_id]
        with (previous_path / "included_games.csv").open(
            newline="", encoding="utf-8"
        ) as handle:
            previous_ids = {row["id"] for row in csv.DictReader(handle)}
        report["new_eligible_game_count"] = len(
            set(context.metadata["included_game_ids"]) - previous_ids
        )

    if quality_of_record_snapshot is not None:
        quality_of_record = load_snapshot(quality_of_record_snapshot)
        validate_quality_of_record_against_context(
            context, quality_of_record, root=root
        )
        report["quality_of_record"] = {
            **_diagnostics(quality_of_record),
            **_performance_counts(quality_of_record),
            "top25": _top25(quality_of_record),
        }
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report_md_path.write_text(render_review_markdown(report), encoding="utf-8")
    return report


def prepare_weekly_update(
    *,
    season: int,
    root: Path | None = None,
    display_label: str | None = None,
    publication_slot: str | None = None,
    retrieved_at: datetime | None = None,
    official: bool = False,
) -> WeeklyUpdate:
    """Fetch, infer, validate, and prepare static publication data atomically.

    Git branch and pull-request operations intentionally belong to the Action,
    not this reusable local orchestration function.
    """
    root = _root() if root is None else root
    acquisition = fetch_current_season(
        season=season, root=root, retrieved_at=retrieved_at
    )
    corpus = update_processed_game_corpus(
        root=root, season=season, schedules=acquisition.schedules
    )
    requested = acquisition.retrieved_at
    slot = _validate_slot(season, publication_slot or _automatic_slot(season, requested))
    label = display_label.strip() if display_label else _label(requested)
    if not label:
        raise ValueError("display_label must not be blank when supplied")
    publication_status = _publication_status(official)
    config_path = root / "site/publish_config.json"
    config = _load_json(config_path)

    def priorless_review(snapshots: tuple[Snapshot, ...]) -> dict[str, Any]:
        result = {}
        for snapshot in snapshots:
            variant = snapshot.metadata["ranking_variant"]
            baseline = _previous_official_comparison(
                root,
                config,
                f"priorless/{variant}",
                season=season,
                publication_slot=slot,
            )
            result[variant] = {
                **_diagnostics(snapshot),
                **_performance_counts(snapshot),
                "top25": _top25(snapshot),
                "evidence_mode": snapshot.metadata["evidence_mode"],
                "movement_baseline": baseline.display_label if baseline else None,
            }
        return result

    with tempfile.TemporaryDirectory(prefix="gippyrank-weekly-", dir=root) as temp:
        temporary = Path(temp)
        common = {
            "season": season,
            "cutoff": requested,
            "snapshot_type": "weekly",
            "root": root,
            "output_root": temporary,
            "generation_timestamp": requested,
        }
        snapshot_root = root / "data/processed/snapshots"

        def destination(snapshot: Snapshot) -> Path:
            return snapshot_root / snapshot.directory.relative_to(temporary)

        staged_context = build_snapshot(prior_family="context", **common)
        staged_history = build_snapshot(prior_family="history", **common)
        _same_evidence(staged_context, staged_history)
        final_context_path = destination(staged_context)
        context = _retained_snapshot(staged_context, final_context_path)
        history = _retained_snapshot(staged_history, destination(staged_history))
        performance = build_performance_snapshot(
            context,
            root=root,
            output_root=temporary,
            source_context_path=final_context_path,
            generation_timestamp=requested,
        )
        quality_of_record = build_quality_of_record_snapshot(
            context,
            root=root,
            output_root=temporary,
            source_context_path=final_context_path,
            generation_timestamp=requested,
        )
        quality_of_results = build_quality_of_results_snapshot(
            context,
            root=root,
            output_root=temporary,
            source_context_path=final_context_path,
            generation_timestamp=requested,
        )
        priorless = build_priorless_snapshots(
            context,
            root=root,
            output_root=temporary,
            source_context_path=final_context_path,
            generation_timestamp=requested,
        )
        performance, quality_of_record, quality_of_results, *retained_priorless = [
            _retained_snapshot(snapshot, destination(snapshot))
            for snapshot in (
                performance,
                quality_of_record,
                quality_of_results,
                *priorless,
            )
        ]
        priorless = tuple(retained_priorless)
        validate_performance_against_context(context, performance)
        validate_quality_of_record_against_context(
            context, quality_of_record, root=root
        )
        validate_quality_of_results_against_context(
            context,
            quality_of_results,
            root=root,
            source_context_path=final_context_path,
            require_current=True,
        )
        for snapshot in priorless:
            validate_priorless_against_context(
                context, snapshot, root=root, source_context_path=final_context_path
            )
        report = _report(
            context,
            history,
            performance,
            quality_of_record,
            quality_of_results,
            slot=slot,
            label=label,
            corpus=corpus,
            publication_status=publication_status,
        )
        report["priorless"] = priorless_review(priorless)
        previous_context = _previous_rows(
            root, config, "context", season=season, publication_slot=slot
        )
        previous_history = _previous_rows(
            root, config, "history", season=season, publication_slot=slot
        )
        previous_performance = _previous_rows(
            root, config, "performance", season=season, publication_slot=slot
        )
        context_baseline = _previous_official_comparison(
            root, config, "context", season=season, publication_slot=slot
        )
        history_baseline = _previous_official_comparison(
            root, config, "history", season=season, publication_slot=slot
        )
        report["context_movement_baseline"] = (
            context_baseline.display_label if context_baseline else None
        )
        report["history_movement_baseline"] = (
            history_baseline.display_label if history_baseline else None
        )
        previous_games = _configured_snapshot(root, config, "context")
        previous_ids: set[str] = set()
        if previous_games is not None and previous_games.exists():
            with (previous_games / "included_games.csv").open(
                newline="", encoding="utf-8"
            ) as handle:
                previous_ids = {row["id"] for row in csv.DictReader(handle)}
        report["new_eligible_game_count"] = len(
            set(context.metadata["included_game_ids"]) - previous_ids
        )
        report["context_movers"] = _movement(context, previous_context)
        report["history_movers"] = _movement(history, previous_history)
        report["h_c_disagreements"] = _disagreements(context, history)
        report["newly_rated_teams"] = _newly_rated(performance, previous_performance)
        if not _is_publishable_change(
            root,
            config,
            context,
            history,
            performance,
            quality_of_record,
            quality_of_results,
            publication_slot=slot,
            publication_status=publication_status,
            priorless=priorless,
        ):
            effective = datetime.fromisoformat(
                str(context.metadata["effective_cutoff"])
            )
            return WeeklyUpdate(
                season,
                slot,
                label,
                requested,
                effective,
                context,
                history,
                performance,
                quality_of_record,
                quality_of_results,
                corpus,
                False,
                report,
                priorless=priorless,
            )
        # Install only missing directories after the entire bundle passes preflight.
        # Moving a parent also installs its staged children.
        for candidate in (
            context,
            history,
            performance,
            quality_of_record,
            quality_of_results,
            *priorless,
        ):
            if not candidate.directory.is_relative_to(temporary):
                continue
            final = destination(candidate)
            if not final.exists():
                final.parent.mkdir(parents=True, exist_ok=True)
                candidate.directory.rename(final)
        (
            context,
            history,
            performance,
            quality_of_record,
            quality_of_results,
            *installed_priorless,
        ) = [
            replace(snapshot, directory=destination(snapshot))
            if snapshot.directory.is_relative_to(temporary)
            else snapshot
            for snapshot in (
                context,
                history,
                performance,
                quality_of_record,
                quality_of_results,
                *priorless,
            )
        ]
        priorless = tuple(installed_priorless)
        priorless_final = priorless[0].directory.parent
    _export_weekly_publication(
        root=root,
        config_path=config_path,
        context=context,
        history=history,
        performance=performance,
        quality_of_record=quality_of_record,
        quality_of_results=quality_of_results,
        priorless=priorless,
        slot=slot,
        label=label,
        official=official,
    )
    report = _report(
        context,
        history,
        performance,
        quality_of_record,
        quality_of_results,
        slot=slot,
        label=label,
        corpus=corpus,
        publication_status=publication_status,
    )
    report["priorless"] = priorless_review(priorless)
    results_baseline = _previous_official_comparison(
        root, config, "quality_of_results", season=season, publication_slot=slot
    )
    report["quality_of_results"]["movement_baseline"] = (
        results_baseline.display_label if results_baseline else None
    )
    report["new_eligible_game_count"] = len(
        set(context.metadata["included_game_ids"]) - previous_ids
    )
    report["context_movers"] = _movement(context, previous_context)
    report["history_movers"] = _movement(history, previous_history)
    report["h_c_disagreements"] = _disagreements(context, history)
    report["newly_rated_teams"] = _newly_rated(performance, previous_performance)
    context_baseline = _previous_official_comparison(
        root, config, "context", season=season, publication_slot=slot
    )
    history_baseline = _previous_official_comparison(
        root, config, "history", season=season, publication_slot=slot
    )
    report["context_movement_baseline"] = (
        context_baseline.display_label if context_baseline else None
    )
    report["history_movement_baseline"] = (
        history_baseline.display_label if history_baseline else None
    )
    report_dir = root / "data/processed/weekly_updates"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / f"{slot}.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (report_dir / f"{slot}.md").write_text(
        render_review_markdown(report), encoding="utf-8"
    )
    effective = datetime.fromisoformat(str(context.metadata["effective_cutoff"]))
    candidate_paths = PublicationCandidatePaths(
        fbs_schedule=root / "data/raw/cfbd/games" / f"{season}.json",
        fbs_provenance=root / "data/raw/cfbd/games" / f"{season}.json.provenance.json",
        fcs_schedule=root / "data/raw/cfbd/games" / f"{season}-fcs.json",
        fcs_provenance=root
        / "data/raw/cfbd/games"
        / f"{season}-fcs.json.provenance.json",
        processed_games=root / "data/processed/cfbd/games.csv",
        context_snapshot=context.directory,
        history_snapshot=history.directory,
        performance_snapshot=performance.directory,
        quality_of_record_snapshot=quality_of_record.directory,
        quality_of_results_snapshot=quality_of_results.directory,
        priorless_snapshots=priorless_final,
        report_md=report_dir / f"{slot}.md",
        report_json=report_dir / f"{slot}.json",
        publish_config=config_path,
        site_data=root / "site/data",
    )
    return WeeklyUpdate(
        season,
        slot,
        label,
        requested,
        effective,
        context,
        history,
        performance,
        quality_of_record,
        quality_of_results,
        corpus,
        True,
        report,
        candidate_paths,
        priorless=priorless,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare a reviewed weekly GippyRank update"
    )
    parser.add_argument("--season", type=int, required=True)
    parser.add_argument("--display-label")
    parser.add_argument("--publication-slot")
    parser.add_argument(
        "--official",
        action="store_true",
        help="Mark the generated publication slot as Official (default: Interim)",
    )
    parser.add_argument("--github-output", type=Path)
    parser.add_argument("--github-summary", type=Path)
    args = parser.parse_args()
    root = _root()
    update = prepare_weekly_update(
        season=args.season,
        root=root,
        display_label=args.display_label,
        publication_slot=args.publication_slot,
        official=args.official,
    )
    result = {
        "published": update.published,
        "publication_slot": update.publication_slot,
        "report": update.report,
    }
    if args.github_output:
        args.github_output.write_text(
            "\n".join(_github_output_lines(update, root=root)) + "\n", encoding="utf-8"
        )
    if args.github_summary:
        args.github_summary.write_text(
            render_review_markdown(update.report), encoding="utf-8"
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
