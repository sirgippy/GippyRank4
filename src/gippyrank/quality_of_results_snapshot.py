"""Standalone, validated Quality of Results snapshots from frozen Context inputs."""

from __future__ import annotations

import json
import math
import shutil
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from gippyrank.artifact_hashes import posterior_pmfs_sha256
from gippyrank.methodology import (
    PERFORMANCE_SCHEMA_VERSION,
    SUPPORTED_ARTIFACT_MODEL_VERSIONS,
    SUPPORTED_ARTIFACT_SCHEMA_VERSIONS,
)
from gippyrank.performance_snapshot import (
    PERFORMANCE_METHOD,
    _logical_snapshot_id,
    strip_context_prior,
    validate_context_source,
    validate_performance_against_context,
)
from gippyrank.performance_v1 import evidence_counts
from gippyrank.posterior.engine import Game, LikelihoodV1, Team
from gippyrank.posterior.snapshots import (
    Snapshot,
    _read_included_game_rows,
    load_teams,
    sha256,
)
from gippyrank.quality_of_results import (
    CURRENT_QUALITY_OF_RESULTS,
    QUALITY_OF_RESULTS_DIRECTORY,
    QUALITY_OF_RESULTS_EVIDENCE_MODE,
    QUALITY_OF_RESULTS_METHODOLOGIES,
    QUALITY_OF_RESULTS_VARIANT,
    QualityOfResultsMethodology,
    infer_quality_of_results,
)
from gippyrank.snapshot_artifacts import (
    INFERENCE_ENGINE,
    PMF_TOLERANCE,
    SnapshotValidationError,
    artifact_hashes,
    as_snapshot,
    frozen_evidence_metadata,
    game_evidence_identity,
    load_context_evidence,
    load_source_likelihood,
    read_json,
    read_pmfs,
    relative_or_absolute,
    require,
    retained_configuration,
    summarize_rankings,
    validate_configuration,
    validate_convergence,
    validate_decisive_games,
    validate_pmfs,
    validate_ranking_artifacts,
    validated_pmf,
    write_json,
    write_pmfs,
    write_ranking_artifacts,
)

_FILES = (
    "included_games.csv",
    "posterior_pmfs.csv",
    "blended_context_posterior_pmfs.csv",
    "rankings.csv",
    "rankings.json",
    "diagnostics.json",
)


@dataclass(frozen=True)
class _Source:
    snapshot: Snapshot
    identity: dict[str, Any]
    teams: list[Team]
    games: list[Game]
    rows: list[dict[str, str]]
    rankings: dict[str, dict[str, str]]
    prior_path: Path
    likelihood: LikelihoodV1
    counts: dict[str, int]


def _load_source(
    source_context: Snapshot | Path,
    root: Path,
) -> _Source:
    context = as_snapshot(source_context)
    require(
        context.metadata == read_json(context.directory / "metadata.json"),
        "Context metadata differs from its frozen artifact",
    )
    prior_path = validate_context_source(context, root)
    source = dict(context.metadata)
    require(
        isinstance(source["snapshot_id"], str)
        and bool(source["snapshot_id"])
        and source["snapshot_id"] not in {".", ".."}
        and "/" not in source["snapshot_id"]
        and "\\" not in source["snapshot_id"],
        "Invalid Context snapshot identity",
    )
    require(
        source.get("schema_version") in SUPPORTED_ARTIFACT_SCHEMA_VERSIONS["snapshot"]
        and source["prior_model_version"]
        in SUPPORTED_ARTIFACT_MODEL_VERSIONS["context_prior"],
        "Unsupported Context schema or prior version",
    )
    require(
        int(source["included_game_count"]) > 0,
        "Quality of Results requires eligible games",
    )
    config = retained_configuration(context)
    validate_configuration(config)
    source_diagnostics = read_json(context.directory / "diagnostics.json")
    validate_convergence(source_diagnostics, config)
    require(
        source_diagnostics.get("converged") is True
        and source_diagnostics.get("inference") == INFERENCE_ENGINE,
        "Source Context inference did not converge",
    )
    teams, team_rows, _ = load_teams(
        root, int(source["season"]), "context", str(source["prior_model_version"])
    )
    require(
        len(teams) == len({team.team_id for team in teams}), "Duplicate prior team IDs"
    )
    # Team construction has historical normalization semantics. Validate the
    # serialized prior first as well, without relaxing the snapshot PMF tolerance.
    for row in team_rows.values():
        validated_pmf(json.loads(row["pmf"]), f"Frozen prior {row['team_id']}")
    games, rows, rankings, frozen_config = load_context_evidence(
        context, teams, team_rows
    )
    require(frozen_config == config, "Frozen inference configuration mismatch")
    evidence = game_evidence_identity(rows)
    identities = {
        "included_game_rows_sha256": evidence["included_game_rows_sha256"],
        "included_game_ids_sha256": evidence["included_game_ids_sha256"],
        "prior_pmfs_sha256": posterior_pmfs_sha256(
            {team.team_id: team.prior for team in teams}
        ),
        "posterior_inference_configuration": config,
    }
    # Legacy Context snapshots predate these four fields. Derive all four only
    # for that older contract; partially missing modern identities fail closed.
    legacy = not (identities.keys() & source.keys()) and source.get(
        "source_retrieved_at_contract"
    ) in {"legacy_first_response", "legacy_unverified_availability"}
    for field, expected in identities.items():
        require(
            legacy or source.get(field) == expected, f"Frozen Context {field} mismatch"
        )
        source[field] = expected
    validate_decisive_games(rows)
    context_pmfs = read_pmfs(context.directory / "posterior_pmfs.csv")
    validate_pmfs(context_pmfs, teams, "Context posterior")
    require(
        posterior_pmfs_sha256(context_pmfs) == source.get("posterior_pmfs_sha256"),
        "Context posterior PMF hash mismatch",
    )
    likelihood = load_source_likelihood(source, root)
    require(
        math.isfinite(likelihood.scale)
        and math.isfinite(likelihood.degrees_of_freedom),
        "Invalid likelihood parameters",
    )
    return _Source(
        context,
        source,
        teams,
        games,
        rows,
        rankings,
        prior_path,
        likelihood,
        evidence_counts(teams, games),
    )


def _declaration(
    source: _Source,
    root: Path,
    methodology: QualityOfResultsMethodology,
    source_context_path: Path | None,
) -> dict[str, Any]:
    snapshot = source.snapshot
    _, base = _logical_snapshot_id(snapshot.snapshot_id)
    return {
        **frozen_evidence_metadata(source.identity),
        **{
            key: source.identity[key]
            for key in (
                "prior_artifact_sha256",
                "prior_model_version",
                "prior_pmfs_sha256",
            )
        },
        "schema_version": PERFORMANCE_SCHEMA_VERSION,
        "snapshot_id": f"{base}{methodology.snapshot_suffix}",
        "ranking_family": "performance",
        "performance_variant": QUALITY_OF_RESULTS_VARIANT,
        "model": methodology.model,
        "model_version": methodology.version,
        "margin_weight": methodology.margin_weight,
        "evidence_mode": QUALITY_OF_RESULTS_EVIDENCE_MODE,
        "method": PERFORMANCE_METHOD,
        "anchor_family": "context",
        "source_context_snapshot_id": snapshot.snapshot_id,
        "source_context_path": relative_or_absolute(
            source_context_path or snapshot.directory, root
        ),
        "source_context_metadata_sha256": sha256(snapshot.directory / "metadata.json"),
        "source_context_diagnostics_sha256": sha256(
            snapshot.directory / "diagnostics.json"
        ),
        "prior_artifact_path": relative_or_absolute(source.prior_path, root),
        "display_statistic": "expected_rank_rated_only",
        "rank_count": len(
            next(team.prior for team in source.teams if team.subdivision == "fbs")
        ),
        "rated_count": sum(source.counts[team_id] > 0 for team_id in source.rankings),
        "unrated_count": sum(
            source.counts[team_id] == 0 for team_id in source.rankings
        ),
        "valid": True,
    }


def validate_quality_of_results_against_context(
    context: Snapshot | Path,
    quality_of_results: Snapshot | Path,
    *,
    root: Path,
    source_context_path: Path | None = None,
    require_current: bool = False,
) -> None:
    """Validate retained output and its frozen source without rerunning inference.

    Both the blended network PMFs and stripped FBS PMFs are retained, allowing the
    ratio, evidence counts, and complete ranking representations to be checked.
    """
    output = as_snapshot(quality_of_results)
    metadata, directory = output.metadata, output.directory
    require(metadata.get("valid") is True, "Output snapshot is not valid")
    require(
        metadata == read_json(directory / "metadata.json"),
        "Output metadata artifact mismatch",
    )
    model = metadata.get("model")
    methodology = (
        QUALITY_OF_RESULTS_METHODOLOGIES.get(model) if isinstance(model, str) else None
    )
    if methodology is None:
        raise SnapshotValidationError("Quality of Results model mismatch")
    require(
        not require_current or methodology == CURRENT_QUALITY_OF_RESULTS,
        f"Publication requires {CURRENT_QUALITY_OF_RESULTS.model}, found {model}",
    )
    source = _load_source(context, root)
    validate_performance_against_context(source.snapshot, output)
    for field, expected in _declaration(
        source, root, methodology, source_context_path
    ).items():
        require(metadata.get(field) == expected, f"Quality of Results {field} mismatch")
    require(output.snapshot_id == metadata["snapshot_id"], "Snapshot identity mismatch")
    generation = datetime.fromisoformat(metadata["generation_timestamp"])
    require(generation.tzinfo is not None, "Generation timestamp must have a timezone")
    hashes = metadata.get("artifact_sha256")
    require(
        isinstance(hashes, dict) and set(hashes) == set(_FILES),
        "Artifact inventory mismatch",
    )
    for name in _FILES:
        require(
            sha256(directory / name) == hashes[name], f"Artifact hash mismatch: {name}"
        )
    require(
        _read_included_game_rows(directory / "included_games.csv") == source.rows,
        "Quality of Results frozen game artifact mismatch",
    )
    pmfs = read_pmfs(directory / "posterior_pmfs.csv")
    blended = read_pmfs(directory / "blended_context_posterior_pmfs.csv")
    validate_pmfs(
        pmfs,
        [team for team in source.teams if team.subdivision == "fbs"],
        "Performance",
    )
    validate_pmfs(blended, source.teams, "Blended Context")
    for field, values in (
        ("posterior_pmfs_sha256", pmfs),
        ("blended_context_posterior_pmfs_sha256", blended),
    ):
        require(
            posterior_pmfs_sha256(values) == metadata.get(field), f"{field} mismatch"
        )
    for team in source.teams:
        if team.subdivision != "fbs":
            continue
        expected = (
            strip_context_prior(blended[team.team_id], team.prior)
            if source.counts[team.team_id]
            else np.full(len(team.prior), 1 / len(team.prior))
        )
        require(
            np.allclose(pmfs[team.team_id], expected, atol=PMF_TOLERANCE, rtol=0),
            f"Prior stripping mismatch: {team.team_id}",
        )
    validate_ranking_artifacts(
        directory, summarize_rankings(source.rankings, source.counts, pmfs)
    )
    diagnostics = read_json(directory / "diagnostics.json")
    config = source.identity["posterior_inference_configuration"]
    require(
        diagnostics.get("inference") == INFERENCE_ENGINE
        and diagnostics.get("model") == methodology.model
        and diagnostics.get("margin_weight") == methodology.margin_weight
        and diagnostics.get("converged") is True,
        "Quality of Results inference identity or convergence mismatch",
    )
    validate_convergence(diagnostics, config)
    require(
        diagnostics.get("raw_game_factor_count") == len(source.games)
        and diagnostics.get("unique_pair_factor_count")
        == len({tuple(sorted((game.home_id, game.away_id))) for game in source.games})
        and diagnostics.get("eligible_game_counts") == source.counts,
        "Inference game counts mismatch",
    )
    runtime = diagnostics.get("runtime_seconds")
    require(
        type(runtime) in (int, float) and math.isfinite(runtime) and runtime >= 0,
        "Invalid inference runtime",
    )


def build_quality_of_results_snapshot(
    source_context: Snapshot | Path,
    *,
    root: Path,
    output_root: Path | None = None,
    source_context_path: Path | None = None,
    generation_timestamp: datetime | None = None,
) -> Snapshot:
    """Generate and validate a snapshot from frozen evidence at the production weight."""
    started = time.perf_counter()
    source = _load_source(source_context, root)
    methodology = CURRENT_QUALITY_OF_RESULTS
    metadata = _declaration(source, root, methodology, source_context_path)
    _, base = _logical_snapshot_id(source.snapshot.snapshot_id)
    output_root = (
        output_root if output_root is not None else root / "data/processed/snapshots"
    )
    directory = (
        output_root
        / str(metadata["season"])
        / base
        / "performance"
        / QUALITY_OF_RESULTS_DIRECTORY
    )
    if directory.exists():
        raise FileExistsError(f"Refusing to overwrite retained snapshot: {directory}")
    config = source.identity["posterior_inference_configuration"]
    result = infer_quality_of_results(
        source.teams,
        source.games,
        source.likelihood,
        margin_weight=methodology.margin_weight,
        max_iterations=config["max_iterations"],
        tolerance=config["tolerance"],
        damping=config["damping"],
    )
    require(
        result.margin_weight == methodology.margin_weight,
        "Inference weight mismatch",
    )
    require(
        result.eligible_game_counts == source.counts,
        "Inference evidence counts mismatch",
    )
    posterior = result.blended_context_posterior
    require(posterior.converged, "Quality of Results inference did not converge")
    validate_pmfs(
        result.pmfs,
        [team for team in source.teams if team.subdivision == "fbs"],
        "Performance",
    )
    validate_pmfs(posterior.pmfs, source.teams, "Blended Context")
    generation = generation_timestamp or datetime.now(UTC)
    require(generation.tzinfo is not None, "Generation timestamp must have a timezone")
    metadata.update(
        {
            "generation_timestamp": generation.isoformat(),
            "posterior_pmfs_sha256": posterior_pmfs_sha256(result.pmfs),
            "blended_context_posterior_pmfs_sha256": posterior_pmfs_sha256(
                posterior.pmfs
            ),
        }
    )
    diagnostics = {
        "inference": INFERENCE_ENGINE,
        "model": methodology.model,
        "margin_weight": result.margin_weight,
        "converged": posterior.converged,
        "iterations": posterior.iterations,
        "max_message_delta": posterior.max_message_delta,
        "raw_game_factor_count": posterior.raw_game_factor_count,
        "unique_pair_factor_count": posterior.unique_pair_factor_count,
        "eligible_game_counts": result.eligible_game_counts,
        "runtime_seconds": time.perf_counter() - started,
    }
    ranked = summarize_rankings(source.rankings, source.counts, result.pmfs)
    directory.parent.mkdir(parents=True, exist_ok=True)
    # A failed validation cannot leave a seemingly valid snapshot at its final ID.
    with tempfile.TemporaryDirectory(
        prefix=".quality-of-results-", dir=directory.parent
    ) as temp:
        staging = Path(temp)
        write_ranking_artifacts(staging, result.pmfs, ranked, diagnostics)
        write_pmfs(staging / "blended_context_posterior_pmfs.csv", posterior.pmfs)
        shutil.copyfile(
            source.snapshot.directory / "included_games.csv",
            staging / "included_games.csv",
        )
        metadata["artifact_sha256"] = artifact_hashes(staging, _FILES)
        write_json(staging / "metadata.json", metadata, sort_keys=True)
        validate_quality_of_results_against_context(
            source.snapshot,
            staging,
            root=root,
            source_context_path=source_context_path,
            require_current=True,
        )
        staging.rename(directory)
    return Snapshot(metadata["snapshot_id"], directory, metadata)
