"""Build and validate Priorless snapshots from retained game and population evidence."""

from __future__ import annotations

import json
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from gippyrank.artifact_hashes import posterior_pmfs_sha256
from gippyrank.methodology import PERFORMANCE_SCHEMA_VERSION
from gippyrank.posterior.parity import parity
from gippyrank.posterior.snapshots import Snapshot, sha256
from gippyrank.priorless import (
    PRIORLESS_EVIDENCE_MODES,
    PRIORLESS_METHOD,
    PRIORLESS_POLICY,
    PRIORLESS_VERSION,
    infer_priorless,
)
from gippyrank.priorless_inputs import (
    INFERENCE_INPUTS_FILE,
    PriorlessInputs,
    freeze_priorless_inputs,
    load_priorless_inputs,
)
from gippyrank.quality_of_results import QUALITY_OF_RESULTS_MARGIN_WEIGHT
from gippyrank.snapshot_artifacts import (
    PMF_TOLERANCE,
    artifact_hashes,
    as_snapshot,
    frozen_evidence_metadata,
    read_json,
    read_pmfs,
    relative_or_absolute,
    require,
    summarize_rankings,
    validate_convergence,
    validate_pmfs,
    validate_ranking_artifacts,
    validate_snapshot_convergence,
    write_json,
    write_ranking_artifacts,
)

PRIORLESS_ARTIFACTS = (
    INFERENCE_INPUTS_FILE,
    "included_games.csv",
    "posterior_pmfs.csv",
    "rankings.csv",
    "rankings.json",
    "diagnostics.json",
)

_INPUT_METADATA_FIELDS = (
    "season",
    "snapshot_type",
    "effective_cutoff",
    "included_game_count",
    "included_game_ids",
    "included_game_rows_sha256",
    "included_game_ids_sha256",
    "posterior_inference_configuration",
    "source_context_snapshot_id",
)


def priorless_directory(context: Snapshot, output_root: Path) -> Path:
    base = context.snapshot_id.removesuffix("-context")
    return output_root / str(context.metadata["season"]) / base / "priorless"


def _methodology_metadata(inputs: PriorlessInputs, variant: str) -> dict[str, Any]:
    frozen = inputs.document
    likelihood = frozen["likelihood"]
    base = frozen["source_context_snapshot_id"].removesuffix("-context")
    rated_count = sum(inputs.counts[team_id] > 0 for team_id in inputs.rankings)
    return {
        **{key: frozen[key] for key in _INPUT_METADATA_FIELDS},
        "historical_likelihood_version": likelihood["version"],
        "historical_likelihood_sha256": likelihood["source_sha256"],
        "historical_likelihood_provenance": likelihood["provenance"],
        "historical_likelihood_parameters": likelihood["parameters"]
        if likelihood["provenance"] == "supplied_parameters"
        else None,
        "schema_version": PERFORMANCE_SCHEMA_VERSION,
        "snapshot_id": f"{base}-priorless-{variant.replace('_', '-')}",
        "ranking_family": "priorless",
        "ranking_variant": variant,
        "model": f"priorless_{variant}_v1",
        "model_version": PRIORLESS_VERSION,
        "methodology_version": PRIORLESS_VERSION,
        "method": PRIORLESS_METHOD,
        "prior_policy": PRIORLESS_POLICY,
        "evidence_mode": PRIORLESS_EVIDENCE_MODES[variant],
        **(
            {"margin_weight": QUALITY_OF_RESULTS_MARGIN_WEIGHT}
            if variant == "quality_of_results"
            else {}
        ),
        "prior_pmfs_sha256": posterior_pmfs_sha256(
            {team.team_id: team.prior for team in inputs.teams}
        ),
        "display_statistic": "expected_rank_rated_only",
        "rank_count": len(inputs.rankings),
        "rated_count": rated_count,
        "unrated_count": len(inputs.rankings) - rated_count,
        "valid": True,
    }


def _publication_metadata(
    context: Snapshot, root: Path, source_context_path: Path | None
) -> dict[str, Any]:
    return {
        **frozen_evidence_metadata(context.metadata),
        "source_context_path": relative_or_absolute(
            source_context_path or context.directory, root
        ),
        "source_context_metadata_sha256": sha256(context.directory / "metadata.json"),
        "excluded_lower_division_games": context.metadata.get(
            "excluded_lower_division_games", 0
        ),
    }


def _rankings(
    inputs: PriorlessInputs, pmfs: dict[str, np.ndarray]
) -> list[dict[str, Any]]:
    return summarize_rankings(inputs.rankings, inputs.counts, pmfs)


def _publication_inputs(context: Snapshot, root: Path) -> PriorlessInputs:
    inputs = freeze_priorless_inputs(context, root)
    validate_snapshot_convergence(context, inputs.configuration)
    context_pmfs = read_pmfs(context.directory / "posterior_pmfs.csv")
    validate_pmfs(context_pmfs, inputs.teams, "Paired Context posterior")
    require(
        posterior_pmfs_sha256(context_pmfs)
        == context.metadata.get("posterior_pmfs_sha256"),
        f"{context.snapshot_id}: Context posterior hash mismatch",
    )
    return inputs


def validate_priorless_snapshot(output: Snapshot | Path) -> PriorlessInputs:
    """Validate retained outputs against the standalone inference contract."""
    snapshot = as_snapshot(output)
    metadata, directory = snapshot.metadata, snapshot.directory
    variant = metadata.get("ranking_variant")
    require(variant in PRIORLESS_EVIDENCE_MODES, "Unsupported Priorless variant")
    require(
        metadata == read_json(directory / "metadata.json"),
        "Priorless metadata artifact mismatch",
    )
    require(
        metadata.get("artifact_sha256")
        == artifact_hashes(directory, PRIORLESS_ARTIFACTS),
        "Priorless artifact hash mismatch",
    )
    inputs = load_priorless_inputs(directory)
    expected = _methodology_metadata(inputs, variant)
    require(
        snapshot.snapshot_id == expected["snapshot_id"],
        "Priorless snapshot ID mismatch",
    )
    for key, value in expected.items():
        require(metadata.get(key) == value, f"Priorless {key} mismatch")
    require(
        "margin_weight" in expected or "margin_weight" not in metadata,
        "Priorless margin_weight is only valid for Quality of Results",
    )
    require(
        datetime.fromisoformat(metadata["generation_timestamp"]).tzinfo is not None,
        "Priorless generation timestamp must have a timezone",
    )
    pmfs = read_pmfs(directory / "posterior_pmfs.csv")
    validate_pmfs(pmfs, inputs.teams, "Priorless posterior")
    require(
        posterior_pmfs_sha256(pmfs) == metadata.get("posterior_pmfs_sha256"),
        "Priorless posterior hash mismatch",
    )
    for team in inputs.teams:
        if not inputs.counts[team.team_id]:
            require(
                np.allclose(pmfs[team.team_id], team.prior, atol=PMF_TOLERANCE, rtol=0),
                f"Unrated Priorless team {team.team_id} must be uniform",
            )
    validate_ranking_artifacts(
        directory, _rankings(inputs, pmfs), use_published_expected_ranks=True
    )
    diagnostics = read_json(directory / "diagnostics.json")
    validate_convergence(diagnostics, inputs.configuration)
    require(
        diagnostics.get("inference") == inputs.configuration["implementation"]
        and diagnostics.get("model") == metadata["model"]
        and diagnostics.get("raw_game_factor_count") == len(inputs.games)
        and diagnostics.get("unique_pair_factor_count")
        == len({tuple(sorted((game.home_id, game.away_id))) for game in inputs.games})
        and diagnostics.get("eligible_game_counts") == inputs.counts,
        "Priorless inference identity or evidence counts mismatch",
    )
    return inputs


def validate_priorless_against_context(
    context: Snapshot | Path,
    output: Snapshot | Path,
    *,
    root: Path,
    source_context_path: Path | None = None,
) -> None:
    """Validate the separate publication pairing against retained Predictive Context."""
    context_snapshot, output_snapshot = as_snapshot(context), as_snapshot(output)
    inputs = validate_priorless_snapshot(output_snapshot)
    expected = _publication_inputs(context_snapshot, root)
    require(
        inputs.document == expected.document,
        "Priorless frozen inputs differ from paired Context",
    )
    for key, value in _publication_metadata(
        context_snapshot, root, source_context_path
    ).items():
        require(output_snapshot.metadata.get(key) == value, f"Priorless {key} mismatch")


def _build_snapshot(
    inputs: PriorlessInputs, directory: Path, metadata: dict[str, Any]
) -> Snapshot:
    config = inputs.configuration
    posterior = infer_priorless(
        inputs.teams,
        inputs.games,
        inputs.likelihood,
        metadata["ranking_variant"],
        max_iterations=config["max_iterations"],
        tolerance=config["tolerance"],
        damping=config["damping"],
    )
    diagnostics = {
        "inference": config["implementation"],
        "model": metadata["model"],
        "converged": posterior.converged,
        "iterations": posterior.iterations,
        "max_message_delta": posterior.max_message_delta,
        "raw_game_factor_count": posterior.raw_game_factor_count,
        "unique_pair_factor_count": posterior.unique_pair_factor_count,
        "eligible_game_counts": inputs.counts,
    }
    validate_convergence(diagnostics, config)
    directory.mkdir(parents=True)
    write_ranking_artifacts(
        directory, posterior.pmfs, _rankings(inputs, posterior.pmfs), diagnostics
    )
    shutil.copyfile(inputs.evidence_path, directory / "included_games.csv")
    write_json(directory / INFERENCE_INPUTS_FILE, inputs.document, sort_keys=True)
    metadata.update(
        posterior_pmfs_sha256=posterior_pmfs_sha256(posterior.pmfs),
        artifact_sha256=artifact_hashes(directory, PRIORLESS_ARTIFACTS),
    )
    write_json(directory / "metadata.json", metadata, sort_keys=True)
    snapshot = Snapshot(metadata["snapshot_id"], directory, metadata)
    validate_priorless_snapshot(snapshot)
    return snapshot


def build_priorless_snapshots(
    context: Snapshot | Path,
    *,
    root: Path,
    output_root: Path | None = None,
    source_context_path: Path | None = None,
    generation_timestamp: datetime | None = None,
    variants: tuple[str, ...] = tuple(PRIORLESS_EVIDENCE_MODES),
) -> tuple[Snapshot, ...]:
    """Freeze the inputs once and build a publication bundle from them."""
    context_snapshot = as_snapshot(context)
    inputs = _publication_inputs(context_snapshot, root)
    directory = priorless_directory(
        context_snapshot, output_root or root / "data/processed/snapshots"
    )
    if directory.exists():
        raise FileExistsError(f"Refusing to overwrite retained snapshots: {directory}")
    generation = generation_timestamp or datetime.now(UTC)
    publication = _publication_metadata(context_snapshot, root, source_context_path)
    directory.parent.mkdir(parents=True, exist_ok=True)
    outputs = []
    with tempfile.TemporaryDirectory(
        prefix=".priorless-", dir=directory.parent
    ) as staging:
        staged_family = Path(staging) / "priorless"
        for variant in variants:
            metadata = {
                **publication,
                **_methodology_metadata(inputs, variant),
                "generation_timestamp": generation.isoformat(),
            }
            result = _build_snapshot(inputs, staged_family / variant, metadata)
            outputs.append(Snapshot(result.snapshot_id, directory / variant, metadata))
        staged_family.rename(directory)
    return tuple(outputs)


def replay_priorless_snapshot(reference: Snapshot | Path, directory: Path) -> Snapshot:
    """Recompute a variant from its frozen inputs, without access to Context."""
    snapshot = as_snapshot(reference)
    inputs = validate_priorless_snapshot(snapshot)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".priorless-replay-", dir=directory.parent
    ) as staging:
        replay = _build_snapshot(
            inputs, Path(staging) / "snapshot", dict(snapshot.metadata)
        )
        replay.directory.rename(directory)
    return Snapshot(replay.snapshot_id, directory, replay.metadata)


def validate_priorless_replay(reference: Path, actual: Path) -> dict[str, float | int]:
    """Check a fresh result against the retained PMFs and tie-aware rank order."""
    retained = read_pmfs(reference / "posterior_pmfs.csv")
    replayed = read_pmfs(actual / "posterior_pmfs.csv")
    if retained.keys() != replayed.keys() or any(
        pmf.shape != replayed[team].shape for team, pmf in retained.items()
    ):
        raise ValueError(f"{actual.name}: replay population or support differs")
    max_error = max(
        float(np.max(np.abs(pmf - replayed[team]))) for team, pmf in retained.items()
    )
    counts = read_json(reference / "diagnostics.json")["eligible_game_counts"]
    rows = json.loads((reference / "rankings.json").read_text(encoding="utf-8"))
    fbs = [row["team_id"] for row in rows]
    match = parity(
        {team: replayed[team] for team in fbs},
        {team: retained[team] for team in fbs},
        counts,
    )
    if not match["passed"] or max_error > match["pmf_tolerance"]:
        raise ValueError(
            f"{actual.name}: replay PMFs or ranking order differ beyond tolerance"
        )
    return {
        "full_network_max_absolute_pmf_difference": max_error,
        "pmf_tolerance": match["pmf_tolerance"],
        "fbs_max_expected_rank_difference": match["max_expected_rank_difference"],
        "expected_rank_tolerance": match["expected_rank_tolerance"],
        "fbs_numerical_tie_count": len(match["numerical_ties"]),
    }
