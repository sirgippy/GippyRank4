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
from gippyrank.performance_snapshot import (
    PMF_TOLERANCE,
    _as_snapshot,
    _logical_snapshot_id,
    _pmfs,
    _read_json,
    _relative_or_absolute,
)
from gippyrank.posterior.snapshots import Snapshot, _read_included_game_rows, sha256
from gippyrank.priorless import (
    PRIORLESS_EVIDENCE_MODES,
    PRIORLESS_METHOD,
    PRIORLESS_POLICY,
    PRIORLESS_VERSION,
    infer_priorless,
    uniform_population,
)
from gippyrank.quality_of_results import QUALITY_OF_RESULTS_MARGIN_WEIGHT
from gippyrank.quality_of_results_snapshot import (
    _INHERITED,
    _load_source,
    _rankings,
    _require,
    _Source,
    _validate_convergence,
    _validate_pmfs,
    _validate_ranking_artifacts,
    _write_csv,
    _write_pmfs,
)

_FILES = (
    "included_games.csv",
    "posterior_pmfs.csv",
    "rankings.csv",
    "rankings.json",
    "diagnostics.json",
)


def priorless_directory(context: Snapshot, output_root: Path) -> Path:
    _, base = _logical_snapshot_id(context.snapshot_id)
    return output_root / str(context.metadata["season"]) / base / "priorless"


def _declaration(
    source: _Source, variant: str, root: Path, source_context_path: Path | None
) -> dict[str, Any]:
    _, base = _logical_snapshot_id(source.snapshot.snapshot_id)
    neutral_priors = {
        team.team_id: team.prior for team in uniform_population(source.teams)
    }
    return {
        **{
            key: source.identity[key]
            for key in _INHERITED
            if key in source.identity and not key.startswith("prior_")
        },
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
        "source_context_snapshot_id": source.snapshot.snapshot_id,
        "source_context_path": _relative_or_absolute(
            source_context_path or source.snapshot.directory, root
        ),
        "source_context_metadata_sha256": sha256(
            source.snapshot.directory / "metadata.json"
        ),
        "source_population_path": _relative_or_absolute(source.prior_path, root),
        "source_population_artifact_sha256": source.identity["prior_artifact_sha256"],
        "source_population_version": source.identity["prior_model_version"],
        "prior_pmfs_sha256": posterior_pmfs_sha256(neutral_priors),
        "excluded_lower_division_games": source.identity.get(
            "excluded_lower_division_games", 0
        ),
        "display_statistic": "expected_rank_rated_only",
        "rank_count": len(source.rankings),
        "rated_count": sum(source.counts[team_id] > 0 for team_id in source.rankings),
        "unrated_count": sum(
            source.counts[team_id] == 0 for team_id in source.rankings
        ),
        "valid": True,
    }


def _validate(
    source: _Source,
    output: Snapshot,
    variant: str,
    root: Path,
    source_context_path: Path | None,
) -> None:
    metadata, directory = output.metadata, output.directory
    expected = _declaration(source, variant, root, source_context_path)
    _require(
        metadata == _read_json(directory / "metadata.json"),
        "Priorless metadata artifact mismatch",
    )
    _require(
        output.snapshot_id == expected["snapshot_id"], "Priorless snapshot ID mismatch"
    )
    for key, value in expected.items():
        _require(metadata.get(key) == value, f"Priorless {key} mismatch")
    _require(
        datetime.fromisoformat(metadata["generation_timestamp"]).tzinfo is not None,
        "Priorless generation timestamp must have a timezone",
    )
    _require(
        metadata.get("artifact_sha256")
        == {name: sha256(directory / name) for name in _FILES},
        "Priorless artifact hash mismatch",
    )
    _require(
        _read_included_game_rows(directory / "included_games.csv") == source.rows,
        "Priorless evidence differs from frozen Context",
    )
    pmfs = _pmfs(directory / "posterior_pmfs.csv")
    _validate_pmfs(pmfs, source.teams, "Priorless posterior")
    _require(
        posterior_pmfs_sha256(pmfs) == metadata.get("posterior_pmfs_sha256"),
        "Priorless posterior hash mismatch",
    )
    for team in uniform_population(source.teams):
        if not source.counts[team.team_id]:
            _require(
                np.allclose(pmfs[team.team_id], team.prior, atol=PMF_TOLERANCE, rtol=0),
                f"Unrated Priorless team {team.team_id} must be uniform",
            )

    _validate_ranking_artifacts(
        directory, _rankings(source, pmfs), use_published_expected_ranks=True
    )

    diagnostics = _read_json(directory / "diagnostics.json")
    config = source.identity["posterior_inference_configuration"]
    _validate_convergence(diagnostics, config)
    _require(
        diagnostics.get("inference") == config["implementation"]
        and diagnostics.get("model") == metadata["model"]
        and diagnostics.get("raw_game_factor_count") == len(source.games)
        and diagnostics.get("unique_pair_factor_count")
        == len({tuple(sorted((game.home_id, game.away_id))) for game in source.games})
        and diagnostics.get("eligible_game_counts") == source.counts,
        "Priorless inference identity or evidence counts mismatch",
    )


def validate_priorless_against_context(
    context: Snapshot | Path,
    output: Snapshot | Path,
    *,
    root: Path,
    source_context_path: Path | None = None,
) -> None:
    snapshot = _as_snapshot(output)
    variant = snapshot.metadata.get("ranking_variant")
    _require(variant in PRIORLESS_EVIDENCE_MODES, "Unsupported Priorless variant")
    _validate(
        _load_source(context, root, validate_context_posterior=False),
        snapshot,
        variant,
        root,
        source_context_path,
    )


def build_priorless_snapshots(
    context: Snapshot | Path,
    *,
    root: Path,
    output_root: Path | None = None,
    source_context_path: Path | None = None,
    generation_timestamp: datetime | None = None,
    variants: tuple[str, ...] = tuple(PRIORLESS_EVIDENCE_MODES),
) -> tuple[Snapshot, ...]:
    """Build the requested variants before making any available at their final paths."""
    source = _load_source(context, root, validate_context_posterior=False)
    directory = priorless_directory(
        source.snapshot, output_root or root / "data/processed/snapshots"
    )
    if directory.exists():
        raise FileExistsError(f"Refusing to overwrite retained snapshots: {directory}")
    config = source.identity["posterior_inference_configuration"]
    generation = generation_timestamp or datetime.now(UTC)
    directory.parent.mkdir(parents=True, exist_ok=True)
    outputs = []
    with tempfile.TemporaryDirectory(
        dir=directory.parent, prefix=".priorless-"
    ) as staging:
        staged_family = Path(staging) / "priorless"
        for variant in variants:
            posterior = infer_priorless(
                source.teams,
                source.games,
                source.likelihood,
                variant,
                max_iterations=config["max_iterations"],
                tolerance=config["tolerance"],
                damping=config["damping"],
            )
            diagnostics = {
                "inference": config["implementation"],
                "model": f"priorless_{variant}_v1",
                "converged": posterior.converged,
                "iterations": posterior.iterations,
                "max_message_delta": posterior.max_message_delta,
                "raw_game_factor_count": posterior.raw_game_factor_count,
                "unique_pair_factor_count": posterior.unique_pair_factor_count,
                "eligible_game_counts": source.counts,
            }
            _validate_convergence(diagnostics, config)
            metadata = _declaration(source, variant, root, source_context_path)
            candidate = staged_family / variant
            candidate.mkdir(parents=True)
            ranked = _rankings(source, posterior.pmfs)
            _write_pmfs(candidate / "posterior_pmfs.csv", posterior.pmfs)
            _write_csv(candidate / "rankings.csv", ranked)
            for name, value in (
                ("diagnostics.json", diagnostics),
                ("rankings.json", ranked),
            ):
                (candidate / name).write_text(
                    json.dumps(value, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
            shutil.copyfile(
                source.snapshot.directory / "included_games.csv",
                candidate / "included_games.csv",
            )
            metadata.update(
                generation_timestamp=generation.isoformat(),
                posterior_pmfs_sha256=posterior_pmfs_sha256(posterior.pmfs),
                artifact_sha256={name: sha256(candidate / name) for name in _FILES},
            )
            (candidate / "metadata.json").write_text(
                json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            _validate(
                source,
                Snapshot(metadata["snapshot_id"], candidate, metadata),
                variant,
                root,
                source_context_path,
            )
            outputs.append(
                Snapshot(metadata["snapshot_id"], directory / variant, metadata)
            )
        staged_family.rename(directory)
    return tuple(outputs)


def validate_priorless_replay(reference: Path, actual: Path) -> dict[str, float | int]:
    """Check a fresh result against the retained PMFs and tie-aware rank order."""
    from gippyrank.research.issue_265_real_seasons import parity

    retained = _pmfs(reference / "posterior_pmfs.csv")
    replayed = _pmfs(actual / "posterior_pmfs.csv")
    if retained.keys() != replayed.keys() or any(
        pmf.shape != replayed[team].shape for team, pmf in retained.items()
    ):
        raise ValueError(f"{actual.name}: replay population or support differs")
    max_error = max(
        float(np.max(np.abs(pmf - replayed[team]))) for team, pmf in retained.items()
    )
    counts = _read_json(reference / "diagnostics.json")["eligible_game_counts"]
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
