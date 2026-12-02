"""Frozen population, game evidence, likelihood and settings for Priorless."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from gippyrank.artifact_hashes import stable_values_sha256
from gippyrank.likelihood_provenance import (
    supplied_likelihood_parameters,
    supplied_likelihood_sha256,
)
from gippyrank.methodology import (
    HISTORICAL_LIKELIHOOD_VERSION,
    SUPPORTED_ARTIFACT_SCHEMA_VERSIONS,
)
from gippyrank.performance_snapshot import validate_context_source
from gippyrank.performance_v1 import evidence_counts, uniform_pmf
from gippyrank.posterior.engine import Game, LikelihoodV1, Team
from gippyrank.posterior.snapshots import Snapshot, load_teams
from gippyrank.snapshot_artifacts import (
    game_evidence_identity,
    likelihood_from_parameters,
    load_context_evidence,
    load_frozen_games,
    load_source_likelihood,
    read_json,
    require,
    retained_configuration,
    validate_configuration,
    validate_decisive_games,
)

INFERENCE_INPUTS_FILE = "inference_inputs.json"


@dataclass(frozen=True)
class PriorlessInputs:
    document: dict[str, Any]
    evidence_path: Path
    teams: list[Team]
    games: list[Game]
    likelihood: LikelihoodV1
    rankings: dict[str, dict[str, str]]
    counts: dict[str, int]

    @property
    def configuration(self) -> dict[str, Any]:
        return self.document["posterior_inference_configuration"]


def _parse_inputs(document: dict[str, Any], evidence_path: Path) -> PriorlessInputs:
    require(document.get("schema_version") == "1.0", "Unknown Priorless input schema")
    require(
        type(document.get("season")) is int
        and document.get("snapshot_type") in {"weekly", "live"}
        and datetime.fromisoformat(document["effective_cutoff"]).tzinfo is not None,
        "Invalid Priorless season, snapshot type or cutoff",
    )
    snapshot_id = document["source_context_snapshot_id"]
    require(
        isinstance(snapshot_id, str)
        and bool(snapshot_id)
        and snapshot_id not in {".", ".."}
        and "/" not in snapshot_id
        and "\\" not in snapshot_id,
        "Invalid frozen Context snapshot identity",
    )
    config = document["posterior_inference_configuration"]
    validate_configuration(config)
    teams = []
    rankings = {}
    seen = set()
    for row in document["population"]:
        team_id, name, subdivision, rank_count = (
            row["team_id"],
            row["team_name"],
            row["subdivision"],
            row["rank_count"],
        )
        require(
            isinstance(team_id, str)
            and bool(team_id)
            and team_id not in seen
            and isinstance(name, str)
            and bool(name)
            and subdivision in {"fbs", "fcs"}
            and type(rank_count) is int
            and rank_count > 0,
            "Invalid Priorless population identity or rank support",
        )
        seen.add(team_id)
        teams.append(Team(team_id, name, subdivision, uniform_pmf(rank_count)))
        if subdivision == "fbs":
            rankings[team_id] = {
                "team_name": name,
                "conference": row["conference"],
                "record_through_cutoff": row["record_through_cutoff"],
            }
    require(
        bool(rankings)
        and all(
            len(team.prior) == len(rankings)
            for team in teams
            if team.subdivision == "fbs"
        ),
        "Inconsistent Priorless FBS rank support",
    )
    games, rows = load_frozen_games(evidence_path, document, teams)
    require(bool(games), "Priorless requires eligible games")
    validate_decisive_games(rows)

    frozen = document["likelihood"]
    parameters = frozen["parameters"]
    digest = supplied_likelihood_sha256(parameters)
    require(
        frozen["version"] == HISTORICAL_LIKELIHOOD_VERSION
        and isinstance(frozen["source_sha256"], str)
        and bool(frozen["source_sha256"])
        and frozen["parameters_sha256"] == digest
        and (
            frozen["provenance"] == "loaded_from_artifact"
            or (
                frozen["provenance"] == "supplied_parameters"
                and frozen["source_sha256"] == digest
            )
        ),
        "Frozen Priorless likelihood identity mismatch",
    )
    likelihood = likelihood_from_parameters(parameters)
    require(
        np.isfinite(likelihood.scale) and np.isfinite(likelihood.degrees_of_freedom),
        "Invalid frozen Priorless likelihood parameters",
    )
    return PriorlessInputs(
        document,
        evidence_path,
        teams,
        games,
        likelihood,
        rankings,
        evidence_counts(teams, games),
    )


def load_priorless_inputs(directory: Path) -> PriorlessInputs:
    """Load only the standalone contract and its accompanying game evidence."""
    return _parse_inputs(
        read_json(directory / INFERENCE_INPUTS_FILE), directory / "included_games.csv"
    )


def freeze_priorless_inputs(context: Snapshot, root: Path) -> PriorlessInputs:
    """Derive support sizes and identities once from a paired Context publication."""
    source = context.metadata
    require(
        source == read_json(context.directory / "metadata.json"),
        "Context metadata differs from its frozen artifact",
    )
    require(
        source.get("schema_version") in SUPPORTED_ARTIFACT_SCHEMA_VERSIONS["snapshot"],
        "Unsupported Context schema",
    )
    validate_context_source(context, root)
    teams, team_rows, _ = load_teams(
        root, int(source["season"]), "context", source["prior_model_version"]
    )
    _, rows, rankings, config = load_context_evidence(context, teams, team_rows)
    require(
        config == retained_configuration(context),
        "Frozen inference configuration mismatch",
    )
    evidence = game_evidence_identity(rows)
    require(
        all(
            key not in source or source[key] == value for key, value in evidence.items()
        ),
        "Frozen Context game evidence identity mismatch",
    )
    if "fbs_team_keys_sha256" in source:
        require(
            source["fbs_team_keys_sha256"] == stable_values_sha256(sorted(rankings)),
            "Frozen Context FBS team keys mismatch",
        )
    parameters = supplied_likelihood_parameters(load_source_likelihood(source, root))
    document = {
        "schema_version": "1.0",
        "season": source["season"],
        "snapshot_type": source["snapshot_type"],
        "source_context_snapshot_id": context.snapshot_id,
        "effective_cutoff": source["effective_cutoff"],
        **evidence,
        "posterior_inference_configuration": config,
        "likelihood": {
            "version": source["historical_likelihood_version"],
            "source_sha256": source["historical_likelihood_sha256"],
            "provenance": source.get(
                "historical_likelihood_provenance", "loaded_from_artifact"
            ),
            "parameters_sha256": supplied_likelihood_sha256(parameters),
            "parameters": parameters,
        },
        "population": [
            {
                "team_id": team.team_id,
                "team_name": team.name,
                "subdivision": team.subdivision,
                "rank_count": len(team.prior),
                **(
                    {
                        "conference": rankings[team.team_id].get("conference", ""),
                        "record_through_cutoff": rankings[team.team_id].get(
                            "record_through_cutoff", ""
                        ),
                    }
                    if team.subdivision == "fbs"
                    else {}
                ),
            }
            for team in teams
        ],
    }
    return _parse_inputs(document, context.directory / "included_games.csv")
