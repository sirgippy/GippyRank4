"""Shared validation and serialization for frozen ranking snapshots."""

from __future__ import annotations

import csv
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from gippyrank.artifact_hashes import included_game_rows_sha256, stable_values_sha256
from gippyrank.likelihood_provenance import supplied_likelihood_sha256
from gippyrank.methodology import (
    HISTORICAL_LIKELIHOOD_SHA256,
    HISTORICAL_LIKELIHOOD_VERSION,
)
from gippyrank.posterior.engine import Game, LikelihoodV1, Team
from gippyrank.posterior.snapshots import (
    Snapshot,
    _game_from_included_row,
    _load_frozen_evidence,
    _read_included_game_rows,
    _source_inference_configuration,
    load_likelihood,
    load_pinned_likelihood,
    sha256,
)

INFERENCE_ENGINE = "deterministic_damped_loopy_sum_product"
PMF_TOLERANCE = 1e-9

FROZEN_EVIDENCE_FIELDS = (
    "season",
    "snapshot_type",
    "requested_cutoff",
    "effective_cutoff",
    "source_retrieved_at",
    "combined_source_available_at",
    "source_retrieved_at_contract",
    "source_retrieval_times",
    "source_response_hashes",
    "source_evidence_hashes",
    "game_corpus_sha256",
    "included_game_count",
    "included_game_ids",
    "included_game_ids_sha256",
    "included_game_rows_sha256",
    "historical_likelihood_version",
    "historical_likelihood_sha256",
    "historical_likelihood_provenance",
    "historical_likelihood_parameters",
    "posterior_inference_configuration",
    "game_evidence_exclusions",
    "game_evidence_exclusions_sha256",
    "historical_evidence_correction",
)


class SnapshotValidationError(ValueError):
    """Raised when a retained ranking input or output is inconsistent."""


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise SnapshotValidationError(f"{path} must contain a JSON object")
    return value


def as_snapshot(value: Snapshot | Path) -> Snapshot:
    if isinstance(value, Snapshot):
        return value
    metadata = read_json(value / "metadata.json")
    return Snapshot(str(metadata["snapshot_id"]), value, metadata)


def validated_pmf(values: list[float] | np.ndarray, label: str) -> np.ndarray:
    pmf = np.asarray(values, dtype=float)
    if pmf.ndim != 1 or not len(pmf) or not np.isfinite(pmf).all():
        raise SnapshotValidationError(f"{label} must be finite and nonempty")
    if np.any(pmf < 0):
        raise SnapshotValidationError(f"{label} contains negative probability")
    total = float(np.sum(pmf, dtype=float))
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=PMF_TOLERANCE):
        raise SnapshotValidationError(
            f"{label} sums to {total}, not 1; refusing to renormalize"
        )
    return pmf


def _quantile(pmf: np.ndarray, probability: float) -> int:
    cumulative = np.cumsum(pmf)
    index = int(np.searchsorted(cumulative, probability, side="left"))
    return min(index + 1, len(pmf))


def summarize_pmf(pmf: np.ndarray) -> dict[str, float | int]:
    pmf = validated_pmf(pmf, "Performance PMF")
    result: dict[str, float | int] = {
        "expected_rank": float(np.dot(np.arange(1, len(pmf) + 1), pmf)),
        "median_rank": _quantile(pmf, 0.50),
        "mode_rank": int(np.argmax(pmf) + 1),
        "rank_1_probability": float(pmf[0]),
    }
    for level, tail in ((50, 0.25), (80, 0.10), (95, 0.025)):
        low = _quantile(pmf, tail)
        high = _quantile(pmf, 1 - tail)
        result[f"interval_{level}_low"] = low
        result[f"interval_{level}_high"] = high
        result[f"interval_{level}_width"] = high - low + 1
    for threshold in (5, 10, 25):
        result[f"top{threshold}_probability"] = float(np.sum(pmf[:threshold]))
    return result


def read_pmfs(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"team_id", "rank", "probability"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise SnapshotValidationError(
                f"Context posterior PMF artifact missing {sorted(missing)}"
            )
        rows: dict[str, dict[int, float]] = {}
        for row in reader:
            team_id = row["team_id"]
            rank = int(row["rank"])
            if rank < 1 or rank in rows.setdefault(team_id, {}):
                raise SnapshotValidationError(
                    f"Context posterior PMF has duplicate or invalid rank for {team_id}"
                )
            rows[team_id][rank] = float(row["probability"])
    result: dict[str, np.ndarray] = {}
    for team_id, values in rows.items():
        expected = set(range(1, max(values) + 1))
        if set(values) != expected:
            raise SnapshotValidationError(
                f"Context posterior PMF ranks for {team_id} are not contiguous"
            )
        result[team_id] = validated_pmf(
            [values[rank] for rank in range(1, max(values) + 1)],
            f"Context posterior PMF for {team_id}",
        )
    return result


def relative_or_absolute(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def validate_decisive_games(rows: list[dict[str, str]]) -> None:
    for row in rows:
        if int(row["homePoints"]) == int(row["awayPoints"]):
            raise ValueError(f"game {row['id']} has no binary winner")


def likelihood_from_parameters(parameters: dict[str, Any]) -> LikelihoodV1:
    return LikelihoodV1(
        np.asarray([float.fromhex(value) for value in parameters["beta_hex"]]),
        float.fromhex(parameters["scale_hex"]),
        float.fromhex(parameters["degrees_of_freedom_hex"]),
        str(parameters["fit_kind"]),
    )


def load_source_likelihood(metadata: dict[str, Any], root: Path) -> LikelihoodV1:
    if metadata.get("historical_likelihood_version") != HISTORICAL_LIKELIHOOD_VERSION:
        raise SnapshotValidationError("Source likelihood is not frozen V1")
    expected = metadata.get("historical_likelihood_sha256")
    if not isinstance(expected, str) or not expected:
        raise SnapshotValidationError("Source likelihood identity is missing")
    provenance = metadata.get("historical_likelihood_provenance")
    if provenance is None and expected == HISTORICAL_LIKELIHOOD_SHA256:
        provenance = "loaded_from_artifact"
    if provenance == "supplied_parameters":
        parameters = metadata.get("historical_likelihood_parameters")
        if (
            not isinstance(parameters, dict)
            or supplied_likelihood_sha256(parameters) != expected
        ):
            raise SnapshotValidationError("Supplied likelihood identity mismatch")
        return likelihood_from_parameters(parameters)
    if provenance != "loaded_from_artifact":
        raise SnapshotValidationError("Unknown source likelihood provenance")
    path = root / "data/processed/posterior/historical_likelihood_v1.json"
    if sha256(path) != expected:
        raise SnapshotValidationError("Frozen likelihood artifact hash mismatch")
    production = (
        Path(__file__).resolve().parents[2]
        / "data/processed/posterior/historical_likelihood_v1.json"
    )
    return (
        load_pinned_likelihood(path)
        if path.resolve() == production.resolve()
        else load_likelihood(path)
    )


def retained_configuration(context: Snapshot) -> dict[str, Any]:
    if not isinstance(context.metadata.get("posterior_inference_configuration"), dict):
        diagnostics = read_json(context.directory / "diagnostics.json")
        if (
            diagnostics.get("inference") != "deterministic_damped_loopy_sum_product"
            or diagnostics.get("converged") is not True
        ):
            raise SnapshotValidationError(
                "Legacy Context requires retained, converged BP diagnostics"
            )
    return _source_inference_configuration(context.directory, context.metadata)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SnapshotValidationError(message)


def validate_configuration(value: dict[str, Any]) -> None:
    require(
        set(value) == {"implementation", "max_iterations", "tolerance", "damping"}
        and value["implementation"] == INFERENCE_ENGINE,
        "Unsupported Context inference configuration",
    )
    require(
        type(value["max_iterations"]) is int and value["max_iterations"] > 0,
        "Invalid inference max_iterations",
    )
    for field in ("tolerance", "damping"):
        number = value[field]
        require(
            type(number) in (int, float)
            and math.isfinite(number)
            and (0 < number if field == "tolerance" else 0 <= number)
            and number < 1,
            f"Invalid inference {field}",
        )


def validate_pmfs(pmfs: dict[str, np.ndarray], teams: list[Team], label: str) -> None:
    require(
        set(pmfs) == {team.team_id for team in teams}, f"{label} population mismatch"
    )
    for team in teams:
        pmf = validated_pmf(pmfs[team.team_id], f"{label} PMF {team.team_id}")
        require(pmf.shape == team.prior.shape, f"{label} rank support mismatch")


def validate_convergence(diagnostics: dict[str, Any], config: dict[str, Any]) -> None:
    require(diagnostics.get("converged") is True, "Inference did not converge")
    iterations, delta = (
        diagnostics.get("iterations"),
        diagnostics.get("max_message_delta"),
    )
    require(
        type(iterations) is int and 0 < iterations <= config["max_iterations"],
        "Invalid inference iteration count",
    )
    require(
        type(delta) in (int, float)
        and math.isfinite(delta)
        and 0 <= delta <= config["tolerance"],
        "Inference convergence tolerance mismatch",
    )


def validate_snapshot_convergence(snapshot: Snapshot, config: dict[str, Any]) -> None:
    diagnostics = read_json(snapshot.directory / "diagnostics.json")
    try:
        require(
            diagnostics.get("inference") == config["implementation"],
            "Inference implementation mismatch",
        )
        validate_convergence(diagnostics, config)
    except SnapshotValidationError as error:
        raise SnapshotValidationError(f"{snapshot.snapshot_id}: {error}") from error


def ranking_order(row: dict[str, Any]) -> tuple[bool, float, str, str]:
    return (
        not row["rated"],
        row["expected_rank"] if row["rated"] else math.inf,
        row["team_name"],
        row["team_id"],
    )


def summarize_rankings(
    identities: dict[str, dict[str, str]],
    counts: dict[str, int],
    pmfs: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    ranked = []
    for team_id, row in identities.items():
        count = counts[team_id]
        ranked.append(
            {
                "team_id": team_id,
                "team_name": row["team_name"],
                "subdivision": "fbs",
                "conference": row.get("conference", ""),
                "record_through_cutoff": row.get("record_through_cutoff", ""),
                "movement_from_previous": None,
                "rated": count > 0,
                "eligible_games": count,
                "eligible_evidence_count": count,
                "games_played": count,
                **summarize_pmf(pmfs[team_id]),
            }
        )
    ranked.sort(key=ranking_order)
    for index, row in enumerate(ranked, 1):
        row["display_rank"] = index if row["rated"] else "NR"
    return ranked


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_pmfs(path: Path, pmfs: dict[str, np.ndarray]) -> None:
    write_csv(
        path,
        [
            {"team_id": team_id, "rank": rank, "probability": float(probability)}
            for team_id in sorted(pmfs)
            for rank, probability in enumerate(pmfs[team_id], 1)
        ],
    )


def read_matching_rankings(directory: Path) -> list[dict[str, Any]]:
    """Read the ranking JSON and verify its CSV representation."""
    stored_rankings = json.loads(
        (directory / "rankings.json").read_text(encoding="utf-8")
    )
    require(
        isinstance(stored_rankings, list)
        and bool(stored_rankings)
        and all(isinstance(row, dict) for row in stored_rankings),
        f"{directory}: rankings.json must contain ranking rows",
    )
    with (directory / "rankings.csv").open(newline="", encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))
    expected_csv = [
        {key: "" if value is None else str(value) for key, value in row.items()}
        for row in stored_rankings
    ]
    require(
        csv_rows == expected_csv,
        f"{directory}: rankings.csv differs from rankings.json",
    )
    return stored_rankings


def validate_ranking_artifacts(
    directory: Path,
    rankings: list[dict[str, Any]],
    *,
    use_published_expected_ranks: bool = False,
) -> None:
    """Check stored rankings against PMF summaries across numerical backends."""
    stored_rankings = read_matching_rankings(directory)
    require(
        len(stored_rankings) == len(rankings),
        "Ranking population mismatch",
    )
    if use_published_expected_ranks:
        # Floating-point reductions can turn an expected-rank near-tie into
        # an exact tie on another backend. Use the published means for the
        # sort, then verify every mean against the PMF within tolerance.
        require(
            all(
                isinstance(row.get("team_id"), str)
                and type(row.get("expected_rank")) is float
                and math.isfinite(row["expected_rank"])
                for row in stored_rankings
            ),
            "Invalid published ranking identity or expected rank",
        )
        means = {row["team_id"]: row["expected_rank"] for row in stored_rankings}
        require(
            means.keys() == {row["team_id"] for row in rankings},
            "Ranking team population mismatch",
        )
        ordered = sorted(
            rankings,
            key=lambda row: ranking_order(
                {**row, "expected_rank": means[row["team_id"]]}
            ),
        )
        rankings = [
            {**row, "display_rank": index if row["rated"] else "NR"}
            for index, row in enumerate(ordered, 1)
        ]
    for stored, expected in zip(stored_rankings, rankings, strict=True):
        require(
            stored.keys() == expected.keys(),
            "Ranking fields mismatch",
        )
        for key, value in expected.items():
            actual = stored[key]
            matches = (
                type(actual) is float
                and math.isclose(actual, value, rel_tol=0, abs_tol=1e-12)
                if type(value) is float
                else type(actual) is type(value) and actual == value
            )
            require(matches, "Ranking summaries, order or evidence counts mismatch")


def game_evidence_identity(rows: list[dict[str, str]]) -> dict[str, Any]:
    ids = [row["id"] for row in rows]
    return {
        "included_game_count": len(ids),
        "included_game_ids": ids,
        "included_game_ids_sha256": stable_values_sha256(ids),
        "included_game_rows_sha256": included_game_rows_sha256(rows),
    }


def validate_frozen_games(
    metadata: dict[str, Any],
    rows: list[dict[str, str]],
    games: list[Game],
    teams: list[Team],
) -> None:
    """Verify membership and eligibility without inspecting any PMF values."""
    by_id = {team.team_id: team for team in teams}
    cutoff = datetime.fromisoformat(metadata["effective_cutoff"])
    for game, row in zip(games, rows, strict=True):
        require(
            int(row["season"]) == int(metadata["season"])
            and row["completed"].casefold() in {"true", "1", "yes"}
            and row["neutralSite"].casefold()
            in {"true", "false", "1", "0", "yes", "no"}
            and datetime.fromisoformat(row["startDate"]) <= cutoff
            and game.home_id != game.away_id
            and game.home_points >= 0
            and game.away_points >= 0,
            f"Invalid frozen game evidence: {game.game_id}",
        )
        for team_id, subdivision in (
            (game.home_id, game.home_subdivision),
            (game.away_id, game.away_subdivision),
        ):
            require(
                team_id in by_id and by_id[team_id].subdivision == subdivision,
                f"Game/population identity mismatch: {game.game_id}/{team_id}",
            )


def load_frozen_games(
    path: Path, metadata: dict[str, Any], teams: list[Team]
) -> tuple[list[Game], list[dict[str, str]]]:
    """Load games against a standalone evidence declaration and population."""
    rows = _read_included_game_rows(path)
    require(
        all(
            metadata.get(key) == value
            for key, value in game_evidence_identity(rows).items()
        ),
        "Frozen game evidence identity mismatch",
    )
    games = [_game_from_included_row(row) for row in rows]
    validate_frozen_games(metadata, rows, games, teams)
    return games, rows


def load_context_evidence(
    context: Snapshot, teams: list[Team], team_rows: dict[str, dict[str, str]]
) -> tuple[list[Game], list[dict[str, str]], dict[str, dict[str, str]], dict[str, Any]]:
    """Read the documented Context evidence, including its frozen FCS fallbacks."""
    source = context.metadata
    frozen = _load_frozen_evidence(
        source=context.directory,
        season=int(source["season"]),
        snapshot_type=source["snapshot_type"],
        teams=teams,
        team_rows=team_rows,
    )
    games, rows = frozen[1:3]
    validate_frozen_games(source, rows, games, teams)
    with (context.directory / "rankings.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        ranked = [
            row
            for row in csv.DictReader(handle)
            if row["subdivision"].casefold() == "fbs"
        ]
    rankings = {row["team_id"]: row for row in ranked}
    fbs = [team for team in teams if team.subdivision == "fbs"]
    require(
        len(ranked) == len(rankings)
        and set(rankings) == {team.team_id for team in fbs},
        "Context ranking population mismatch",
    )
    require(
        len({len(team.prior) for team in fbs}) == 1, "Inconsistent FBS rank support"
    )
    for team in fbs:
        require(
            rankings[team.team_id]["team_name"] == team.name,
            "Context team identity mismatch",
        )
    return games, rows, rankings, frozen[-1]


def frozen_evidence_metadata(source: dict[str, Any]) -> dict[str, Any]:
    """Project game and likelihood provenance with the retained legacy defaults."""
    identity = {key: source[key] for key in FROZEN_EVIDENCE_FIELDS if key in source}
    if source["historical_likelihood_sha256"] == HISTORICAL_LIKELIHOOD_SHA256:
        identity.setdefault("historical_likelihood_provenance", "loaded_from_artifact")
        identity.setdefault("historical_likelihood_parameters", None)
    identity.setdefault("source_retrieval_times", {})
    identity.setdefault("source_evidence_hashes", source["source_response_hashes"])
    return identity


def write_json(path: Path, value: Any, *, sort_keys: bool = False) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=sort_keys, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_ranking_artifacts(
    directory: Path,
    pmfs: dict[str, np.ndarray],
    rankings: list[dict[str, Any]],
    diagnostics: dict[str, Any],
) -> None:
    write_pmfs(directory / "posterior_pmfs.csv", pmfs)
    write_csv(directory / "rankings.csv", rankings)
    write_json(directory / "rankings.json", rankings)
    write_json(directory / "diagnostics.json", diagnostics)


def artifact_hashes(directory: Path, names: tuple[str, ...]) -> dict[str, str]:
    return {name: sha256(directory / name) for name in names}
