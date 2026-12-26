"""Snapshot-scoped single-game evidence derived from converged BP cavities."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from gippyrank.methodology import (
    HISTORICAL_LIKELIHOOD_VERSION,
    PREDICTION_SCHEMA_VERSION,
    TEAM_SEASON_SCHEMA_VERSION,
)
from gippyrank.posterior.display import (
    DISPLAY_PROBABILITY_SCALE,
    quantize_display_probabilities,
)
from gippyrank.posterior.engine import (
    Game,
    LikelihoodV1,
    PosteriorResult,
    Team,
    game_evidence_pmf,
)
from gippyrank.posterior.predictive import (
    FUTURE_MARGIN_DISPLAY_BINS,
    FUTURE_MARGIN_DISPLAY_MAX,
    FUTURE_MARGIN_DISPLAY_MIN,
    PREDICTION_SOURCE_CONTEXT,
    PREDICTION_SOURCE_HISTORY,
    ScheduledGame,
    margin_display_distribution,
    posterior_prediction_teams,
    predict_game,
)
from gippyrank.posterior.retrospective import (
    build_retrospective_game_expectations,
)
from gippyrank.posterior.season_simulation import (
    CompletedRecord,
    SeasonSimulationConfig,
    simulate_season,
)
from gippyrank.result_provenance import known_unmodeled_result

PERFORMANCE_DISPLAY_BINS = 40


def _normalise(pmf: np.ndarray) -> np.ndarray:
    values = np.asarray(pmf, dtype=float)
    total = float(values.sum())
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or total <= 0:
        raise ValueError("game evidence must be a finite, positive PMF")
    return values / total


def _quantile(pmf: np.ndarray, probability: float) -> int:
    return int(np.searchsorted(np.cumsum(pmf), probability, side="left") + 1)


def _display_pmf(pmf: np.ndarray, bins: int = PERFORMANCE_DISPLAY_BINS) -> list[int]:
    """Compress a rank PMF into deterministic equal-width display bins.

    Rank state ``r`` is represented by the unit interval ``[r, r + 1)``
    (with zero-based ``r``), and the display axis divides ``[0, N)`` into
    ``bins`` equal-width intervals.  A state's probability is allocated to
    each display interval in proportion to their overlap.  This keeps a
    locally uniform rank density uniform even when ``N`` is not divisible by
    the number of display bins.
    """
    if isinstance(bins, bool) or not isinstance(bins, (int, np.integer)) or bins < 1:
        raise ValueError("display bin count must be a positive integer")
    values = _normalise(pmf)
    rank_count = len(values)
    display_edges = np.linspace(0.0, float(rank_count), int(bins) + 1)
    rank_starts = np.arange(rank_count, dtype=float)[:, np.newaxis]
    rank_ends = rank_starts + 1.0
    overlaps = np.maximum(
        0.0,
        np.minimum(rank_ends, display_edges[1:])
        - np.maximum(rank_starts, display_edges[:-1]),
    )
    result = np.sum(values[:, np.newaxis] * overlaps, axis=0)
    return quantize_display_probabilities(result, scale=DISPLAY_PROBABILITY_SCALE)


def performance_percentile(value: float, reference: list[float] | tuple[float, ...]) -> float:
    """Return an empirical lower-rank-is-better percentile.

    Ties receive half credit. The reference is supplied by the snapshot
    builder, so historical artifacts never consult later team-game results.
    """
    reference_array = np.asarray(reference, dtype=float)
    if (
        not np.isfinite(value)
        or reference_array.ndim != 1
        or not len(reference_array)
        or not np.isfinite(reference_array).all()
    ):
        raise ValueError("performance percentile needs a finite nonempty reference")
    better = int(np.count_nonzero(reference_array > value))
    ties = int(np.count_nonzero(reference_array == value))
    return 100.0 * (better + 0.5 * ties) / len(reference_array)


def performance_grade(percentile: float) -> str:
    """Map the canonical percentile to frozen presentation-only buckets."""
    if not 0 <= percentile <= 100:
        raise ValueError("performance percentile must be between zero and one hundred")
    if percentile >= 90:
        return "A"
    if percentile >= 70:
        return "B"
    if percentile >= 30:
        return "C"
    if percentile >= 10:
        return "D"
    return "F"


def game_evidence_summary(pmf: np.ndarray) -> dict[str, Any]:
    """Summarize a game-evidence PMF without exporting the full distribution."""
    pmf = _normalise(pmf)
    ranks = np.arange(1, len(pmf) + 1)
    intervals = {
        str(level): [
            _quantile(pmf, (1 - level / 100) / 2),
            _quantile(pmf, 1 - (1 - level / 100) / 2),
        ]
        for level in (50, 80, 95)
    }
    return {
        "rank_count": len(pmf),
        "expected_rank": float(np.dot(ranks, pmf)),
        "median_rank": _quantile(pmf, 0.5),
        "mode_rank": int(np.argmax(pmf) + 1),
        "interval_50": intervals["50"],
        "interval_80": intervals["80"],
        "interval_95": intervals["95"],
        "top5_probability": float(pmf[:5].sum()),
        "top10_probability": float(pmf[:10].sum()),
        "top25_probability": float(pmf[:25].sum()),
        "display_pmf": _display_pmf(pmf),
    }


def _bool(value: object) -> bool:
    return str(value).strip().casefold() in {"true", "1", "yes"}


def _kickoff_time_known(value: object) -> bool | None:
    """Translate CFBD's TBD flag into known kickoff certainty when present."""
    if isinstance(value, bool):
        return not value
    normalized = str(value).strip().casefold() if value is not None else ""
    if normalized in {"false", "0", "no"}:
        return True
    if normalized in {"true", "1", "yes"}:
        return False
    return None


def _int_or_none(value: object) -> int | None:
    if value is None or str(value).strip() in {"", "None", "null"}:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _week(value: object) -> int | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        week = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"unsupported schedule week: {value!r}") from error
    if week < 0:
        raise ValueError(f"unsupported schedule week: {value!r}")
    return week


def _schedule_datetime(value: object) -> datetime | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else None


def _future_at_snapshot(row: dict[str, str], metadata: dict[str, Any]) -> bool:
    """Treat an unscored schedule date as a UTC calendar anchor, not kickoff."""

    when = _schedule_datetime(row.get("startDate"))
    if when is None:
        return False
    cutoff_value = metadata.get("effective_cutoff")
    if cutoff_value is None:
        return True
    cutoff = _schedule_datetime(cutoff_value)
    if cutoff is None:
        return False
    if _bool(row.get("completed")):
        return when > cutoff
    return when.astimezone(UTC).date() >= cutoff.astimezone(UTC).date()


def schedule_season_type(row: dict[str, str]) -> str:
    """Treat missing season types on legacy schedules as regular season."""
    return (row.get("seasonType") or "regular").casefold()


def _schedule_state(
    row: dict[str, str], metadata: dict[str, Any],
    schedule_source: dict[str, str] | None = None,
) -> str:
    """Classify a scheduled game without consulting later results."""
    if schedule_season_type(row) not in {"regular", "postseason"}:
        return "out_of_scope"
    status = str(row.get("status") or row.get("gameStatus", "") or "").casefold()
    if "cancel" in status or "postpon" in status:
        return "cancelled"
    game_id = str(row.get("id", ""))
    if any(
        isinstance(item, Mapping) and str(item.get("game_id", "")) == game_id
        for item in metadata.get("game_evidence_exclusions", [])
    ):
        return "unresolved"
    if metadata.get("snapshot_type") == "preseason":
        return "future"
    when = _schedule_datetime(row.get("startDate"))
    cutoff = _schedule_datetime(metadata.get("effective_cutoff"))
    if when is None or cutoff is None:
        return "unresolved"
    if when.astimezone(UTC).date() > cutoff.astimezone(UTC).date():
        return "future"
    if _bool(row.get("completed")):
        return "completed" if _result_available(row, metadata, schedule_source) else "unresolved"
    if _future_at_snapshot(row, metadata):
        return "future"
    return "unresolved"


def _result_available(
    row: dict[str, str], metadata: dict[str, Any],
    schedule_source: dict[str, str] | None = None,
) -> bool:
    """Whether the score is fixed by the selected snapshot's source boundary."""
    if metadata.get("snapshot_type") == "preseason" or not _bool(row.get("completed")):
        return False
    if _int_or_none(row.get("homePoints")) is None or _int_or_none(row.get("awayPoints")) is None:
        return False
    when = _schedule_datetime(row.get("startDate"))
    cutoff = _schedule_datetime(metadata.get("effective_cutoff"))
    if when is None or cutoff is None or when > cutoff:
        return False
    if str(row.get("id", "")) in {str(value) for value in metadata.get("included_game_ids", [])}:
        return True
    return known_unmodeled_result(
        game_date=when,
        cutoff=cutoff,
        snapshot_type=metadata.get("snapshot_type"),
        source_mode=metadata.get("source_mode"),
        schedule_source=schedule_source,
        game_corpus_sha256=metadata.get("game_corpus_sha256"),
        source_available_at=_schedule_datetime(
            metadata.get("combined_source_available_at", metadata.get("source_retrieved_at"))
        ),
    )


def _prediction_source(metadata: dict[str, Any]) -> str:
    family = str(metadata.get("prior_family", "context"))
    if family == "history":
        return PREDICTION_SOURCE_HISTORY
    return PREDICTION_SOURCE_CONTEXT


def _result_and_score(
    row: dict[str, str], focal_id: str, *, reveal: bool
) -> tuple[str | None, dict[str, int] | None]:
    home_points = _int_or_none(row.get("homePoints"))
    away_points = _int_or_none(row.get("awayPoints"))
    if not reveal or home_points is None or away_points is None:
        return None, None
    focal_home = row["homeId"] == focal_id
    focal_points, opponent_points = (
        (home_points, away_points) if focal_home else (away_points, home_points)
    )
    result = "W" if focal_points > opponent_points else "L" if focal_points < opponent_points else "T"
    return result, {"team": focal_points, "opponent": opponent_points}


def _completed_regular_records(
    rows: list[dict[str, str]], fbs_team_ids: set[str]
) -> dict[str, CompletedRecord]:
    """Count durably fixed regular-season records for known FBS teams."""
    counts = {team_id: [0, 0, 0] for team_id in fbs_team_ids}
    for row in rows:
        if schedule_season_type(row) != "regular":
            continue
        home_id, away_id = row.get("homeId", ""), row.get("awayId", "")
        home_points = _int_or_none(row.get("homePoints"))
        away_points = _int_or_none(row.get("awayPoints"))
        if home_points is None or away_points is None:
            continue
        # Record truth is separate from model-evidence membership. A known FBS
        # team gets credit for a durably scored regular-season game even when
        # that game was excluded from Historical Likelihood evidence.
        home_is_fbs = home_id in fbs_team_ids
        away_is_fbs = away_id in fbs_team_ids
        if home_points == away_points:
            if home_is_fbs:
                counts[home_id][2] += 1
            if away_is_fbs:
                counts[away_id][2] += 1
        elif home_points > away_points:
            if home_is_fbs:
                counts[home_id][0] += 1
            if away_is_fbs:
                counts[away_id][1] += 1
        else:
            if home_is_fbs:
                counts[home_id][1] += 1
            if away_is_fbs:
                counts[away_id][0] += 1
    return {
        team_id: CompletedRecord(wins, losses, ties)
        for team_id, (wins, losses, ties) in counts.items()
    }


def _future_prediction_record(
    item: tuple[
        dict[str, str],
        ScheduledGame,
        Team,
        Team,
        LikelihoodV1,
        str,
        str,
    ]
) -> tuple[str, dict[str, Any]]:
    row, scheduled, home, away, likelihood, source, snapshot_id = item
    summary = predict_game(scheduled, home, away, likelihood)
    display = margin_display_distribution(scheduled, home, away, likelihood)
    return scheduled.game_id, {
        "game_id": scheduled.game_id,
        "prediction_source": source,
        "source_snapshot_id": snapshot_id,
        "home_team_id": scheduled.home_id,
        "home_team_name": row.get("homeTeam", scheduled.home_id),
        "home_subdivision": scheduled.home_subdivision,
        "away_team_id": scheduled.away_id,
        "away_team_name": row.get("awayTeam", scheduled.away_id),
        "away_subdivision": scheduled.away_subdivision,
        "neutral_site": scheduled.neutral_site,
        "display_distribution": display,
        **summary.as_dict(),
    }


def build_team_season_artifact(
    *,
    root: Path,
    metadata: dict[str, Any],
    teams: list[Team] | tuple[Team, ...],
    team_rows: dict[str, dict[str, str]],
    games: list[Game] | tuple[Game, ...],
    included_rows: list[dict[str, str]],
    posterior: PosteriorResult,
    likelihood: LikelihoodV1 | None,
    likelihood_sha256: str | None = None,
    prediction_source: str | None = None,
    season_simulation_config: SeasonSimulationConfig | None = None,
    schedule_rows: list[dict[str, str]] | None = None,
    schedule_source: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build the compact, snapshot-aware team-season source artifact.

    The schedule defaults to the processed corpus so future rows can be
    represented without revealing scores; replay callers can provide frozen
    source rows instead. Ratings are generated only for completed games in
    ``included_rows`` and use the BP state passed by the snapshot builder.
    Eligible future games receive one canonical compact posterior-predictive
    summary in ``future_predictions``; schedule entries reference it by game
    ID rather than duplicating the summary.
    """
    fbs_teams = {team.team_id: team for team in teams if team.subdivision == "fbs"}
    rank_count = len(next(iter(fbs_teams.values())).prior) if fbs_teams else 0
    teams_by_id = {team.team_id: team for team in teams}
    prediction_teams_by_id = posterior_prediction_teams(teams, posterior.pmfs)
    included_ids = {str(row["id"]) for row in included_rows}
    game_by_id = {game.game_id: game for game in games}
    source = prediction_source or _prediction_source(metadata)
    if source not in {PREDICTION_SOURCE_CONTEXT, PREDICTION_SOURCE_HISTORY}:
        raise ValueError(f"unsupported future-prediction source: {source}")
    ratings: dict[tuple[str, str], dict[str, Any]] = {}
    if likelihood is not None:
        for game in games:
            for focal_id in (game.home_id, game.away_id):
                if focal_id in fbs_teams:
                    ratings[game.game_id, focal_id] = game_evidence_summary(
                        game_evidence_pmf(game, focal_id, list(teams), likelihood, posterior)
                    )

    retrospective_expectations = None
    if likelihood is not None:
        retrospective_expectations = build_retrospective_game_expectations(
            metadata=metadata,
            teams=teams,
            games=games,
            posterior=posterior,
            likelihood=likelihood,
            likelihood_sha256=likelihood_sha256,
        )

    performance_reference = [
        float(rating["expected_rank"]) for rating in ratings.values()
    ]
    for rating in ratings.values():
        percentile = performance_percentile(
            float(rating["expected_rank"]), performance_reference
        )
        rating["performance_percentile"] = percentile
        rating["performance_grade"] = performance_grade(percentile)

    schedule_path = root / "data/processed/cfbd/games.csv"
    if schedule_rows is None:
        schedule_corpus_sha256 = (
            hashlib.sha256(schedule_path.read_bytes()).hexdigest()
            if schedule_path.is_file()
            else None
        )
        schedule: list[dict[str, str]] = []
        if schedule_path.is_file():
            with schedule_path.open(newline="", encoding="utf-8") as handle:
                schedule = list(csv.DictReader(handle))
        resolved_schedule_source = {
            "kind": "current_processed_schedule",
            "path": "data/processed/cfbd/games.csv",
            "sha256": schedule_corpus_sha256 or "",
        }
    else:
        schedule = [dict(row) for row in schedule_rows]
        schedule_corpus_sha256 = (
            schedule_source.get("sha256")
            if schedule_source is not None
            else hashlib.sha256(
                json.dumps(schedule, sort_keys=True, separators=(",", ":")).encode(
                    "utf-8"
                )
            ).hexdigest()
        )
        resolved_schedule_source = schedule_source or {
            "kind": "frozen_included_games",
            "path": "included_games.csv",
            "sha256": schedule_corpus_sha256,
        }

    for row in schedule:
        if str(row.get("season", "")) != str(metadata["season"]):
            continue
        when = _schedule_datetime(row.get("startDate"))
        if when is None or when.utcoffset() is None:
            raise ValueError(
                f"schedule game {row.get('id')} needs a timezone-aware date"
            )
        if not _bool(row.get("completed")) and when.utcoffset().total_seconds() != 0:
            raise ValueError(
                f"unscored schedule game {row.get('id')} needs a UTC calendar anchor"
            )

    future_simulation_games: list[ScheduledGame] = []
    fixed_regular_rows: list[dict[str, str]] = []
    excluded_schedule_games: list[dict[str, Any]] = []
    for row in schedule:
        if str(row.get("season", "")) != str(metadata["season"]):
            continue
        # Single-game predictions include bowls and playoffs. Season win totals
        # and all of their schedule accounting cover only the regular season.
        if schedule_season_type(row) != "regular":
            continue
        state = _schedule_state(row, metadata, resolved_schedule_source)
        game_id = str(row.get("id", ""))
        involves_fbs = (
            row.get("homeId", "") in fbs_teams
            or row.get("awayId", "") in fbs_teams
            or row.get("homeClassification", "").casefold() == "fbs"
            or row.get("awayClassification", "").casefold() == "fbs"
        )
        if not involves_fbs:
            continue
        if state == "completed":
            fixed_regular_rows.append(row)
            continue
        if state == "cancelled":
            excluded_schedule_games.append(
                {
                    "game_id": game_id,
                    "home_team_id": row.get("homeId", ""),
                    "away_team_id": row.get("awayId", ""),
                    "reason": "cancelled_or_postponed",
                }
            )
            continue
        if state == "unresolved" and _bool(row.get("completed")):
            evidence_exclusion = next(
                (
                    item
                    for item in metadata.get("game_evidence_exclusions", [])
                    if isinstance(item, Mapping)
                    and str(item.get("game_id", "")) == game_id
                ),
                None,
            )
            excluded_schedule_games.append(
                {
                    "game_id": game_id,
                    "home_team_id": row.get("homeId", ""),
                    "away_team_id": row.get("awayId", ""),
                    "reason": (
                        str(evidence_exclusion["reason"])
                        if evidence_exclusion is not None
                        else "result_not_confirmed_at_cutoff"
                    ),
                    **(
                        {
                            "replacement_game_ids": evidence_exclusion.get(
                                "replacement_game_ids", []
                            ),
                            "investigation_required": evidence_exclusion.get(
                                "investigation_required", False
                            ),
                        }
                        if evidence_exclusion is not None
                        else {}
                    ),
                }
            )
            continue
        future_simulation_games.append(
            ScheduledGame(
                game_id=game_id,
                home_id=row.get("homeId", ""),
                away_id=row.get("awayId", ""),
                home_subdivision=row.get("homeClassification", "").casefold(),
                away_subdivision=row.get("awayClassification", "").casefold(),
                neutral_site=_bool(row.get("neutralSite")),
                season_type=row.get("seasonType", "regular") or "regular",
                date=row.get("startDate"),
                schedule_status=state,
            )
        )

    future_predictions: dict[str, dict[str, Any]] = {}
    if likelihood is not None:
        prediction_inputs: list[
            tuple[
                dict[str, str],
                ScheduledGame,
                Team,
                Team,
                LikelihoodV1,
                str,
                str,
            ]
        ] = []
        seen_future_ids: set[str] = set()
        for row in schedule:
            if str(row.get("season", "")) != str(metadata["season"]):
                continue
            game_id = str(row.get("id", ""))
            schedule_state = _schedule_state(row, metadata, resolved_schedule_source)
            home_id, away_id = row.get("homeId", ""), row.get("awayId", "")
            home_subdivision = row.get("homeClassification", "").casefold()
            away_subdivision = row.get("awayClassification", "").casefold()
            eligible_matchup = home_subdivision in {"fbs", "fcs"} and away_subdivision in {
                "fbs",
                "fcs",
            }
            if (
                not game_id
                or game_id in included_ids
                or not eligible_matchup
                or schedule_state != "future"
                or not (home_id in teams_by_id and away_id in teams_by_id)
                or not (home_id in fbs_teams or away_id in fbs_teams)
            ):
                continue
            if game_id in seen_future_ids:
                raise ValueError(f"duplicate future schedule game ID: {game_id}")
            scheduled = ScheduledGame(
                game_id=game_id,
                home_id=home_id,
                away_id=away_id,
                home_subdivision=home_subdivision,
                away_subdivision=away_subdivision,
                neutral_site=_bool(row.get("neutralSite")),
                season_type=row.get("seasonType", "regular") or "regular",
                date=row.get("startDate"),
            )
            seen_future_ids.add(game_id)
            prediction_inputs.append(
                (
                    row,
                    scheduled,
                    prediction_teams_by_id[home_id],
                    prediction_teams_by_id[away_id],
                    likelihood,
                    source,
                    str(metadata["snapshot_id"]),
                )
            )
        workers = min(8, len(prediction_inputs))
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                records = executor.map(_future_prediction_record, prediction_inputs)
                future_predictions.update(records)
        else:
            future_predictions.update(
                _future_prediction_record(item) for item in prediction_inputs
            )

    team_games: dict[str, list[dict[str, Any]]] = {team_id: [] for team_id in fbs_teams}
    for row in schedule:
        if str(row.get("season", "")) != str(metadata["season"]):
            continue
        home_id, away_id = row.get("homeId", ""), row.get("awayId", "")
        focal_sides = [
            (home_id, away_id, "homeTeam", "awayTeam", "awayClassification", "awayConference"),
            (away_id, home_id, "awayTeam", "homeTeam", "homeClassification", "homeConference"),
        ]
        game_id = str(row.get("id", ""))
        schedule_state = _schedule_state(row, metadata, resolved_schedule_source)
        eligible_matchup = (
            row.get("homeClassification", "").casefold() in {"fbs", "fcs"}
            and row.get("awayClassification", "").casefold() in {"fbs", "fcs"}
        )
        modeled = (
            game_id in included_ids
            and eligible_matchup
            and game_id in game_by_id
        )
        # A completed score can be known at the cutoff without belonging to
        # the model evidence (for example, a lower-division opponent).
        reveal_completed_result = schedule_state in {"completed", "out_of_scope"} and _result_available(row, metadata, resolved_schedule_source)
        if reveal_completed_result and not eligible_matchup:
            display_state = "out_of_scope"
        elif schedule_state == "completed" and not reveal_completed_result:
            display_state = "unresolved"
        else:
            display_state = schedule_state
        for focal_id, opponent_id, focal_name_field, opponent_name_field, opponent_class_field, opponent_conf_field in focal_sides:
            if focal_id not in fbs_teams:
                continue
            # Unsupported schedule context remains visible, but its result is
            # redacted unless the snapshot explicitly included the game.
            result, score = _result_and_score(
                row,
                focal_id,
                reveal=reveal_completed_result,
            )
            entry: dict[str, Any] = {
                "game_id": game_id,
                "week": _week(row.get("week")),
                "date": row.get("startDate"),
                "game_state": display_state,
                "opponent_id": opponent_id,
                "opponent_name": row.get(opponent_name_field, ""),
                "opponent_classification": row.get(opponent_class_field, "").lower(),
                "opponent_conference": row.get(opponent_conf_field, ""),
                "site": "neutral" if _bool(row.get("neutralSite")) else "home" if focal_id == home_id else "away",
                "result": result,
                "score": score,
                "modeled": modeled,
                "game_rating": ratings.get((game_id, focal_id)) if modeled else None,
                "retrospective_expectation_id": (
                    game_id
                    if modeled
                    and retrospective_expectations is not None
                    and game_id in retrospective_expectations["games"]
                    else None
                ),
                "future_prediction_id": (
                    game_id if game_id in future_predictions else None
                ),
                "season_type": row.get("seasonType", ""),
                "conference_game": _bool(row.get("conferenceGame")),
            }
            kickoff_time_known = _kickoff_time_known(row.get("startTimeTBD"))
            if (
                resolved_schedule_source.get("kind") == "current_processed_schedule"
                and kickoff_time_known is None
            ):
                raise ValueError(
                    f"current CFBD schedule game {game_id} has missing or invalid "
                    "startTimeTBD; expected true or false"
                )
            if kickoff_time_known is not None:
                entry["kickoff_time_known"] = kickoff_time_known
            team_games[focal_id].append(entry)

    for entries in team_games.values():
        entries.sort(key=lambda entry: (_schedule_datetime(entry["date"]), str(entry["game_id"])))

    season_simulation = None
    if likelihood is not None:
        simulation_config = season_simulation_config or SeasonSimulationConfig()
        completed_records = _completed_regular_records(fixed_regular_rows, set(fbs_teams))
        season_simulation = simulate_season(
            teams,
            posterior.pmfs,
            future_simulation_games,
            completed_records,
            likelihood,
            config=simulation_config,
            prediction_source=source,
            provenance={
                "source_snapshot_id": metadata["snapshot_id"],
                "season": metadata["season"],
                "snapshot_type": metadata["snapshot_type"],
                "prior_family": metadata.get("prior_family"),
                "prior_model_version": metadata.get("prior_model_version"),
                "prior_artifact_sha256": metadata.get("prior_artifact_sha256"),
                "requested_cutoff": metadata.get("requested_cutoff"),
                "effective_cutoff": metadata.get("effective_cutoff"),
                "game_corpus_sha256": metadata.get("game_corpus_sha256"),
                "historical_likelihood_version": metadata.get(
                    "historical_likelihood_version", HISTORICAL_LIKELIHOOD_VERSION
                ),
                "prediction_source": source,
            },
            excluded_schedule_games=excluded_schedule_games,
        )

    return {
        "schema_version": TEAM_SEASON_SCHEMA_VERSION,
        "artifact_kind": "team_season",
        "snapshot_id": metadata["snapshot_id"],
        "season": metadata["season"],
        "snapshot_type": metadata["snapshot_type"],
        "anchor_family": "context",
        "source_context_snapshot_id": metadata["snapshot_id"],
        "requested_cutoff": metadata.get("requested_cutoff"),
        "effective_cutoff": metadata.get("effective_cutoff"),
        "source_retrieved_at": metadata.get("source_retrieved_at"),
        "source_mode": metadata.get("source_mode"),
        "combined_source_available_at": metadata.get("combined_source_available_at"),
        "source_retrieved_at_contract": metadata.get("source_retrieved_at_contract"),
        "source_retrieval_times": metadata.get("source_retrieval_times"),
        "source_response_hashes": metadata.get("source_response_hashes", {}),
        "game_corpus_sha256": metadata.get("game_corpus_sha256"),
        **(
            {"kickoff_time_certainty_version": metadata["kickoff_time_certainty_version"]}
            if metadata.get("kickoff_time_certainty_version") is not None
            else {}
        ),
        "schedule_source": resolved_schedule_source,
        "included_game_ids": sorted(included_ids),
        "historical_likelihood_version": metadata.get(
            "historical_likelihood_version", HISTORICAL_LIKELIHOOD_VERSION
        ),
        "prediction_schema_version": PREDICTION_SCHEMA_VERSION,
        "prediction_source": source,
        "prediction_provenance": {
            "source_snapshot_id": metadata["snapshot_id"],
            "season": metadata["season"],
            "snapshot_type": metadata["snapshot_type"],
            "prior_family": metadata.get("prior_family"),
            "effective_cutoff": metadata.get("effective_cutoff"),
            "game_corpus_sha256": metadata.get("game_corpus_sha256"),
            "included_game_ids": sorted(included_ids),
            "historical_likelihood_version": metadata.get(
                "historical_likelihood_version", HISTORICAL_LIKELIHOOD_VERSION
            ),
        },
        "season_simulation": season_simulation,
        "future_predictions": future_predictions,
        "retrospective_game_expectations": retrospective_expectations,
        "performance_axis": {
            "min_rank": 1,
            "max_rank": rank_count,
            "bins": PERFORMANCE_DISPLAY_BINS,
            "direction": "best_to_worst",
            "label": "inferred performance quality",
            "probability_encoding": {
                "type": "fixed_scale_integer",
                "scale": DISPLAY_PROBABILITY_SCALE,
                "normalization": "divide weights by scale",
                "total_weight": DISPLAY_PROBABILITY_SCALE,
            },
        },
        "performance_percentile": {
            "statistic": "game_rating.expected_rank",
            "direction": "lower_is_better",
            "reference_population": "eligible FBS team-game performances included by this snapshot",
            "reference_count": len(performance_reference),
            "tie_handling": "half credit for equal expected rank",
        },
        "future_margin_axis": {
            "min_margin": FUTURE_MARGIN_DISPLAY_MIN,
            "max_margin": FUTURE_MARGIN_DISPLAY_MAX,
            "bins": FUTURE_MARGIN_DISPLAY_BINS,
            "direction": "home_minus_away",
            "unit": "points",
            "tail_handling": "tail mass is retained separately from visible bins",
            "probability_encoding": {
                "type": "fixed_scale_integer",
                "scale": DISPLAY_PROBABILITY_SCALE,
                "normalization": "divide weights by scale",
                "total_weight": DISPLAY_PROBABILITY_SCALE,
            },
        },
        "rank_count": rank_count,
        "rating_definition": "normalize(single-game Historical Likelihood × opponent pair-cavity belief)",
        "loopy_bp_caveat": "The focal preseason prior is absent as a direct factor; loopy cycles can leave indirect feedback.",
        "rematch_definition": "All games in a grouped head-to-head pair use the same pair cavity; each game is rated independently.",
        "teams": {
            team_id: {
                "team_id": team_id,
                "team_name": team.name,
                "conference": team_rows.get(team_id, {}).get("conference", ""),
                "games": entries,
            }
            for team_id, team in sorted(fbs_teams.items())
            for entries in [team_games[team_id]]
        },
    }
