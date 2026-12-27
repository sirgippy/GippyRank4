from __future__ import annotations

import csv
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pytest

from gippyrank.data.game_evidence import reconcile_game_evidence_rows
from gippyrank.performance_snapshot import build_performance_snapshot
from gippyrank.posterior.engine import LikelihoodV1, Team, infer_posterior
from gippyrank.posterior.game_evidence import (
    _future_at_snapshot,
    _schedule_datetime,
    _schedule_state,
    _week,
    build_team_season_artifact,
)
from gippyrank.posterior.snapshots import (
    _scheduled_future_fcs_rows,
    build_snapshot,
    filter_games,
)
from gippyrank.site_data import SiteDataValidationError, build_site_data


def _write(path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _root(tmp_path: Path) -> Path:
    likelihood_path = (
        tmp_path / "data/processed/posterior/historical_likelihood_v1.json"
    )
    likelihood_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(
        Path(__file__).resolve().parents[1]
        / "data/processed/posterior/historical_likelihood_v1.json",
        likelihood_path,
    )
    prior_fields = [
        "season",
        "subdivision",
        "team_id",
        "team_name",
        "conference",
        "pmf",
    ]
    prior_rows = [
        {
            "season": 2026,
            "subdivision": "fbs",
            "team_id": "1",
            "team_name": "One",
            "conference": "A",
            "pmf": "[0.7,0.3]",
        },
        {
            "season": 2026,
            "subdivision": "fbs",
            "team_id": "2",
            "team_name": "Two",
            "conference": "A",
            "pmf": "[0.3,0.7]",
        },
    ]
    for family in ("context", "history"):
        roots = [family]
        if family == "context":
            roots.append("context_v1_3")
            roots.append("context_v1_4")
        for family_root in roots:
            _write(
                tmp_path
                / f"data/processed/preseason/{family_root}/annual/2026/predictions.csv",
                prior_fields,
                prior_rows,
            )
    fields = [
        "id",
        "season",
        "week",
        "seasonType",
        "startDate",
        "startTimeTBD",
        "completed",
        "neutralSite",
        "conferenceGame",
        "homeId",
        "homeTeam",
        "homeClassification",
        "homeConference",
        "homePoints",
        "awayId",
        "awayTeam",
        "awayClassification",
        "awayConference",
        "awayPoints",
    ]
    _write(
        tmp_path / "data/processed/cfbd/games.csv",
        fields,
        [
            {
                "id": "early",
                "season": 2026,
                "week": 1,
                "seasonType": "regular",
                "startDate": "2026-08-29T00:00:00Z",
                "startTimeTBD": "False",
                "completed": "True",
                "neutralSite": "False",
                "conferenceGame": "True",
                "homeId": "1",
                "homeTeam": "One",
                "homeClassification": "fbs",
                "homeConference": "A",
                "homePoints": 20,
                "awayId": "2",
                "awayTeam": "Two",
                "awayClassification": "fbs",
                "awayConference": "A",
                "awayPoints": 10,
            },
            {
                "id": "later",
                "season": 2026,
                "week": 2,
                "seasonType": "regular",
                "startDate": "2026-09-10T00:00:00Z",
                "startTimeTBD": "False",
                "completed": "True",
                "neutralSite": "False",
                "conferenceGame": "True",
                "homeId": "2",
                "homeTeam": "Two",
                "homeClassification": "fbs",
                "homeConference": "A",
                "homePoints": 24,
                "awayId": "1",
                "awayTeam": "One",
                "awayClassification": "fbs",
                "awayConference": "A",
                "awayPoints": 7,
            },
        ],
    )
    return tmp_path


@pytest.mark.parametrize("season_type", ["regular", "postseason"])
def test_completed_gameday_result_is_unresolved_until_included(
    season_type: str,
) -> None:
    row = {
        "id": "gameday",
        "seasonType": season_type,
        "startDate": "2026-10-10T00:00:00Z",
        "completed": "True",
        "homePoints": "31",
        "awayPoints": "17",
    }
    metadata = {
        "snapshot_type": "live",
        "effective_cutoff": "2026-10-10T12:00:00Z",
        "included_game_ids": [],
    }
    assert not _future_at_snapshot(row, metadata)
    assert _schedule_state(row, metadata) == "unresolved"
    metadata["included_game_ids"] = ["gameday"]
    assert _schedule_state(row, metadata) == "completed"
    metadata["effective_cutoff"] = "2026-10-09T12:00:00Z"
    metadata["included_game_ids"] = []
    assert _schedule_state(row, metadata) == "future"


def test_live_gameday_snapshot_consumes_known_same_day_score(tmp_path: Path) -> None:
    snapshot = build_snapshot(
        season=2026,
        cutoff=datetime(2026, 9, 10, 12, tzinfo=UTC),
        prior_family="context",
        snapshot_type="live",
        root=_root(tmp_path),
    )
    assert snapshot.metadata["included_game_ids"] == ["early", "later"]
    artifact = json.loads((snapshot.directory / "team_seasons.json").read_text())
    game = next(
        game for game in artifact["teams"]["1"]["games"] if game["game_id"] == "later"
    )
    assert game["game_state"] == "completed"
    assert game["score"] == {"team": 7, "opponent": 24}
    assert game["future_prediction_id"] is None


def test_team_season_schedule_preserves_kickoff_certainty(tmp_path: Path) -> None:
    root = _root(tmp_path)
    path = root / "data/processed/cfbd/games.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    known_time = dict(rows[0])
    known_time.update(
        id="known-time",
        week="3",
        startDate="2026-10-02T00:00:00Z",
        startTimeTBD="False",
        completed="False",
        homePoints="",
        awayPoints="",
    )
    tbd_time = dict(known_time)
    tbd_time.update(
        id="tbd-time",
        week="4",
        startDate="2026-10-03T16:00:00Z",
        startTimeTBD="True",
    )
    _write(path, fields, [*rows, known_time, tbd_time])

    snapshot = build_snapshot(
        season=2026,
        cutoff=date(2026, 9, 30),
        prior_family="context",
        snapshot_type="weekly",
        root=root,
    )
    artifact = json.loads((snapshot.directory / "team_seasons.json").read_text())
    games = {game["game_id"]: game for game in artifact["teams"]["1"]["games"]}
    with (snapshot.directory / "included_games.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        included_fields = csv.DictReader(handle).fieldnames or []

    assert games["known-time"]["kickoff_time_known"] is True
    assert games["tbd-time"]["kickoff_time_known"] is False
    assert "startTimeTBD" not in included_fields


def test_later_retrieval_cannot_prove_same_day_result_at_historical_cutoff(
    tmp_path: Path,
) -> None:
    games, rows, _, _ = filter_games(
        _root(tmp_path),
        2026,
        datetime(2026, 9, 10, 12, tzinfo=UTC),
        "live",
        source_retrieved_at=datetime(2026, 9, 11, 12, tzinfo=UTC),
    )
    assert games == []
    assert rows == []


def test_later_retrieval_cannot_prove_result_across_utc_midnight(
    tmp_path: Path,
) -> None:
    root = _root(tmp_path)
    path = root / "data/processed/cfbd/games.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    midnight_game = dict(rows[-1])
    midnight_game.update(id="midnight", startDate="2026-09-09T23:30:00Z")
    _write(path, fields, [*rows, midnight_game])
    cutoff = datetime(2026, 9, 10, 0, 15, tzinfo=UTC)
    games, included, _, _ = filter_games(
        root,
        2026,
        cutoff,
        "live",
        source_retrieved_at=datetime(2026, 9, 11, 12, tzinfo=UTC),
    )
    assert games == []
    assert included == []
    assert (
        _schedule_state(
            midnight_game,
            {
                "snapshot_type": "live",
                "effective_cutoff": cutoff.isoformat(),
                "source_retrieved_at": "2026-09-11T12:00:00+00:00",
                "included_game_ids": [],
            },
        )
        == "unresolved"
    )


def test_date_cutoff_includes_its_calendar_day(tmp_path: Path) -> None:
    games, _, _, _ = filter_games(_root(tmp_path), 2026, date(2026, 8, 29), "weekly")
    assert [game.game_id for game in games] == ["early"]


def test_schedule_datetime_requires_timezone() -> None:
    assert _schedule_datetime("2026-09-10T12:00:00") is None


@pytest.mark.parametrize(
    ("start_date", "message"),
    [
        ("2026-09-10T00:00:00", "timezone-aware date"),
        ("2026-09-10T00:00:00-05:00", "UTC calendar anchor"),
    ],
)
def test_producer_rejects_dates_that_publication_cannot_accept(
    tmp_path: Path, start_date: str, message: str
) -> None:
    root = _root(tmp_path)
    schedule_path = root / "data/processed/cfbd/games.csv"
    with schedule_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows[1]["completed"] = "False"
    rows[1]["homePoints"] = rows[1]["awayPoints"] = ""
    rows[1]["startDate"] = start_date
    _write(schedule_path, list(rows[0]), rows)
    with pytest.raises(ValueError, match=message):
        build_snapshot(
            season=2026,
            cutoff=date(2026, 9, 1),
            prior_family="context",
            snapshot_type="weekly",
            root=root,
        )


@pytest.mark.parametrize("week", ["Bowl", "-1"])
def test_producer_rejects_unsupported_week(week: str) -> None:
    with pytest.raises(ValueError, match="unsupported schedule week"):
        _week(week)


def test_team_artifact_hides_future_results_and_site_exports_lazy_path(
    tmp_path: Path,
) -> None:
    root = _root(tmp_path)
    snapshot = build_snapshot(
        season=2026,
        cutoff=date(2026, 9, 1),
        prior_family="context",
        snapshot_type="weekly",
        root=root,
    )
    artifact = json.loads((snapshot.directory / "team_seasons.json").read_text())
    games = artifact["teams"]["1"]["games"]
    assert [game["game_id"] for game in games] == ["early", "later"]
    early, later = games
    assert early["modeled"] and early["game_rating"] is not None
    assert early["retrospective_expectation_id"] == "early"
    assert len(early["game_rating"]["display_pmf"]) == 40
    assert sum(early["game_rating"]["display_pmf"]) == 1000
    assert 0 <= early["game_rating"]["performance_percentile"] <= 100
    assert early["game_rating"]["performance_grade"] in {"A", "B", "C", "D", "F"}
    assert artifact["performance_axis"] == {
        "bins": 40,
        "direction": "best_to_worst",
        "label": "inferred performance quality",
        "max_rank": 2,
        "min_rank": 1,
        "probability_encoding": {
            "normalization": "divide weights by scale",
            "scale": 1000,
            "total_weight": 1000,
            "type": "fixed_scale_integer",
        },
    }
    assert artifact["performance_percentile"]["reference_count"] == 2
    assert (
        later["result"] is None
        and later["score"] is None
        and later["game_rating"] is None
    )
    assert later["retrospective_expectation_id"] is None
    retrospective = artifact["retrospective_game_expectations"]
    assert retrospective["source_snapshot_id"] == snapshot.snapshot_id
    assert retrospective["effective_cutoff"] == snapshot.metadata["effective_cutoff"]
    assert set(retrospective["games"]) == {"early"}
    assert retrospective["games"]["early"]["actual_home_margin"] == 10
    assert (
        snapshot.metadata["retrospective_game_expectations_path"] == "team_seasons.json"
    )
    assert snapshot.metadata["retrospective_game_expectations_version"] == "2.0"
    prediction = artifact["future_predictions"][later["future_prediction_id"]]
    assert len(prediction["display_distribution"]["masses"]) == 40
    assert (
        sum(prediction["display_distribution"]["masses"])
        + prediction["display_distribution"]["lower_tail_probability"]
        + prediction["display_distribution"]["upper_tail_probability"]
        == 1000
    )
    assert early["future_prediction_id"] is None
    assert later["future_prediction_id"] == "later"
    prediction = artifact["future_predictions"]["later"]
    assert prediction["prediction_source"] == "predictive_context"
    assert prediction["home_team_id"] == "2"
    assert prediction["away_team_id"] == "1"
    assert prediction["margin_interval_50"][0] <= prediction["margin_interval_50"][1]
    assert prediction["home_win_probability"] + prediction[
        "away_win_probability"
    ] == pytest.approx(1.0)
    simulation = artifact["season_simulation"]
    assert simulation["artifact_kind"] == "season_simulation"
    assert (
        simulation["configuration"]["conditional_distribution_method"]
        == "exact_poisson_binomial"
    )
    assert simulation["latent_quality"]["held_fixed_throughout_universe"]
    assert simulation["teams"]["1"]["forecast_status"] == "available"
    assert sum(
        simulation["teams"]["1"]["record_probabilities"].values()
    ) == pytest.approx(1.0)
    assert simulation["teams"]["1"]["variance_decomposition"][
        "team_quality_fraction"
    ] + simulation["teams"]["1"]["variance_decomposition"][
        "game_randomness_fraction"
    ] == pytest.approx(1.0)

    config = root / "site/publish_config.json"
    config.parent.mkdir(parents=True)
    config.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "publication_slots": [{"id": "2026-09-01", "status": "official"}],
                "snapshots": [
                    {
                        "source": snapshot.directory.relative_to(root).as_posix(),
                        "display_label": "Test",
                        "publication_slot": "2026-09-01",
                    }
                ],
            }
        )
    )
    manifest = build_site_data(
        root=root, config_path=config, output_directory=root / "site/data"
    )
    entry = manifest["snapshots"][0]
    assert (
        entry["team_seasons_path"]
        == "data/team-seasons/2026-weekly-2026-09-01-context-v1.4.json"
    )
    assert (root / "site" / entry["team_seasons_path"]).is_file()
    assert entry["completed_visualization_bytes"] > 0
    assert entry["completed_visualization_bytes_per_game"] > 0
    assert entry["future_visualization_bytes"] > 0
    assert entry["future_visualization_bytes_per_game"] > 0
    assert entry["retrospective_game_expectation_count"] == 1
    assert entry["retrospective_game_expectation_bytes"] > 0
    assert entry["retrospective_visualization_bytes"] > 0
    published_team_seasons = json.loads(
        (root / "site" / entry["team_seasons_path"]).read_text(encoding="utf-8")
    )
    assert set(published_team_seasons["retrospective_game_expectations"]["games"]) == {
        "early"
    }
    assert manifest["payload_stats"]["initial_rankings_page_bytes"] == sum(
        (root / "site" / item["data_path"]).stat().st_size
        for item in manifest["snapshots"]
    )


@pytest.mark.parametrize("lineage_suffix", [None, "replay~2"])
def test_publication_stages_snapshot_id_with_positive_utc_offset(
    tmp_path: Path,
    lineage_suffix: str | None,
) -> None:
    root = _root(tmp_path)
    cutoff = datetime.fromisoformat("2026-09-01T02:00:00+02:00")
    snapshot = build_snapshot(
        season=2026,
        cutoff=cutoff,
        prior_family="context",
        snapshot_type="weekly",
        root=root,
        lineage_suffix=lineage_suffix,
    )
    snapshot_id = "2026-weekly-2026-09-01T02-00-00+02-00-context-v1.4"
    if lineage_suffix is not None:
        snapshot_id = f"{snapshot_id}-{lineage_suffix}"
    assert snapshot.snapshot_id == snapshot_id
    site = root / "site"
    site.mkdir()
    config = site / "publish_config.json"
    config.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "publication_slots": [{"id": "week-1", "status": "official"}],
                "snapshots": [
                    {
                        "source": snapshot.directory.relative_to(root).as_posix(),
                        "display_label": "Week 1",
                        "publication_slot": "week-1",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    build_site_data(root=root, config_path=config, output_directory=site / "data")
    staged = root / "pages"
    packager = Path(__file__).resolve().parents[1] / "scripts/package_pages.py"
    subprocess.run([sys.executable, str(packager), str(site), str(staged)], check=True)

    api = staged / "api"
    inventory = json.loads((api / "publications.json").read_bytes())
    (entry,) = inventory["publications"]
    assert entry["snapshot_id"] == snapshot_id
    assert datetime.fromisoformat(entry["effective_cutoff"]) == cutoff
    assert entry["rankings_path"] == f"rankings/{snapshot_id}.json"
    assert entry["prediction_weeks"]["2"] == f"predictions/{snapshot_id}/2.json"
    rankings = json.loads((api / entry["rankings_path"]).read_bytes())
    assert rankings["snapshot_id"] == snapshot_id
    assert len(rankings["rankings"]) == 2
    week = json.loads((api / entry["prediction_weeks"]["2"]).read_bytes())
    assert week["snapshot_id"] == snapshot_id
    assert week["games"][0]["prediction"] is not None


def test_future_predictions_use_posterior_after_completed_evidence(
    tmp_path: Path,
) -> None:
    root = _root(tmp_path)
    likelihood = LikelihoodV1(np.r_[10.0, np.zeros(33)], 1.0, 15.0)
    before_evidence = build_snapshot(
        season=2026,
        cutoff=date(2026, 8, 28),
        prior_family="context",
        snapshot_type="weekly",
        root=root,
        likelihood=likelihood,
    )
    after_evidence = build_snapshot(
        season=2026,
        cutoff=date(2026, 9, 1),
        prior_family="context",
        snapshot_type="weekly",
        root=root,
        likelihood=likelihood,
    )

    before = json.loads(
        (before_evidence.directory / "team_seasons.json").read_text(encoding="utf-8")
    )
    after = json.loads(
        (after_evidence.directory / "team_seasons.json").read_text(encoding="utf-8")
    )
    before_margin = before["future_predictions"]["later"]["expected_home_margin"]
    after_margin = after["future_predictions"]["later"]["expected_home_margin"]

    assert before["included_game_ids"] == []
    assert after["included_game_ids"] == ["early"]
    assert after_margin != pytest.approx(before_margin)


@pytest.mark.parametrize("season_type", ["regular", "postseason"])
def test_postponements_skip_predictions_and_future_fcs_fallbacks(
    tmp_path: Path, season_type: str
) -> None:
    root = _root(tmp_path)
    path = root / "data/processed/cfbd/games.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    future = dict(
        rows[0],
        seasonType=season_type,
        week="3",
        startDate="2026-12-30T18:00:00Z",
        completed="False",
        homePoints="",
        awayPoints="",
    )
    cross = dict(future, awayId="3", awayTeam="Three", awayClassification="fcs")
    fixtures = [
        dict(future, id="ppd", status="PPD"),
        dict(future, id="game-ppd", gameStatus="PPD"),
        dict(cross, id="fcs-ppd", status="ppd"),
        dict(cross, id="fcs-game-ppd", gameStatus="PPD"),
        dict(cross, id="masked", status="TBD", gameStatus="Postponed"),
        dict(cross, id="scheduled", awayId="4", awayTeam="Four", status="Scheduled"),
    ]
    _write(path, [*rows[0], "status", "gameStatus"], [*rows, *fixtures])
    snapshot = build_snapshot(
        season=2026,
        cutoff=date(2026, 12, 26),
        prior_family="context",
        snapshot_type="weekly",
        root=root,
    )
    assert snapshot.metadata["fcs_fallback_team_ids"] == ["4"]
    artifact = json.loads((snapshot.directory / "team_seasons.json").read_text())
    games = {game["game_id"]: game for game in artifact["teams"]["1"]["games"]}
    assert set(artifact["future_predictions"]) == {"scheduled"}
    assert games["scheduled"]["game_state"] == "future"
    cancelled = {row["id"] for row in fixtures} - {"scheduled"}
    for game_id in cancelled:
        assert games[game_id]["game_state"] == "cancelled"
        assert games[game_id]["future_prediction_id"] is None
    scope = artifact["season_simulation"]["season_scope"]
    assert scope["future_game_ids"] == (
        ["scheduled"] if season_type == "regular" else []
    )
    assert {row["game_id"] for row in scope["excluded_schedule_games"]} == (
        cancelled if season_type == "regular" else set()
    )


@pytest.mark.parametrize("season_type", ["regular", "postseason"])
@pytest.mark.parametrize(
    ("status", "game_status"),
    [("Scheduled", "PPD"), ("Cancelled", "Live"), ("Scheduled", "Final")],
)
def test_conflicting_statuses_fail_in_evidence_schedule_and_future_fcs_lookup(
    tmp_path: Path, season_type: str, status: str, game_status: str
) -> None:
    row = {
        "id": "conflict",
        "season": "2026",
        "seasonType": season_type,
        "homeClassification": "fbs",
        "awayClassification": "fcs",
        "startDate": "2026-12-30T18:00:00Z",
        "completed": "False",
        "status": status,
        "gameStatus": game_status,
    }
    _write(tmp_path / "data/processed/cfbd/games.csv", list(row), [row])
    message = "CFBD game conflict has conflicting status fields"
    with pytest.raises(ValueError, match=message):
        reconcile_game_evidence_rows([row])
    with pytest.raises(ValueError, match=message):
        _schedule_state(row, {"snapshot_type": "preseason"})
    with pytest.raises(ValueError, match=message):
        _scheduled_future_fcs_rows(tmp_path, 2026, date(2026, 12, 26), "weekly")


def test_postseason_predictions_stay_out_of_regular_season_accounting(
    tmp_path: Path,
) -> None:
    root = _root(tmp_path)
    path = root / "data/processed/cfbd/games.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    bowl = dict(
        rows[1],
        id="bowl",
        seasonType="postseason",
        week="1",
        startDate="2027-01-01T19:00:00Z",
        neutralSite="True",
        completed="False",
        homePoints="",
        awayPoints="",
    )
    _write(
        path,
        [*rows[0], "status"],
        [
            *rows,
            dict(
                rows[0],
                id="played",
                seasonType="postseason",
                startDate="2026-12-19T19:00:00Z",
            ),
            bowl,
            dict(bowl, id="cancelled", status="Postponed"),
            dict(bowl, id="pending", startDate="2026-12-20T19:00:00Z"),
            dict(bowl, id="unsupported", awayId="99", awayClassification="dii"),
            dict(
                bowl, id="cross", awayId="3", awayTeam="Three", awayClassification="fcs"
            ),
            dict(bowl, id="other", seasonType="exhibition"),
        ],
    )
    snapshot = build_snapshot(
        season=2026,
        cutoff=date(2026, 12, 26),
        prior_family="context",
        snapshot_type="weekly",
        root=root,
    )
    artifact = json.loads((snapshot.directory / "team_seasons.json").read_text())
    games = {game["game_id"]: game for game in artifact["teams"]["2"]["games"]}
    assert set(artifact["future_predictions"]) == {"bowl", "cross"}
    assert games["played"]["game_state"] == "completed"
    assert games["played"]["result"] == "L"
    assert games["played"]["game_rating"] is not None
    assert games["bowl"]["game_state"] == "future"
    assert games["cross"]["future_prediction_id"] == "cross"
    assert games["cancelled"]["game_state"] == "cancelled"
    assert games["pending"]["game_state"] == "unresolved"
    assert games["other"]["game_state"] == "out_of_scope"
    simulation = artifact["season_simulation"]
    assert simulation["season_scope"]["forecast_scope_game_ids"] == []
    assert simulation["season_scope"]["excluded_schedule_games"] == []
    assert simulation["teams"]["2"]["forecast_scope_games"] == 2
    assert simulation["teams"]["2"]["forecast_status"] == "available"


def test_unresolved_future_schedule_is_fail_closed_for_season_forecast(
    tmp_path: Path,
) -> None:
    root = _root(tmp_path)
    schedule_path = root / "data/processed/cfbd/games.csv"
    with schedule_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if row["id"] == "later":
            row["awayClassification"] = ""
    _write(schedule_path, list(rows[0]), rows)

    snapshot = build_snapshot(
        season=2026,
        cutoff=date(2026, 9, 1),
        prior_family="context",
        snapshot_type="weekly",
        root=root,
    )
    artifact = json.loads((snapshot.directory / "team_seasons.json").read_text())

    assert artifact["season_simulation"]["season_scope"]["future_game_count"] == 1
    assert artifact["season_simulation"]["game_marginals"] == {}
    assert (
        artifact["season_simulation"]["teams"]["1"]["forecast_status"] == "unavailable"
    )
    assert (
        artifact["season_simulation"]["teams"]["1"]["unsupported_games"][0]["reason"]
        == "unsupported_subdivision"
    )


def test_schedule_accounting_keeps_unresolved_and_excluded_completed_games(
    tmp_path: Path,
) -> None:
    root = _root(tmp_path)
    schedule_path = root / "data/processed/cfbd/games.csv"
    with schedule_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows.extend(
        [
            {
                **rows[0],
                "id": "excluded-completed",
                "startDate": "2026-08-30T00:00:00Z",
                "completed": "True",
                "homeId": "1",
                "homeTeam": "One",
                "homeClassification": "fbs",
                "homePoints": "17",
                "awayId": "99",
                "awayTeam": "Lower",
                "awayClassification": "dii",
                "awayConference": "Lower",
                "awayPoints": "3",
            },
            {
                **rows[0],
                "id": "unresolved-before-cutoff",
                "startDate": "2026-08-31T00:00:00Z",
                "completed": "False",
                "homeId": "1",
                "homeTeam": "One",
                "homeClassification": "fbs",
                "homePoints": "",
                "awayId": "2",
                "awayTeam": "Two",
                "awayClassification": "fbs",
                "awayPoints": "",
            },
        ]
    )
    _write(schedule_path, list(rows[0]), rows)

    snapshot = build_snapshot(
        season=2026,
        cutoff=date(2026, 9, 1),
        prior_family="context",
        snapshot_type="weekly",
        root=root,
    )
    simulation = json.loads((snapshot.directory / "team_seasons.json").read_text())[
        "season_simulation"
    ]
    scope = simulation["season_scope"]
    summary = simulation["teams"]["1"]

    assert scope["future_game_ids"] == ["later"]
    assert scope["unresolved_game_ids"] == ["unresolved-before-cutoff"]
    assert scope["forecast_scope_game_count"] == 2
    assert summary["completed_wins"] == 2
    assert summary["completed_regular_season_games"] == 2
    assert summary["remaining_games"] == 2
    assert summary["forecast_scope_games"] == 4
    assert summary["forecast_status"] == "unavailable"


def test_team_artifact_provenance_mismatch_fails_closed(tmp_path: Path) -> None:
    root = _root(tmp_path)
    snapshot = build_snapshot(
        season=2026,
        cutoff=date(2026, 9, 1),
        prior_family="context",
        snapshot_type="weekly",
        root=root,
    )
    artifact_path = snapshot.directory / "team_seasons.json"
    artifact = json.loads(artifact_path.read_text())
    artifact["game_corpus_sha256"] = "wrong"
    artifact_path.write_text(json.dumps(artifact), encoding="utf-8")
    config = root / "site/publish_config.json"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "publication_slots": [{"id": "2026-09-01", "status": "official"}],
                "snapshots": [
                    {
                        "source": snapshot.directory.relative_to(root).as_posix(),
                        "display_label": "Test",
                        "publication_slot": "2026-09-01",
                    }
                ],
            }
        )
    )
    with pytest.raises(SiteDataValidationError, match="provenance mismatch"):
        build_site_data(
            root=root, config_path=config, output_directory=root / "site/data"
        )


def test_declared_season_simulation_missing_fails_closed(tmp_path: Path) -> None:
    root = _root(tmp_path)
    snapshot = build_snapshot(
        season=2026,
        cutoff=date(2026, 9, 1),
        prior_family="context",
        snapshot_type="weekly",
        root=root,
    )
    artifact_path = snapshot.directory / "team_seasons.json"
    artifact = json.loads(artifact_path.read_text())
    artifact["season_simulation"] = None
    artifact_path.write_text(json.dumps(artifact), encoding="utf-8")
    config = root / "site/publish_config.json"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "publication_slots": [{"id": "2026-09-01", "status": "official"}],
                "snapshots": [
                    {
                        "source": snapshot.directory.relative_to(root).as_posix(),
                        "display_label": "Test",
                        "publication_slot": "2026-09-01",
                    }
                ],
            }
        )
    )
    with pytest.raises(SiteDataValidationError, match="declared but missing"):
        build_site_data(
            root=root, config_path=config, output_directory=root / "site/data"
        )


def test_declared_team_artifact_missing_fails_closed(tmp_path: Path) -> None:
    root = _root(tmp_path)
    snapshot = build_snapshot(
        season=2026,
        cutoff=date(2026, 9, 1),
        prior_family="context",
        snapshot_type="weekly",
        root=root,
    )
    (snapshot.directory / "team_seasons.json").unlink()
    config = root / "site/publish_config.json"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "publication_slots": [{"id": "2026-09-01", "status": "official"}],
                "snapshots": [
                    {
                        "source": snapshot.directory.relative_to(root).as_posix(),
                        "display_label": "Test",
                        "publication_slot": "2026-09-01",
                    }
                ],
            }
        )
    )
    with pytest.raises(
        SiteDataValidationError, match="declared team-season artifact is unavailable"
    ):
        build_site_data(
            root=root, config_path=config, output_directory=root / "site/data"
        )


def test_started_but_unincluded_game_stays_redacted(tmp_path: Path) -> None:
    root = _root(tmp_path)
    _write(
        root / "data/processed/cfbd/games.csv",
        [
            "id",
            "season",
            "week",
            "seasonType",
            "startDate",
            "startTimeTBD",
            "completed",
            "neutralSite",
            "conferenceGame",
            "homeId",
            "homeTeam",
            "homeClassification",
            "homeConference",
            "homePoints",
            "awayId",
            "awayTeam",
            "awayClassification",
            "awayConference",
            "awayPoints",
        ],
        [
            {
                "id": "started",
                "season": 2026,
                "week": 1,
                "seasonType": "regular",
                "startDate": "2026-09-01T12:00:00Z",
                "startTimeTBD": "False",
                "completed": "True",
                "neutralSite": "False",
                "conferenceGame": "True",
                "homeId": "1",
                "homeTeam": "One",
                "homeClassification": "fbs",
                "homeConference": "A",
                "homePoints": 15,
                "awayId": "2",
                "awayTeam": "Two",
                "awayClassification": "fbs",
                "awayConference": "A",
                "awayPoints": 34,
            }
        ],
    )
    teams = [
        Team("1", "One", "fbs", np.array([0.7, 0.3])),
        Team("2", "Two", "fbs", np.array([0.3, 0.7])),
    ]
    posterior = infer_posterior(teams, [], LikelihoodV1(np.zeros(34), 1.0, 15.0))
    artifact = build_team_season_artifact(
        root=root,
        metadata={
            "snapshot_id": "2026-weekly-test-context",
            "season": 2026,
            "snapshot_type": "weekly",
            "requested_cutoff": "2026-09-01T23:59:59+00:00",
            "effective_cutoff": "2026-09-01T23:59:59+00:00",
            "source_retrieved_at": None,
            "source_retrieval_times": {},
            "source_response_hashes": {},
            "game_corpus_sha256": "historical-evidence-corpus",
            "included_game_ids": [],
        },
        teams=teams,
        team_rows={"1": {"conference": "A"}, "2": {"conference": "A"}},
        games=[],
        included_rows=[],
        posterior=posterior,
        likelihood=None,
    )
    for team in artifact["teams"].values():
        game = team["games"][0]
        assert game["opponent_name"] in {"One", "Two"}
        assert game["result"] is None
        assert game["score"] is None
        assert game["game_rating"] is None
        assert not game["modeled"]


def test_current_processed_schedule_requires_valid_kickoff_certainty(
    tmp_path: Path,
) -> None:
    root = _root(tmp_path)
    schedule_path = root / "data/processed/cfbd/games.csv"
    with schedule_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    rows[0]["startTimeTBD"] = ""
    _write(schedule_path, fields, rows)
    teams = [
        Team("1", "One", "fbs", np.array([0.7, 0.3])),
        Team("2", "Two", "fbs", np.array([0.3, 0.7])),
    ]
    posterior = infer_posterior(teams, [], LikelihoodV1(np.zeros(34), 1.0, 15.0))

    with pytest.raises(
        ValueError, match="current CFBD schedule game early.*startTimeTBD"
    ):
        build_team_season_artifact(
            root=root,
            metadata={
                "snapshot_id": "2026-weekly-current-source-context",
                "season": 2026,
                "snapshot_type": "weekly",
                "requested_cutoff": "2026-09-01T00:00:00+00:00",
                "effective_cutoff": "2026-09-01T00:00:00+00:00",
                "source_retrieved_at": None,
                "source_retrieval_times": {},
                "source_response_hashes": {},
                "game_corpus_sha256": "current-source-corpus",
                "included_game_ids": [],
            },
            teams=teams,
            team_rows={"1": {"conference": "A"}, "2": {"conference": "A"}},
            games=[],
            included_rows=[],
            posterior=posterior,
            likelihood=None,
        )


@pytest.mark.parametrize(
    ("source_mode", "retrieved_at", "known"),
    [
        ("current_cached_cfbd", "2026-09-02T12:00:00+00:00", False),
        ("current_cached_cfbd", "2026-08-31T12:00:00+00:00", True),
        ("historical_frozen", None, True),
    ],
)
def test_completed_lower_division_score_requires_available_source_but_not_model_membership(
    tmp_path: Path,
    source_mode: str,
    retrieved_at: str | None,
    known: bool,
) -> None:
    root = _root(tmp_path)
    schedule_path = root / "data/processed/cfbd/games.csv"
    with schedule_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    lower = dict(rows[0])
    lower.update(
        {
            "id": "lower-division",
            "homeId": "1",
            "homeTeam": "One",
            "homeClassification": "fbs",
            "homePoints": "31",
            "awayId": "3",
            "awayTeam": "Three",
            "awayClassification": "ii",
            "awayConference": "Division II",
            "awayPoints": "7",
        }
    )
    rows.append(lower)
    _write(schedule_path, list(rows[0]), rows)
    teams = [
        Team("1", "One", "fbs", np.array([0.7, 0.3])),
        Team("2", "Two", "fbs", np.array([0.3, 0.7])),
    ]
    posterior = infer_posterior(teams, [], LikelihoodV1(np.zeros(34), 1.0, 15.0))
    artifact = build_team_season_artifact(
        root=root,
        metadata={
            "snapshot_id": "2026-weekly-lower-division-context",
            "season": 2026,
            "snapshot_type": "weekly",
            "requested_cutoff": "2026-09-01T23:59:59+00:00",
            "effective_cutoff": "2026-09-01T23:59:59+00:00",
            "source_retrieved_at": retrieved_at,
            "combined_source_available_at": retrieved_at,
            "source_mode": source_mode,
            "source_retrieval_times": {},
            "source_response_hashes": {},
            "game_corpus_sha256": hashlib.sha256(
                schedule_path.read_bytes()
            ).hexdigest(),
            "included_game_ids": [],
        },
        teams=teams,
        team_rows={"1": {"conference": "A"}, "2": {"conference": "A"}},
        games=[],
        included_rows=[],
        posterior=posterior,
        likelihood=None,
    )
    game = next(
        game
        for game in artifact["teams"]["1"]["games"]
        if game["game_id"] == "lower-division"
    )
    assert game["game_state"] == ("out_of_scope" if known else "unresolved")
    assert game["result"] == ("W" if known else None)
    assert game["score"] == ({"team": 31, "opponent": 7} if known else None)
    assert game["game_rating"] is None
    assert game["retrospective_expectation_id"] is None
    assert not game["modeled"]


def test_known_unmodeled_result_exports_with_local_time(tmp_path: Path) -> None:
    root = _root(tmp_path)
    schedule_path = root / "data/processed/cfbd/games.csv"
    with schedule_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    lower = dict(rows[0])
    lower.update(
        {
            "id": "known-lower-division",
            "homeId": "1",
            "homeTeam": "One",
            "homeClassification": "fbs",
            "homePoints": "31",
            "awayId": "99",
            "awayTeam": "Lower",
            "awayClassification": "ii",
            "awayConference": "Division II",
            "awayPoints": "7",
        }
    )
    _write(schedule_path, list(rows[0]), [*rows, lower])
    snapshot = build_snapshot(
        season=2026,
        cutoff=date(2026, 9, 1),
        prior_family="context",
        snapshot_type="weekly",
        root=root,
    )
    config = root / "site/publish_config.json"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "publication_slots": [{"id": "2026-09-01", "status": "official"}],
                "snapshots": [
                    {
                        "source": snapshot.directory.relative_to(root).as_posix(),
                        "display_label": "Test",
                        "publication_slot": "2026-09-01",
                    }
                ],
            }
        )
    )
    build_site_data(root=root, config_path=config, output_directory=root / "site/data")
    published = json.loads(
        (root / "site/data/team-seasons" / f"{snapshot.snapshot_id}.json").read_text()
    )
    game = next(
        game
        for game in published["teams"]["1"]["games"]
        if game["game_id"] == "known-lower-division"
    )
    assert game["game_state"] == "out_of_scope"
    assert game["result"] == "W"
    assert game["score"] == {"team": 31, "opponent": 7}
    assert game["modeled"] is False
    assert game["retrospective_expectation_id"] is None
    assert game["date_display_mode"] == "local_time"


def test_validator_rejects_unincluded_completed_result(tmp_path: Path) -> None:
    root = _root(tmp_path)
    schedule_path = root / "data/processed/cfbd/games.csv"
    with schedule_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if row["id"] == "later":
            row.update(
                {
                    "startDate": "2026-09-01T12:00:00Z",
                    "completed": "False",
                    "homePoints": "",
                    "awayPoints": "",
                }
            )
    _write(schedule_path, list(rows[0]), rows)
    snapshot = build_snapshot(
        season=2026,
        cutoff=date(2026, 9, 1),
        prior_family="context",
        snapshot_type="weekly",
        root=root,
    )

    for row in rows:
        if row["id"] == "later":
            row.update({"completed": "True", "homePoints": "7", "awayPoints": "24"})
    _write(schedule_path, list(rows[0]), rows)
    artifact_path = snapshot.directory / "team_seasons.json"
    artifact = json.loads(artifact_path.read_text())
    artifact["schedule_source"]["sha256"] = hashlib.sha256(
        schedule_path.read_bytes()
    ).hexdigest()
    game = next(
        game for game in artifact["teams"]["1"]["games"] if game["game_id"] == "later"
    )
    game.update(
        {
            "game_state": "completed",
            "result": "L",
            "score": {"team": 7, "opponent": 24},
        }
    )
    artifact_path.write_text(json.dumps(artifact), encoding="utf-8")
    config = root / "site/publish_config.json"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "publication_slots": [{"id": "2026-09-01", "status": "official"}],
                "snapshots": [
                    {
                        "source": snapshot.directory.relative_to(root).as_posix(),
                        "display_label": "Test",
                        "publication_slot": "2026-09-01",
                    }
                ],
            }
        )
    )
    with pytest.raises(SiteDataValidationError, match="without snapshot evidence"):
        build_site_data(
            root=root, config_path=config, output_directory=root / "site/data"
        )


def test_historical_artifact_survives_later_schedule_refresh(tmp_path: Path) -> None:
    root = _root(tmp_path)
    snapshot = build_snapshot(
        season=2026,
        cutoff=date(2026, 9, 1),
        prior_family="context",
        snapshot_type="weekly",
        root=root,
    )
    artifact_path = snapshot.directory / "team_seasons.json"
    original_artifact = artifact_path.read_bytes()
    original_schedule_source = json.loads(original_artifact)["schedule_source"]
    schedule_path = root / "data/processed/cfbd/games.csv"
    with schedule_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if row["id"] == "later":
            row["homePoints"] = "8"
    _write(schedule_path, list(rows[0]), rows)
    config = root / "site/publish_config.json"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "publication_slots": [{"id": "2026-09-01", "status": "official"}],
                "snapshots": [
                    {
                        "source": snapshot.directory.relative_to(root).as_posix(),
                        "display_label": "Test",
                        "publication_slot": "2026-09-01",
                    }
                ],
            }
        )
    )

    manifest = build_site_data(
        root=root, config_path=config, output_directory=root / "site/data"
    )

    assert manifest["snapshots"][0]["team_seasons_bytes"] > 0
    assert artifact_path.read_bytes() == original_artifact
    exported = json.loads(
        (root / "site" / manifest["snapshots"][0]["team_seasons_path"]).read_text()
    )
    assert exported["schedule_source"] == original_schedule_source


@pytest.mark.parametrize("season_type", ["regular", "postseason"])
def test_context_history_and_performance_use_declared_prediction_sources(
    tmp_path: Path,
    season_type: str,
) -> None:
    root = _root(tmp_path)
    if season_type == "postseason":
        path = root / "data/processed/cfbd/games.csv"
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        rows[1].update(
            seasonType="postseason",
            week="1",
            neutralSite="True",
            startDate="2027-01-01T19:00:00Z",
        )
        _write(path, list(rows[0]), rows)
    history_prior = (
        root / "data/processed/preseason/history/annual/2026/predictions.csv"
    )
    with history_prior.open(newline="", encoding="utf-8") as handle:
        history_rows = list(csv.DictReader(handle))
        history_fields = list(history_rows[0])
    history_rows[0]["pmf"] = "[0.1,0.9]"
    history_rows[1]["pmf"] = "[0.9,0.1]"
    _write(history_prior, history_fields, history_rows)

    context = build_snapshot(
        season=2026,
        cutoff=date(2026, 9, 1),
        prior_family="context",
        snapshot_type="weekly",
        root=root,
    )
    history = build_snapshot(
        season=2026,
        cutoff=date(2026, 9, 1),
        prior_family="history",
        snapshot_type="weekly",
        root=root,
    )
    performance = build_performance_snapshot(
        context,
        root=root,
        output_root=root / "data/processed/snapshots",
    )
    config = root / "site/publish_config.json"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "publication_slots": [{"id": "2026-09-01", "status": "official"}],
                "snapshots": [
                    {
                        "source": snapshot.directory.relative_to(root).as_posix(),
                        "display_label": "Test",
                        "publication_slot": "2026-09-01",
                    }
                    for snapshot in (context, history, performance)
                ],
            }
        ),
        encoding="utf-8",
    )

    manifest = build_site_data(
        root=root, config_path=config, output_directory=root / "site/data"
    )
    entries = {
        entry["ranking_family"] + ":" + entry.get("prior_family", ""): entry
        for entry in manifest["snapshots"]
    }
    artifacts = {
        key: json.loads(
            (root / "site" / entry["team_seasons_path"]).read_text(encoding="utf-8")
        )
        for key, entry in entries.items()
    }

    assert artifacts["predictive:context"]["prediction_source"] == "predictive_context"
    assert artifacts["predictive:history"]["prediction_source"] == "predictive_history"
    assert artifacts["performance:"]["prediction_source"] == "predictive_context"
    assert (
        artifacts["predictive:context"]["season_simulation"]["prediction_source"]
        == "predictive_context"
    )
    assert (
        artifacts["predictive:history"]["season_simulation"]["prediction_source"]
        == "predictive_history"
    )
    assert (
        artifacts["performance:"]["season_simulation"]["prediction_source"]
        == "predictive_context"
    )
    assert artifacts["predictive:context"]["future_predictions"]["later"][
        "expected_home_margin"
    ] != pytest.approx(
        artifacts["predictive:history"]["future_predictions"]["later"][
            "expected_home_margin"
        ]
    )
    for key, artifact in artifacts.items():
        prediction = artifact["future_predictions"]["later"]
        assert prediction["home_win_probability"] + prediction[
            "away_win_probability"
        ] == pytest.approx(1.0)
        assert artifact["teams"]["1"]["games"][1]["future_prediction_id"] == "later"
        assert artifact["teams"]["2"]["games"][1]["future_prediction_id"] == "later"
        weekly = json.loads(
            (root / "site" / entries[key]["week_games_path"]).read_text()
        )
        week = weekly["weeks"][-1]
        assert week["key"] == ("postseason-1" if season_type == "postseason" else "2")
        assert week["future_game_count"] == 1
        game = week["games"][0]
        assert game["state"] == "future"
        assert game["score"] is None
        assert game["neutral_site"] is (season_type == "postseason")
        assert game["home_team"]["team_id"] == prediction["home_team_id"] == "2"
        assert weekly["future_predictions"][game["future_prediction_id"]] == prediction


def test_legacy_replay_contract_publishes_static_site(tmp_path: Path) -> None:
    root = _root(tmp_path)
    prior = root / "data/processed/preseason/context_v1_3/annual/2026/predictions.csv"
    prior.write_text(prior.read_text().replace("[0.7,0.3]", "[0.6,0.4]"))
    cutoff = date(2026, 9, 1)
    source = build_snapshot(
        season=2026,
        cutoff=cutoff,
        prior_family="context",
        prior_model_version="1.2",
        snapshot_type="weekly",
        root=root,
    )
    source_path = source.directory / "metadata.json"
    metadata = json.loads(source_path.read_text())
    metadata["snapshot_id"] = metadata["snapshot_id"].removesuffix("-v1.2")
    metadata["source_mode"] = "current_cached_cfbd"
    metadata["source_kind"] = "cfbd_api_schedule"
    metadata["source_retrieved_at"] = "2026-09-01T12:00:00+00:00"
    metadata["source_retrieval_times"] = {
        "fbs": "2026-09-01T12:00:00+00:00",
        "fcs": "2026-09-01T12:00:01+00:00",
    }
    metadata["combined_source_available_at"] = "2026-09-01T12:00:01+00:00"
    metadata["source_retrieved_at_contract"] = "legacy_first_response"
    source_path.write_text(json.dumps(metadata))
    replay = build_snapshot(
        season=2026,
        cutoff=cutoff,
        prior_family="context",
        prior_model_version="1.3",
        snapshot_type="weekly",
        root=root,
        evidence_snapshot=source.directory,
    )
    config = root / "site/publish_config.json"
    config.parent.mkdir(parents=True)
    config.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "publication_slots": [{"id": "2026-09-01", "status": "official"}],
                "snapshots": [
                    {
                        "source": replay.directory.relative_to(root).as_posix(),
                        "display_label": "Replay",
                        "publication_slot": "2026-09-01",
                    }
                ],
            }
        )
    )
    manifest = build_site_data(
        root=root, config_path=config, output_directory=root / "site/data"
    )
    assert manifest["snapshots"][0]["snapshot_id"] == replay.snapshot_id
    assert replay.metadata["source_retrieved_at_contract"] == "legacy_first_response"
