from __future__ import annotations

import hashlib
import json
import shutil
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from gippyrank.publication_artifacts import (
    PublicationDataError,
    ValidatedPublication,
    _validate_team_season_artifact,
    load_publication_artifacts,
)
from gippyrank.publication_export import build_publication_export

ROOT = Path(__file__).resolve().parents[1]
FULL_MANIFEST = json.loads(
    (ROOT / "site/data/manifest.json").read_text(encoding="utf-8")
)


def _weekly_publication_entry() -> dict[str, Any]:
    entries = [
        item
        for item in FULL_MANIFEST["snapshots"]
        if item["ranking_family"] == "predictive"
        and item.get("prior_family") == "context"
        and item["snapshot_type"] == "weekly"
        and item.get("effective_cutoff")
        and (cutoff := datetime.fromisoformat(item["effective_cutoff"]).astimezone(UTC))
        > cutoff.replace(hour=0, minute=0, second=0, microsecond=0)
    ]
    return max(
        entries,
        key=lambda item: datetime.fromisoformat(item["effective_cutoff"]),
    )


def _tree_hash(directory: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            digest.update(path.relative_to(directory).as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _copy_selected_publication(
    tmp_path: Path, selected_entry: dict[str, Any]
) -> tuple[Path, dict[str, Any]]:
    entry = dict(selected_entry)
    data_dir = tmp_path / "data"
    methodology_source = (
        ROOT / "site/data" / FULL_MANIFEST["methodology_path"].removeprefix("data/")
    )
    methodology_destination = data_dir / "methodology.json"
    methodology_destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(methodology_source, methodology_destination)
    for field in (
        "data_path",
        "distribution_path",
        "team_seasons_path",
        "week_games_path",
    ):
        source = ROOT / "site/data" / entry[field].removeprefix("data/")
        destination = data_dir / entry[field].removeprefix("data/")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)

    manifest = {
        "schema_version": FULL_MANIFEST["schema_version"],
        "site_url": FULL_MANIFEST["site_url"],
        "methodology_path": "data/methodology.json",
        "methodology_schema_version": FULL_MANIFEST["methodology_schema_version"],
        "seasons": [entry["season"]],
        "default_publication_slot": entry["publication_slot"],
        "ranking_families": FULL_MANIFEST["ranking_families"],
        "snapshots": [entry],
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return data_dir, entry


@pytest.fixture(scope="module")
def weekly_publication(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[dict[str, Any], dict[str, Any], ValidatedPublication]:
    entry = _weekly_publication_entry()
    artifact_path = ROOT / "site" / entry["team_seasons_path"]
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    data_dir, _ = _copy_selected_publication(
        tmp_path_factory.mktemp("artifact-validation"), entry
    )
    _, (publication,) = load_publication_artifacts(data_dir)
    return entry, artifact, publication


def _set_prediction_game_date(team_season: dict[str, Any], game_date: str) -> str:
    candidate = next(
        game
        for team in team_season["teams"].values()
        for game in team["games"]
        if game.get("future_prediction_id") is not None
        and game.get("score") is None
        and game.get("result") is None
    )
    game_id = str(candidate["game_id"])
    for team in team_season["teams"].values():
        for game in team["games"]:
            if str(game.get("game_id")) == game_id:
                game["date"] = game_date
    return game_id


def _prediction_dates(effective_cutoff: datetime) -> tuple[str, str, str]:
    cutoff = effective_cutoff.astimezone(UTC)
    utc_midnight = cutoff.replace(hour=0, minute=0, second=0, microsecond=0)
    same_day = cutoff - timedelta(microseconds=1)
    assert same_day.date() == cutoff.date()
    assert same_day < cutoff
    next_day = utc_midnight + timedelta(days=1)
    previous_day = utc_midnight - timedelta(microseconds=1)
    return same_day.isoformat(), next_day.isoformat(), previous_day.isoformat()


def _validate_weekly_prediction(
    weekly_publication: tuple[dict[str, Any], dict[str, Any], ValidatedPublication],
    game_date: str,
) -> None:
    _, source_artifact, publication = weekly_publication
    artifact = deepcopy(source_artifact)
    _set_prediction_game_date(artifact, game_date)
    _validate_team_season_artifact(
        artifact, publication.metadata, list(publication.rankings)
    )


def test_team_season_predictions_use_the_cutoff_utc_calendar_day(
    weekly_publication: tuple[dict[str, Any], dict[str, Any], ValidatedPublication],
) -> None:
    _, _, publication = weekly_publication
    same_day, next_day, _ = _prediction_dates(publication.metadata.effective_cutoff)
    _validate_weekly_prediction(weekly_publication, same_day)
    _validate_weekly_prediction(weekly_publication, next_day)


def test_team_season_rejects_predictions_from_before_the_cutoff_utc_day(
    weekly_publication: tuple[dict[str, Any], dict[str, Any], ValidatedPublication],
) -> None:
    _, _, publication = weekly_publication
    _, _, previous_day = _prediction_dates(publication.metadata.effective_cutoff)
    with pytest.raises(
        PublicationDataError,
        match="before the cutoff's UTC calendar day",
    ):
        _validate_weekly_prediction(weekly_publication, previous_day)


def test_team_season_still_rejects_completed_evidence_outside_the_snapshot(
    weekly_publication: tuple[dict[str, Any], dict[str, Any], ValidatedPublication],
) -> None:
    _, source_artifact, publication = weekly_publication
    artifact = deepcopy(source_artifact)
    included_ids = {str(game_id) for game_id in artifact["included_game_ids"]}
    game = next(
        game
        for team in artifact["teams"].values()
        for game in team["games"]
        if game.get("future_prediction_id") is not None
        and str(game["game_id"]) not in included_ids
    )
    game["score"] = {"home": 10, "away": 7}
    game["result"] = "W"
    with pytest.raises(
        PublicationDataError, match="schedule exposes evidence outside the snapshot"
    ):
        _validate_team_season_artifact(
            artifact, publication.metadata, list(publication.rankings)
        )


def test_export_accepts_same_day_prediction(
    tmp_path: Path,
    weekly_publication: tuple[dict[str, Any], dict[str, Any], ValidatedPublication],
) -> None:
    source_entry, _, publication = weekly_publication
    data_dir, entry = _copy_selected_publication(tmp_path, source_entry)
    team_path = data_dir / entry["team_seasons_path"].removeprefix("data/")
    weekly_path = data_dir / entry["week_games_path"].removeprefix("data/")
    team_season = json.loads(team_path.read_text(encoding="utf-8"))
    weekly = json.loads(weekly_path.read_text(encoding="utf-8"))

    same_day, _, _ = _prediction_dates(publication.metadata.effective_cutoff)
    game_id = _set_prediction_game_date(team_season, same_day)
    week, game = next(
        (week, game)
        for week in weekly["weeks"]
        for game in week["games"]
        if str(game["game_id"]) == game_id
    )
    game["date"] = same_day
    team_path.write_text(json.dumps(team_season), encoding="utf-8")
    weekly_path.write_text(json.dumps(weekly), encoding="utf-8")

    output = tmp_path / "api"
    result = build_publication_export(data_dir=data_dir, output_directory=output)
    assert result["publication_count"] == 1
    inventory = _read(output / "publications.json")
    exported = _read(
        output / inventory["publications"][0]["prediction_weeks"][week["key"]]
    )
    row = next(item for item in exported["games"] if item["game_id"] == game_id)
    assert datetime.fromisoformat(row["date"]) == datetime.fromisoformat(same_day)
    assert row["prediction"] is not None
    assert row["score"] is None


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def test_export_rejects_a_file_at_the_destination(tmp_path: Path) -> None:
    data_dir, _ = _copy_selected_publication(tmp_path, _weekly_publication_entry())
    destination = tmp_path / "existing.json"
    original = b'{"preserve":true}\r\n'
    destination.write_bytes(original)

    with pytest.raises(ValueError, match="export destination must be a directory"):
        build_publication_export(data_dir=data_dir, output_directory=destination)

    assert destination.read_bytes() == original


def test_regeneration_is_deterministic_and_removes_v1(tmp_path: Path) -> None:
    data_dir, entry = _copy_selected_publication(tmp_path, _weekly_publication_entry())
    output = tmp_path / "api"
    (output / "v1").mkdir(parents=True)
    (output / "v1/index.json").write_text("{}")
    first = build_publication_export(data_dir=data_dir, output_directory=output)
    assert not (output / "v1").exists()
    resources = [path.read_bytes() for path in output.rglob("*.json")]
    assert all(data.endswith(b"\n") and b"\r\n" not in data for data in resources)
    assert first["resource_bytes"] == sum(map(len, resources))
    original = _tree_hash(output)
    assert build_publication_export(data_dir=data_dir, output_directory=output) == first
    assert _tree_hash(output) == original

    path = data_dir / entry["distribution_path"].removeprefix("data/")
    distribution = _read(path)
    next(iter(distribution["teams"].values()))["pmf"][0] = 2
    path.write_text(json.dumps(distribution))
    with pytest.raises(PublicationDataError, match="PMF is not normalized"):
        build_publication_export(data_dir=data_dir, output_directory=output)
    assert _tree_hash(output) == original
