from __future__ import annotations

import csv
import json
import os
import runpy
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from gippyrank import weekly_update
from gippyrank.data.cfbd import GAME_FIELDS, CurrentSeasonAcquisition
from gippyrank.posterior.snapshots import Snapshot
from gippyrank.weekly_update import (
    _github_output_lines,
    _previous_rows,
    _upsert_publication,
    prepare_weekly_update,
)

ROOT = Path(__file__).resolve().parents[1]


def _write_csv(
    path: Path, fields: tuple[str, ...] | list[str], rows: list[dict]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _game(game_id: str, *, completed: bool = True, away_class: str = "fcs") -> dict:
    return {
        "id": game_id,
        "season": 2026,
        "week": 1,
        "seasonType": "regular",
        "startDate": "2026-08-29T00:00:00Z",
        "startTimeTBD": False,
        "completed": completed,
        "neutralSite": False,
        "conferenceGame": False,
        "homeId": "1",
        "homeTeam": "One",
        "homeClassification": "fbs",
        "homeConference": "A",
        "homePoints": 21 if completed else None,
        "awayId": "3",
        "awayTeam": "Three",
        "awayClassification": away_class,
        "awayConference": "B",
        "awayPoints": 7 if completed else None,
    }


def _root(tmp_path: Path) -> Path:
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
            _write_csv(
                tmp_path
                / f"data/processed/preseason/{family_root}/annual/2026/predictions.csv",
                prior_fields,
                prior_rows,
            )
    (tmp_path / "data/processed/posterior").mkdir(parents=True)
    shutil.copyfile(
        ROOT / "data/processed/posterior/historical_likelihood_v1.json",
        tmp_path / "data/processed/posterior/historical_likelihood_v1.json",
    )
    _write_csv(tmp_path / "data/processed/cfbd/games.csv", GAME_FIELDS, [])
    (tmp_path / "site").mkdir()
    (tmp_path / "site/publish_config.json").write_text(
        json.dumps({"schema_version": "1.0", "publication_slots": [], "snapshots": []})
    )
    return tmp_path


def _acquisition(
    root: Path, timestamp: datetime, fcs_timestamp: datetime | None = None
) -> CurrentSeasonAcquisition:
    team_two_future = _game("102", completed=False)
    team_two_future.update({"homeId": "2", "homeTeam": "Two"})
    schedules = {
        "fbs": [_game("100"), _game("101", completed=False), team_two_future],
        "fcs": [_game("100")],
    }
    raw = root / "data/raw/cfbd/games"
    raw.mkdir(parents=True, exist_ok=True)
    fcs_timestamp = timestamp if fcs_timestamp is None else fcs_timestamp
    for name, payload, retrieval_time in (
        ("2026.json", schedules["fbs"], timestamp),
        ("2026-fcs.json", schedules["fcs"], fcs_timestamp),
    ):
        (raw / name).write_text(json.dumps(payload))
        (raw / f"{name}.provenance.json").write_text(
            json.dumps(
                {
                    "content_sha256": name,
                    "retrieved_at": retrieval_time.isoformat(),
                    "endpoint": "/games",
                    "parameters": {},
                    "source_kind": "cfbd_api_schedule",
                }
            )
        )
    return CurrentSeasonAcquisition(
        2026,
        max(timestamp, fcs_timestamp),
        {"fbs": timestamp, "fcs": fcs_timestamp},
        schedules,
        {"2026.json": "2026.json", "2026-fcs.json": "2026-fcs.json"},
    )


@pytest.mark.parametrize(
    "field",
    [
        "source_mode",
        "source_kind",
        "included_game_rows_sha256",
        "game_evidence_exclusions",
        "game_evidence_exclusions_sha256",
        "included_game_count",
        "fcs_fallback_team_ids",
        "fcs_population_size",
        "combined_source_available_at",
        "source_retrieved_at_contract",
        "historical_likelihood_sha256",
    ],
)
def test_same_evidence_checks_rows_and_provenance(field: str, tmp_path: Path) -> None:
    metadata = {
        key: "same"
        for key in (
            "requested_cutoff",
            "effective_cutoff",
            "source_mode",
            "source_kind",
            "source_retrieved_at",
            "source_retrieval_times",
            "source_response_hashes",
            "game_corpus_sha256",
            "included_game_ids",
            "included_game_rows_sha256",
            "game_evidence_exclusions",
            "game_evidence_exclusions_sha256",
            "included_game_count",
            "excluded_lower_division_games",
            "fcs_fallback_team_ids",
            "fcs_population_size",
            "fcs_population_source",
            "combined_source_available_at",
            "source_retrieved_at_contract",
            "historical_likelihood_sha256",
        )
    }
    metadata["valid"] = True
    changed = {**metadata, field: "different"}
    context = Snapshot("context", tmp_path, metadata)
    history = Snapshot("history", tmp_path, changed)
    with pytest.raises(ValueError, match=field):
        weekly_update._same_evidence(context, history)


def test_weekly_update_pairs_h_c_preserves_preseason_and_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(tmp_path)
    timestamp = datetime(2026, 9, 12, 15, tzinfo=UTC)
    slot = "2026-09-12T15-00-00Z"
    monkeypatch.setattr(
        "gippyrank.weekly_update.fetch_current_season",
        lambda **_: _acquisition(root, timestamp),
    )
    first = prepare_weekly_update(season=2026, root=root)
    assert first.published and first.publication_slot == slot
    assert first.display_label == "Sep. 12 · 10:00 AM CT"
    assert (
        first.context.metadata["snapshot_type"]
        == first.history.metadata["snapshot_type"]
        == "weekly"
    )
    for field in (
        "included_game_ids",
        "effective_cutoff",
        "requested_cutoff",
        "source_retrieval_times",
        "source_response_hashes",
        "game_corpus_sha256",
        "game_evidence_exclusions",
        "game_evidence_exclusions_sha256",
    ):
        assert first.context.metadata[field] == first.history.metadata[field]
    assert first.report["game_evidence_exclusions"] == []
    assert first.context.metadata["included_game_ids"] == [
        "100"
    ]  # future game cannot enter inference
    config = json.loads((root / "site/publish_config.json").read_text())
    assert config["default_publication_slot"] == slot
    assert config["publication_slots"][-1] == {
        "id": slot,
        "status": "temporary",
    }
    assert first.report["publication_status"] == "temporary"
    assert (
        "Publication status: `Interim`" in first.candidate_paths.report_md.read_text()
    )
    entries = config["snapshots"]
    assert len(entries) == 8 and {entry["publication_slot"] for entry in entries} == {
        slot
    }
    assert {entry["source"].rsplit("/", 1)[-1] for entry in entries} == {
        "context",
        "history",
        "performance",
        "quality_of_record",
        "quality_of_results_v2",
        "quality_of_play",
        "quality_of_results",
    }
    assert (
        first.quality_of_record.metadata["performance_variant"] == "quality_of_record"
    )
    assert first.report["quality_of_record"]["converged"] is True
    assert "## Quality of Record" in first.candidate_paths.report_md.read_text()
    assert (
        first.candidate_paths.quality_of_record_snapshot
        == first.quality_of_record.directory
    )
    from gippyrank.quality_of_results_snapshot import (
        validate_quality_of_results_against_context,
    )

    results = first.quality_of_results
    assert (
        results.metadata["source_context_path"]
        == first.context.directory.relative_to(root).as_posix()
    )
    assert results.metadata["margin_weight"] == 0.25
    validate_quality_of_results_against_context(first.context, results, root=root)
    assert first.candidate_paths.quality_of_results_snapshot == results.directory
    assert "## Quality of Results" in first.candidate_paths.report_md.read_text()
    assert first.report["quality_of_results"]["movement_baseline"] is None
    manifest = json.loads((root / "site/data/manifest.json").read_text())
    result_entry = next(
        entry
        for entry in manifest["snapshots"]
        if entry.get("performance_variant") == "quality_of_results"
    )
    assert result_entry["margin_weight"] == 0.25
    assert result_entry["model_version"] == "2.0"
    inventory = json.loads((root / "site/api/publications.json").read_text())
    api_entry = next(
        entry
        for entry in inventory["publications"]
        if entry["ranking_family"] == "performance"
        and entry["ranking_variant"] == "quality_of_results"
    )
    priorless_entries = [
        entry
        for entry in inventory["publications"]
        if entry["ranking_family"] == "priorless"
    ]
    assert {entry["ranking_variant"] for entry in priorless_entries} == {
        "quality_of_play",
        "quality_of_record",
        "quality_of_results",
    }
    context_api = next(
        entry
        for entry in inventory["publications"]
        if entry["snapshot_id"] == first.context.snapshot_id
    )
    api_root = root / "site/api"
    for entry in priorless_entries:
        assert entry["prior_policy"] == "globally_uniform"
        assert entry["predictive_snapshot_id"] == first.context.snapshot_id
        assert (
            entry["included_game_count"]
            == first.context.metadata["included_game_count"]
        )
        ranking = json.loads((api_root / entry["rankings_path"]).read_text())
        assert ranking["snapshot_id"] == entry["snapshot_id"]
        assert "prediction_weeks" not in entry
        assert not (api_root / "predictions" / entry["snapshot_id"]).exists()
        assert context_api["prediction_weeks"]
        assert (
            f"priorless {entry['ranking_variant'].replace('_', ' ')}"
            in first.candidate_paths.report_md.read_text().casefold()
        )
    assert api_entry["margin_weight"] == 0.25
    assert api_entry["model"] == "quality_of_results_v2"
    assert api_entry["model_version"] == "2.0"
    for legacy in (
        entry
        for entry in inventory["publications"]
        if entry["ranking_family"] == "performance"
        and entry["ranking_variant"] in {"quality_of_play", "quality_of_record"}
    ):
        assert "margin_weight" not in legacy and "model" not in legacy
    ranking_api = json.loads((api_root / api_entry["rankings_path"]).read_text())
    assert ranking_api["snapshot_id"] == results.snapshot_id
    exported = json.loads(
        (root / "site/data/snapshots" / f"{results.snapshot_id}.json").read_text()
    )
    assert [row["team_id"] for row in exported["rankings"]] == [
        row["team_id"]
        for row in json.loads((results.directory / "rankings.json").read_text())
    ]

    assert manifest["default_publication_slot"] == slot
    assert {
        entry["publication_status"]
        for entry in manifest["snapshots"]
        if entry["publication_slot"] == slot
    } == {"temporary"}
    assert first.candidate_paths is not None
    assert first.candidate_paths.context_snapshot == first.context.directory
    assert first.candidate_paths.history_snapshot == first.history.directory
    assert first.candidate_paths.performance_snapshot == first.performance.directory
    assert first.candidate_paths.report_md.is_file()
    assert first.candidate_paths.report_json.is_file()
    outputs = dict(
        line.split("=", 1) for line in _github_output_lines(first, root=root)
    )
    assert (
        outputs["context_snapshot_path"]
        == first.context.directory.relative_to(root).as_posix()
    )
    assert (
        outputs["history_snapshot_path"]
        == first.history.directory.relative_to(root).as_posix()
    )
    assert (
        outputs["performance_snapshot_path"]
        == first.performance.directory.relative_to(root).as_posix()
    )
    assert outputs["branch"] == "automation/rankings-2026-09-12T15-00-00Z"
    assert outputs["report_md_path"] == f"data/processed/weekly_updates/{slot}.md"
    assert outputs["report_json_path"] == f"data/processed/weekly_updates/{slot}.json"
    assert outputs["fbs_schedule_path"] == "data/raw/cfbd/games/2026.json"
    assert (
        outputs["fcs_provenance_path"]
        == "data/raw/cfbd/games/2026-fcs.json.provenance.json"
    )
    second = prepare_weekly_update(season=2026, root=root)
    assert not second.published
    assert set(
        dict(line.split("=", 1) for line in _github_output_lines(second, root=root))
    ) == {"published", "slot", "branch", "report_path"}


def test_weekly_h_c_effective_cutoff_uses_latest_required_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(tmp_path)
    fbs_time = datetime(2026, 9, 12, 15, tzinfo=UTC)
    fcs_time = datetime(2026, 9, 12, 15, 8, tzinfo=UTC)
    monkeypatch.setattr(
        "gippyrank.weekly_update.fetch_current_season",
        lambda **_: _acquisition(root, fbs_time, fcs_time),
    )
    update = prepare_weekly_update(season=2026, root=root)
    assert update.requested_cutoff == update.effective_cutoff == fcs_time
    assert update.context.metadata["source_retrieval_times"] == {
        "fbs": fbs_time.isoformat(),
        "fcs": fcs_time.isoformat(),
    }


def test_january_update_keeps_acquisition_time_and_previous_official_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(tmp_path)
    december = datetime(2026, 12, 31, 23, 59, 59, tzinfo=UTC)
    january = datetime(2027, 1, 4, 18, 0, 0, 123456, tzinfo=UTC)
    timestamps = iter((december, january))
    monkeypatch.setattr(
        weekly_update,
        "fetch_current_season",
        lambda **_: _acquisition(root, next(timestamps)),
    )
    previous = prepare_weekly_update(season=2026, root=root, official=True)
    update = prepare_weekly_update(season=2026, root=root)

    timestamp = "2027-01-04T18-00-00.123456Z"
    slot = f"2026-{timestamp}"
    assert update.published and update.publication_slot == slot
    assert update.requested_cutoff == update.effective_cutoff == january
    assert update.display_label == "Jan. 4 · 12:00 PM CT"
    context_version = update.context.metadata["prior_model_version"]
    assert (
        update.context.snapshot_id
        == f"2026-weekly-{timestamp}-context-v{context_version}"
    )
    assert update.history.snapshot_id == f"2026-weekly-{timestamp}-history"
    paths = update.candidate_paths
    assert paths is not None
    config = json.loads(paths.publish_config.read_text())
    assert config["default_publication_slot"] == slot
    assert config["publication_slots"] == [
        {"id": previous.publication_slot, "status": "official"},
        {"id": slot, "status": "temporary"},
    ]
    manifest = json.loads((paths.site_data / "manifest.json").read_text())
    current = {
        entry["snapshot_id"]: entry
        for entry in manifest["snapshots"]
        if entry["publication_slot"] == slot
    }
    assert len(current) == 8
    assert (
        current[update.context.snapshot_id]["comparison_snapshot_id"]
        == previous.context.snapshot_id
    )
    assert (
        current[update.history.snapshot_id]["comparison_snapshot_id"]
        == previous.history.snapshot_id
    )
    report = json.loads(paths.report_json.read_text())
    assert report["publication_slot"] == slot
    assert report["source_retrieved_at"] == january.isoformat()
    assert report["context_movement_baseline"] == previous.display_label
    assert slot in paths.report_md.read_text()
    outputs = dict(
        line.split("=", 1) for line in _github_output_lines(update, root=root)
    )
    assert outputs["branch"] == f"automation/rankings-{slot}"
    assert outputs["report_path"] == f"data/processed/weekly_updates/{slot}.md"
    assert outputs["report_json_path"] == f"data/processed/weekly_updates/{slot}.json"


def test_same_day_interim_publications_keep_distinct_slots_and_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(tmp_path)
    timestamps = iter(
        (
            datetime(2026, 9, 26, 12, 9, 11, tzinfo=UTC),
            datetime(2026, 9, 26, 18, 42, 3, tzinfo=UTC),
        )
    )
    monkeypatch.setattr(
        "gippyrank.weekly_update.fetch_current_season",
        lambda **_: _acquisition(root, next(timestamps)),
    )

    first = prepare_weekly_update(season=2026, root=root)
    second = prepare_weekly_update(season=2026, root=root)

    assert first.published and second.published
    assert (first.publication_slot, second.publication_slot) == (
        "2026-09-26T12-09-11Z",
        "2026-09-26T18-42-03Z",
    )
    assert (first.display_label, second.display_label) == (
        "Sep. 26 · 7:09 AM CT",
        "Sep. 26 · 1:42 PM CT",
    )
    assert first.candidate_paths is not None and second.candidate_paths is not None
    assert first.candidate_paths.report_md != second.candidate_paths.report_md
    assert first.candidate_paths.report_md.is_file()
    assert second.candidate_paths.report_md.is_file()

    config = json.loads((root / "site/publish_config.json").read_text())
    assert [entry["id"] for entry in config["publication_slots"]] == [
        first.publication_slot,
        second.publication_slot,
    ]
    assert {entry["publication_slot"] for entry in config["snapshots"]} == {
        first.publication_slot,
        second.publication_slot,
    }
    assert len(config["snapshots"]) == 16

    manifest = json.loads((root / "site/data/manifest.json").read_text())
    assert {entry["publication_slot"] for entry in manifest["snapshots"]} == {
        first.publication_slot,
        second.publication_slot,
    }
    first_outputs = dict(
        line.split("=", 1) for line in _github_output_lines(first, root=root)
    )
    second_outputs = dict(
        line.split("=", 1) for line in _github_output_lines(second, root=root)
    )
    assert first_outputs["branch"] != second_outputs["branch"]
    assert first_outputs["report_path"] != second_outputs["report_path"]


def test_official_weekly_update_marks_one_status_across_all_snapshots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(tmp_path)
    timestamp = datetime(2026, 9, 12, 15, tzinfo=UTC)
    monkeypatch.setattr(
        "gippyrank.weekly_update.fetch_current_season",
        lambda **_: _acquisition(root, timestamp),
    )

    update = prepare_weekly_update(season=2026, root=root, official=True)

    config = json.loads((root / "site/publish_config.json").read_text())
    assert config["publication_slots"] == [
        {"id": "2026-09-12T15-00-00Z", "status": "official"}
    ]
    assert update.report["publication_status"] == "official"
    assert (
        "Publication status: `Official`" in update.candidate_paths.report_md.read_text()
    )
    manifest = json.loads((root / "site/data/manifest.json").read_text())
    slot_statuses = {
        entry["publication_status"]
        for entry in manifest["snapshots"]
        if entry["publication_slot"] == "2026-09-12T15-00-00Z"
    }
    assert len(slot_statuses) == 1
    assert slot_statuses == {"official"}


def test_official_status_change_is_publishable_without_ranking_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(tmp_path)
    timestamp = datetime(2026, 9, 12, 15, tzinfo=UTC)
    monkeypatch.setattr(
        "gippyrank.weekly_update.fetch_current_season",
        lambda **_: _acquisition(root, timestamp),
    )

    interim = prepare_weekly_update(
        season=2026, root=root, publication_slot="2026-09-12"
    )
    official = prepare_weekly_update(
        season=2026, root=root, publication_slot="2026-09-12", official=True
    )

    assert interim.published
    assert official.published
    config = json.loads((root / "site/publish_config.json").read_text())
    assert config["publication_slots"] == [{"id": "2026-09-12", "status": "official"}]
    assert len(config["snapshots"]) == 8
    assert {entry["publication_slot"] for entry in config["snapshots"]} == {
        "2026-09-12"
    }


def test_new_official_slot_is_publishable_without_ranking_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(tmp_path)
    timestamp = datetime(2026, 9, 12, 15, tzinfo=UTC)
    next_timestamp = datetime(2026, 9, 13, 15, tzinfo=UTC)
    timestamps = iter((timestamp, next_timestamp))
    monkeypatch.setattr(
        "gippyrank.weekly_update.fetch_current_season",
        lambda **_: _acquisition(root, next(timestamps)),
    )

    prior = prepare_weekly_update(season=2026, root=root)
    update = prepare_weekly_update(season=2026, root=root, official=True)

    assert prior.published
    assert update.published
    config = json.loads((root / "site/publish_config.json").read_text())
    assert config["publication_slots"] == [
        {"id": "2026-09-12T15-00-00Z", "status": "temporary"},
        {"id": "2026-09-13T15-00-00Z", "status": "official"},
    ]
    assert config["default_publication_slot"] == "2026-09-13T15-00-00Z"
    manifest = json.loads((root / "site/data/manifest.json").read_text())
    assert {
        entry["publication_status"]
        for entry in manifest["snapshots"]
        if entry["publication_slot"] == "2026-09-13T15-00-00Z"
    } == {"official"}


def test_same_cutoff_with_corrected_score_preserves_the_published_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gippyrank.priorless_snapshot import validate_priorless_against_context

    root = _root(tmp_path)
    timestamp = datetime(2026, 9, 12, 15, tzinfo=UTC)
    acquisition = _acquisition(root, timestamp)
    monkeypatch.setattr(weekly_update, "fetch_current_season", lambda **_: acquisition)
    published = prepare_weekly_update(season=2026, root=root)
    config_path = root / "site/publish_config.json"
    config = config_path.read_bytes()
    snapshots = root / "data/processed/snapshots"
    digest = weekly_update._tree_hash(snapshots)

    for schedule in acquisition.schedules.values():
        for game in schedule:
            if game["id"] == "100":
                game["homePoints"] = 42

    with pytest.raises(
        ValueError, match="already exists with different frozen metadata"
    ):
        prepare_weekly_update(season=2026, root=root)
    assert config_path.read_bytes() == config
    assert weekly_update._tree_hash(snapshots) == digest
    for snapshot in published.priorless:
        validate_priorless_against_context(
            published.context.directory, snapshot.directory, root=root
        )


def test_snapshot_failure_never_reaches_publication_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(tmp_path)
    timestamp = datetime(2026, 9, 12, 15, tzinfo=UTC)
    monkeypatch.setattr(
        "gippyrank.weekly_update.fetch_current_season",
        lambda **_: _acquisition(root, timestamp),
    )
    monkeypatch.setattr(
        "gippyrank.weekly_update.build_snapshot",
        lambda **_: (_ for _ in ()).throw(RuntimeError("inference failed")),
    )
    with pytest.raises(RuntimeError, match="inference failed"):
        prepare_weekly_update(season=2026, root=root)
    assert (
        json.loads((root / "site/publish_config.json").read_text())["snapshots"] == []
    )


def test_upserting_a_slot_preserves_preseason_and_older_slots(tmp_path: Path) -> None:
    config = tmp_path / "publish.json"
    config.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "default_publication_slot": "2026-old",
                "publication_slots": [
                    {"id": "2026-preseason", "status": "official"},
                    {"id": "2026-old", "status": "temporary", "pinned": True},
                ],
                "snapshots": [
                    {
                        "source": "old/preseason/context",
                        "display_label": "Preseason",
                        "publication_slot": "2026-preseason",
                    },
                    {
                        "source": "old/preseason/history",
                        "display_label": "Preseason",
                        "publication_slot": "2026-preseason",
                    },
                    {
                        "source": "old/weekly/context",
                        "display_label": "Sep. 5",
                        "publication_slot": "2026-old",
                    },
                    {
                        "source": "old/weekly/history",
                        "display_label": "Sep. 5",
                        "publication_slot": "2026-old",
                    },
                ],
            }
        )
    )
    context_dir, history_dir = tmp_path / "new/context", tmp_path / "new/history"
    context_dir.mkdir(parents=True)
    history_dir.mkdir(parents=True)
    _upsert_publication(
        root=tmp_path,
        config_path=config,
        slot="2026-09-12",
        label="Sep. 12",
        context=Snapshot("context", context_dir, {}),
        history=Snapshot("history", history_dir, {}),
    )
    value = json.loads(config.read_text())
    assert value["default_publication_slot"] == "2026-09-12"
    assert {entry["publication_slot"] for entry in value["snapshots"]} == {
        "2026-preseason",
        "2026-old",
        "2026-09-12",
    }
    _upsert_publication(
        root=tmp_path,
        config_path=config,
        slot="2026-old",
        label="Pinned Interim",
        context=Snapshot("context", context_dir, {}),
        history=Snapshot("history", history_dir, {}),
    )
    value = json.loads(config.read_text())
    assert next(
        entry for entry in value["publication_slots"] if entry["id"] == "2026-old"
    ) == {"id": "2026-old", "status": "temporary", "pinned": True}


@pytest.mark.parametrize(
    ("acquired", "slot"),
    [
        ("2026-09-26T12:09:11Z", "2026-09-26T12-09-11Z"),
        ("2026-12-31T23:59:59.999999Z", "2026-12-31T23-59-59.999999Z"),
        ("2027-01-01T00:00:00Z", "2026-2027-01-01T00-00-00Z"),
        ("2026-12-31T18:00:00-06:00", "2026-2027-01-01T00-00-00Z"),
        ("2027-01-04T18:00:00.000001Z", "2026-2027-01-04T18-00-00.000001Z"),
        ("2027-01-04T18:00:00.000002Z", "2026-2027-01-04T18-00-00.000002Z"),
    ],
)
def test_automatic_slot_retains_utc_timestamp(acquired: str, slot: str) -> None:
    actual = weekly_update._automatic_slot(2026, datetime.fromisoformat(acquired))
    assert weekly_update._validate_slot(2026, actual) == slot


@pytest.mark.parametrize(
    "slot", ["2027-01-04T18-00-00Z", "2026-../new", "2026-a..b", "2026-a/b"]
)
def test_wrong_season_and_unsafe_publication_slots_are_rejected(slot: str) -> None:
    with pytest.raises(ValueError, match="safe identifier in the selected season"):
        weekly_update._validate_slot(2026, slot)


@pytest.mark.parametrize(
    "slot",
    [
        "2026-09-26",
        "2026-preseason",
        "2026-09-26T12-09-11Z",
        "2026-2027-01-04T18-00-00Z",
    ],
)
def test_existing_and_timestamped_publication_slots_are_valid(slot: str) -> None:
    assert weekly_update._validate_slot(2026, slot) == slot


def test_weekly_report_movers_use_latest_earlier_official_slot() -> None:
    config = {
        "schema_version": "1.0",
        "publication_slots": [
            {"id": "2026-preseason", "status": "official"},
            {"id": "2026-09-07", "status": "temporary"},
            {"id": "2026-09-08", "status": "official"},
            {"id": "2026-09-09", "status": "temporary"},
            {"id": "2026-09-13", "status": "official"},
        ],
        "snapshots": [
            {
                "display_label": "Preseason",
                "publication_slot": "2026-preseason",
                "source": "data/processed/snapshots/2026/2026-preseason-context/predictive/context",
            },
            {
                "display_label": "Sep. 7",
                "publication_slot": "2026-09-07",
                "source": "data/processed/snapshots/2026/2026-weekly-2026-09-07T13-42-50.853587Z-context/predictive/context",
            },
            {
                "display_label": "Week 2",
                "publication_slot": "2026-09-08",
                "source": "data/processed/snapshots/2026/2026-weekly-2026-09-08T11-43-00.275833Z-context/predictive/context",
            },
            {
                "display_label": "Week 3",
                "publication_slot": "2026-09-13",
                "source": "data/processed/snapshots/2026/2026-weekly-2026-09-13T12-02-55.255941Z-context/predictive/context",
            },
        ],
    }
    rows = _previous_rows(
        ROOT,
        config,
        "context",
        season=2026,
        publication_slot="2026-09-09",
    )
    expected_source = (
        ROOT
        / "data/processed/snapshots/2026/2026-weekly-2026-09-08T11-43-00.275833Z-context"
        / "predictive/context/rankings.csv"
    )
    with expected_source.open(newline="", encoding="utf-8") as handle:
        expected_ids = [
            row["team_id"]
            for row in csv.DictReader(handle)
            if row["subdivision"] == "fbs"
        ]
    assert [row["team_id"] for row in rows] == expected_ids


def test_update_workflow_is_manual_and_pages_stays_model_and_cfbd_free() -> None:
    workflow = Path(".github/workflows/update-rankings.yml").read_text(encoding="utf-8")
    pages = Path(".github/workflows/deploy-pages.yml").read_text(encoding="utf-8")
    assert "workflow_dispatch:" in workflow and "schedule:" not in workflow
    assert "CFBD_API_KEY" in workflow and "/games/teams" not in workflow
    assert "official:" in workflow
    assert "description: Publish this ranking as Official" in workflow
    assert "timestamp-derived from acquisition time" in workflow
    assert "default: false" in workflow
    assert "INPUT_OFFICIAL: ${{ inputs.official }}" in workflow
    assert "pull-requests: write" in workflow and "base: main" in workflow
    assert "merge" not in workflow.casefold()
    assert "add-paths:" not in workflow
    assert "weekly_updates/${{ steps.candidate.outputs.slot }}.*" not in workflow
    run_block = workflow.split("        run: |", 1)[1].split("      - name: Report", 1)[
        0
    ]
    assert "${{ inputs." not in run_block
    assert 'args=(--season "$INPUT_SEASON"' in run_block
    assert 'if [ "$INPUT_OFFICIAL" = "true" ]; then args+=(--official); fi' in run_block
    assert (
        "CFBD_API_KEY" not in pages
        and "build_snapshot" not in pages
        and "cfbd" not in pages.casefold()
    )


def test_update_workflow_commits_only_a_published_non_dry_run_candidate() -> None:
    workflow = Path(".github/workflows/update-rankings.yml").read_text(encoding="utf-8")
    expected_if = (
        "if: inputs.dry_run != true && steps.candidate.outputs.published == 'true'"
    )
    assert workflow.count(expected_if) == 2
    assert "- name: Commit approved publication candidate" in workflow
    assert "bash scripts/stage_weekly_publication_candidate.sh" in workflow
    assert 'git commit -m "$CANDIDATE_COMMIT_MESSAGE"' in workflow
    assert "git push" not in workflow
    for output_name, environment_name in (
        ("fbs_schedule_path", "FBS_SCHEDULE_PATH"),
        ("fbs_provenance_path", "FBS_PROVENANCE_PATH"),
        ("fcs_schedule_path", "FCS_SCHEDULE_PATH"),
        ("fcs_provenance_path", "FCS_PROVENANCE_PATH"),
        ("processed_games_path", "PROCESSED_GAMES_PATH"),
        ("context_snapshot_path", "CONTEXT_SNAPSHOT_PATH"),
        ("history_snapshot_path", "HISTORY_SNAPSHOT_PATH"),
        ("performance_snapshot_path", "PERFORMANCE_SNAPSHOT_PATH"),
        ("quality_of_record_snapshot_path", "QUALITY_OF_RECORD_SNAPSHOT_PATH"),
        ("quality_of_results_snapshot_path", "QUALITY_OF_RESULTS_SNAPSHOT_PATH"),
        ("priorless_snapshots_path", "PRIORLESS_SNAPSHOTS_PATH"),
        ("report_md_path", "REPORT_MD_PATH"),
        ("report_json_path", "REPORT_JSON_PATH"),
        ("publish_config_path", "PUBLISH_CONFIG_PATH"),
        ("site_data_path", "SITE_DATA_PATH"),
    ):
        assert (
            f"{environment_name}: ${{{{ steps.candidate.outputs.{output_name} }}}}"
            in workflow
        )


def _write_candidate_file(
    root: Path, relative_path: str, content: str = "candidate\n"
) -> None:
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _candidate_environment() -> dict[str, str]:
    return {
        "FBS_SCHEDULE_PATH": "data/raw/cfbd/games/2026.json",
        "FBS_PROVENANCE_PATH": "data/raw/cfbd/games/2026.json.provenance.json",
        "FCS_SCHEDULE_PATH": "data/raw/cfbd/games/2026-fcs.json",
        "FCS_PROVENANCE_PATH": "data/raw/cfbd/games/2026-fcs.json.provenance.json",
        "PROCESSED_GAMES_PATH": "data/processed/cfbd/games.csv",
        "CONTEXT_SNAPSHOT_PATH": "data/processed/snapshots/2026/actual-context/predictive/context",
        "HISTORY_SNAPSHOT_PATH": "data/processed/snapshots/2026/actual-history/predictive/history",
        "PERFORMANCE_SNAPSHOT_PATH": "data/processed/snapshots/2026/actual-performance/performance",
        "QUALITY_OF_RECORD_SNAPSHOT_PATH": "data/processed/snapshots/2026/actual-performance/performance/quality_of_record",
        "QUALITY_OF_RESULTS_SNAPSHOT_PATH": "data/processed/snapshots/2026/actual-performance/performance/quality_of_results_v2",
        "PRIORLESS_SNAPSHOTS_PATH": "data/processed/snapshots/2026/actual-context/priorless",
        "REPORT_MD_PATH": "data/processed/weekly_updates/2026-09-12.md",
        "REPORT_JSON_PATH": "data/processed/weekly_updates/2026-09-12.json",
        "PUBLISH_CONFIG_PATH": "site/publish_config.json",
        "SITE_DATA_PATH": "site/data",
    }


def _candidate_repo(tmp_path: Path) -> dict[str, str]:
    (tmp_path / ".gitignore").write_text(
        "data/raw/\ndata/processed/\n", encoding="utf-8"
    )
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    environment = _candidate_environment()
    for relative_path in environment.values():
        if relative_path == environment["PRIORLESS_SNAPSHOTS_PATH"]:
            for variant in (
                "quality_of_play",
                "quality_of_record",
                "quality_of_results",
            ):
                _write_candidate_file(
                    tmp_path, f"{relative_path}/{variant}/metadata.json"
                )
            continue
        if relative_path.endswith(
            (
                "context",
                "history",
                "performance",
                "quality_of_record",
                "quality_of_results_v2",
                "data",
            )
        ):
            _write_candidate_file(tmp_path, f"{relative_path}/artifact.json")
        else:
            _write_candidate_file(tmp_path, relative_path)
    _write_candidate_file(tmp_path, "site/data/manifest.json")
    _write_candidate_file(tmp_path, "site/api/publications.json")
    _write_candidate_file(tmp_path, "data/processed/research/should-stay-ignored.txt")
    _write_candidate_file(tmp_path, "data/raw/private/cache.json")
    _write_candidate_file(tmp_path, ".venv/should-stay-ignored.txt")
    return environment


def test_candidate_staging_force_adds_only_durable_ignored_publication_artifacts(
    tmp_path: Path,
) -> None:
    environment = _candidate_repo(tmp_path)
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/stage_weekly_publication_candidate.sh")],
        cwd=tmp_path,
        env={**os.environ, **environment},
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    staged = subprocess.run(
        ["git", "diff", "--cached", "--name-only"],
        cwd=tmp_path,
        check=True,
        text=True,
        capture_output=True,
    ).stdout.splitlines()
    assert set(staged) == {
        "data/raw/cfbd/games/2026.json",
        "data/raw/cfbd/games/2026.json.provenance.json",
        "data/raw/cfbd/games/2026-fcs.json",
        "data/raw/cfbd/games/2026-fcs.json.provenance.json",
        "data/processed/cfbd/games.csv",
        "data/processed/snapshots/2026/actual-context/predictive/context/artifact.json",
        "data/processed/snapshots/2026/actual-history/predictive/history/artifact.json",
        "data/processed/snapshots/2026/actual-performance/performance/artifact.json",
        "data/processed/snapshots/2026/actual-performance/performance/quality_of_record/artifact.json",
        "data/processed/snapshots/2026/actual-performance/performance/quality_of_results_v2/artifact.json",
        "data/processed/snapshots/2026/actual-context/priorless/quality_of_play/metadata.json",
        "data/processed/snapshots/2026/actual-context/priorless/quality_of_record/metadata.json",
        "data/processed/snapshots/2026/actual-context/priorless/quality_of_results/metadata.json",
        "data/processed/weekly_updates/2026-09-12.md",
        "data/processed/weekly_updates/2026-09-12.json",
        "site/publish_config.json",
        "site/data/artifact.json",
        "site/data/manifest.json",
    }


def test_candidate_staging_rejects_any_pre_staged_non_publication_path(
    tmp_path: Path,
) -> None:
    environment = _candidate_repo(tmp_path)
    _write_candidate_file(tmp_path, "unrelated-source-edit.txt")
    subprocess.run(
        ["git", "add", "unrelated-source-edit.txt"], cwd=tmp_path, check=True
    )
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/stage_weekly_publication_candidate.sh")],
        cwd=tmp_path,
        env={**os.environ, **environment},
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode != 0
    assert (
        "Refusing to commit non-publication path: unrelated-source-edit.txt"
        in result.stderr
    )


def test_default_weekly_root_is_repository_with_project_and_publication_markers() -> (
    None
):
    assert weekly_update._root() == ROOT
    assert (weekly_update._root() / "pyproject.toml").is_file()
    assert (weekly_update._root() / "site/publish_config.json").is_file()


def test_committed_week4_report_preserves_its_context_1_3_baseline() -> None:
    config = json.loads((ROOT / "site/publish_config.json").read_text(encoding="utf-8"))
    report = json.loads(
        (ROOT / "data/processed/weekly_updates/2026-09-20.json").read_text(
            encoding="utf-8"
        )
    )
    context_path = next(
        ROOT / entry["source"]
        for entry in config["snapshots"]
        if entry.get("publication_slot") == "2026-09-20"
        and entry.get("source", "").endswith("/predictive/context")
    )
    metadata = json.loads((context_path / "metadata.json").read_text(encoding="utf-8"))
    context = Snapshot(str(metadata["snapshot_id"]), context_path, metadata)
    baseline = weekly_update._previous_official_comparison(
        ROOT, config, "context", season=2026, publication_slot="2026-09-20"
    )

    assert baseline is not None
    assert baseline.display_label == "Week 3"
    assert context.metadata["prior_model_version"] == "1.4"
    assert report["context_movement_baseline"] == "Week 3 (Context 1.3 retrospective)"
    assert report["effective_cutoff"] == metadata["effective_cutoff"]


def test_committed_week4_report_uses_week3_history_baseline() -> None:
    config = json.loads((ROOT / "site/publish_config.json").read_text(encoding="utf-8"))
    report = json.loads(
        (ROOT / "data/processed/weekly_updates/2026-09-20.json").read_text(
            encoding="utf-8"
        )
    )
    history_path = next(
        ROOT / entry["source"]
        for entry in config["snapshots"]
        if entry.get("publication_slot") == "2026-09-20"
        and entry.get("source", "").endswith("/predictive/history")
    )
    metadata = json.loads((history_path / "metadata.json").read_text(encoding="utf-8"))
    history = Snapshot(str(metadata["snapshot_id"]), history_path, metadata)
    baseline = weekly_update._previous_official_comparison(
        ROOT, config, "history", season=2026, publication_slot="2026-09-20"
    )

    assert baseline is not None
    assert baseline.snapshot_id == "2026-weekly-2026-09-13T12-02-55.255941Z-history"
    assert report["history_movement_baseline"] == baseline.display_label == "Week 3"
    assert report["history_movers"] == weekly_update._movement(
        history,
        weekly_update._previous_rows(
            ROOT, config, "history", season=2026, publication_slot="2026-09-20"
        ),
    )


def test_update_rankings_script_reaches_publish_config_with_default_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise the real CLI entry point without fetching or mutating data."""
    timestamp = datetime(2026, 9, 12, 15, tzinfo=UTC)

    class StopAfterConfigLoad(Exception):
        pass

    monkeypatch.setattr(
        weekly_update,
        "fetch_current_season",
        lambda **_: CurrentSeasonAcquisition(
            2026,
            timestamp,
            {"fbs": timestamp, "fcs": timestamp},
            {"fbs": [], "fcs": []},
            {},
        ),
    )
    monkeypatch.setattr(weekly_update, "update_processed_game_corpus", lambda **_: {})
    original_load = weekly_update._load_json

    def load_then_stop(path: Path) -> dict:
        original_load(path)
        assert path == ROOT / "site/publish_config.json"
        raise StopAfterConfigLoad

    monkeypatch.setattr(weekly_update, "_load_json", load_then_stop)
    monkeypatch.setattr(sys, "argv", ["scripts/update_rankings.py", "--season", "2026"])
    with pytest.raises(StopAfterConfigLoad):
        runpy.run_path(str(ROOT / "scripts/update_rankings.py"), run_name="__main__")


def test_update_rankings_script_forwards_official_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def prepare(**kwargs: object) -> SimpleNamespace:
        captured.update(kwargs)
        return SimpleNamespace(
            published=False,
            publication_slot="2026-09-12",
            report={},
        )

    monkeypatch.setattr(weekly_update, "prepare_weekly_update", prepare)
    monkeypatch.setattr(
        sys,
        "argv",
        ["scripts/update_rankings.py", "--season", "2026", "--official"],
    )
    runpy.run_path(str(ROOT / "scripts/update_rankings.py"), run_name="__main__")

    assert captured["season"] == 2026
    assert captured["official"] is True


def test_unchanged_detection_includes_quality_of_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(tmp_path)
    timestamp = datetime(2026, 9, 12, 15, tzinfo=UTC)
    monkeypatch.setattr(
        weekly_update, "fetch_current_season", lambda **_: _acquisition(root, timestamp)
    )
    update = prepare_weekly_update(season=2026, root=root)
    config = json.loads((root / "site/publish_config.json").read_text())
    arguments = (
        root,
        config,
        update.context,
        update.history,
        update.performance,
        update.quality_of_record,
        update.quality_of_results,
    )
    assert not weekly_update._is_publishable_change(
        *arguments,
        publication_slot=update.publication_slot,
        publication_status="temporary",
    )
    path = update.quality_of_record.directory / "rankings.csv"
    original = path.read_bytes()
    path.write_bytes(original + b"\n")
    # Compare the independently retained candidate against a changed published
    # Record artifact while Context, History, and Play remain identical.
    import shutil

    candidate_dir = root / "record-candidate"
    shutil.copytree(update.quality_of_record.directory, candidate_dir)
    (candidate_dir / "rankings.csv").write_bytes(original)
    candidate = Snapshot(
        update.quality_of_record.snapshot_id,
        candidate_dir,
        update.quality_of_record.metadata,
    )
    assert weekly_update._is_publishable_change(
        *arguments[:-2],
        candidate,
        update.quality_of_results,
        publication_slot=update.publication_slot,
        publication_status="temporary",
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("model", "quality_of_record_v1"),
        ("model", "quality_of_results_v1"),
        ("margin_weight", 0.5),
        ("source_context_metadata_sha256", "bad"),
    ],
)
def test_results_export_rejects_corrupted_identity_and_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, value: object
) -> None:
    from gippyrank.site_data import SiteDataValidationError, build_site_data

    root = _root(tmp_path)
    timestamp = datetime(2026, 9, 12, 15, tzinfo=UTC)
    monkeypatch.setattr(
        weekly_update, "fetch_current_season", lambda **_: _acquisition(root, timestamp)
    )
    update = prepare_weekly_update(season=2026, root=root)
    metadata_path = update.quality_of_results.directory / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata[field] = value
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(SiteDataValidationError):
        build_site_data(
            root=root,
            config_path=root / "site/publish_config.json",
            output_directory=root / "site/data",
        )


def test_candidate_staging_rejects_missing_results(tmp_path: Path) -> None:
    environment = _candidate_repo(tmp_path)
    shutil.rmtree(tmp_path / environment["QUALITY_OF_RESULTS_SNAPSHOT_PATH"])
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/stage_weekly_publication_candidate.sh")],
        cwd=tmp_path,
        env={**os.environ, **environment},
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode != 0


def test_results_generation_failure_does_not_promote_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(tmp_path)
    timestamp = datetime(2026, 9, 12, 15, tzinfo=UTC)
    monkeypatch.setattr(
        weekly_update, "fetch_current_season", lambda **_: _acquisition(root, timestamp)
    )

    def fail(**kwargs: object) -> None:
        raise ValueError("invalid Results")

    monkeypatch.setattr(
        weekly_update,
        "build_quality_of_results_snapshot",
        lambda *args, **kwargs: fail(**kwargs),
    )
    before = (root / "site/publish_config.json").read_bytes()
    with pytest.raises(ValueError, match="invalid Results"):
        prepare_weekly_update(season=2026, root=root)
    assert (root / "site/publish_config.json").read_bytes() == before
    assert not (root / "data/processed/snapshots").exists()


@pytest.mark.parametrize("change", ["rankings", "methodology"])
def test_results_change_triggers_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    root = _root(tmp_path)
    timestamp = datetime(2026, 9, 12, 15, tzinfo=UTC)
    monkeypatch.setattr(
        weekly_update, "fetch_current_season", lambda **_: _acquisition(root, timestamp)
    )
    update = prepare_weekly_update(season=2026, root=root)
    config = json.loads((root / "site/publish_config.json").read_text())
    candidate_dir = root / "results-candidate"
    shutil.copytree(update.quality_of_results.directory, candidate_dir)
    candidate = Snapshot(
        update.quality_of_results.snapshot_id,
        candidate_dir,
        update.quality_of_results.metadata,
    )
    if change == "rankings":
        with (candidate_dir / "rankings.csv").open("a") as handle:
            handle.write("\n")
    else:
        metadata = update.quality_of_results.directory / "metadata.json"
        legacy = {
            **update.quality_of_results.metadata,
            "model": "quality_of_results_v1",
            "model_version": "1.0",
            "margin_weight": 0.40,
        }
        metadata.write_text(json.dumps(legacy))
    assert weekly_update._is_publishable_change(
        root,
        config,
        update.context,
        update.history,
        update.performance,
        update.quality_of_record,
        candidate,
        publication_slot=update.publication_slot,
        publication_status="temporary",
    )


def test_priorless_nonconvergence_prevents_weekly_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    from gippyrank import priorless_snapshot

    root = _root(tmp_path)
    timestamp = datetime(2026, 9, 12, 15, tzinfo=UTC)
    config_path = root / "site/publish_config.json"
    original = config_path.read_bytes()
    infer = priorless_snapshot.infer_priorless

    def nonconvergent(teams, games, likelihood, variant, **configuration):
        result = infer(teams, games, likelihood, variant, **configuration)
        return (
            replace(result, converged=False)
            if variant == "quality_of_results"
            else result
        )

    monkeypatch.setattr(priorless_snapshot, "infer_priorless", nonconvergent)
    monkeypatch.setattr(
        weekly_update, "fetch_current_season", lambda **_: _acquisition(root, timestamp)
    )
    with pytest.raises(ValueError, match="Inference did not converge"):
        prepare_weekly_update(season=2026, root=root)

    assert config_path.read_bytes() == original
    assert not list((root / "data/processed/snapshots").rglob("priorless"))


def test_same_cutoff_promotes_numerically_equivalent_priorless_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    import numpy as np

    from gippyrank import priorless_snapshot

    root = _root(tmp_path)
    timestamp = datetime(2026, 9, 12, 15, tzinfo=UTC)
    monkeypatch.setattr(
        weekly_update, "fetch_current_season", lambda **_: _acquisition(root, timestamp)
    )
    interim = prepare_weekly_update(season=2026, root=root)
    before = weekly_update._tree_hash(root / "data/processed/snapshots")
    infer = priorless_snapshot.infer_priorless

    def rounded(*args, **kwargs):
        result = infer(*args, **kwargs)
        pmfs = {team: pmf.copy() for team, pmf in result.pmfs.items()}
        pmfs["1"][0] = np.nextafter(pmfs["1"][0], 1.0)
        return replace(result, pmfs=pmfs)

    monkeypatch.setattr(priorless_snapshot, "infer_priorless", rounded)
    official = prepare_weekly_update(season=2026, root=root, official=True)

    assert official.published
    assert official.report["publication_status"] == "official"
    assert official.priorless == interim.priorless
    assert weekly_update._tree_hash(root / "data/processed/snapshots") == before


def test_priorless_inputs_and_replay_work_without_context_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gippyrank.priorless import infer_priorless
    from gippyrank.priorless_inputs import INFERENCE_INPUTS_FILE, load_priorless_inputs
    from gippyrank.priorless_snapshot import (
        replay_priorless_snapshot,
        validate_priorless_against_context,
        validate_priorless_replay,
    )

    root = _root(tmp_path / "source")
    timestamp = datetime(2026, 9, 12, 15, tzinfo=UTC)
    monkeypatch.setattr(
        weekly_update, "fetch_current_season", lambda **_: _acquisition(root, timestamp)
    )
    update = prepare_weekly_update(season=2026, root=root)
    references = tmp_path / "retained"
    shutil.copytree(update.priorless[0].directory.parent, references)
    inputs_only = tmp_path / "inputs-only"
    inputs_only.mkdir()
    for name in (INFERENCE_INPUTS_FILE, "included_games.csv"):
        shutil.copyfile(update.priorless[0].directory / name, inputs_only / name)
    # Remove the paired Context publication, informative priors and posteriors,
    # historical likelihood source, and the entire processed game corpus.
    shutil.rmtree(root)

    inputs = load_priorless_inputs(inputs_only)
    for snapshot in update.priorless:
        variant = snapshot.metadata["ranking_variant"]
        result = infer_priorless(
            inputs.teams,
            inputs.games,
            inputs.likelihood,
            variant,
            **{
                field: inputs.configuration[field]
                for field in ("max_iterations", "tolerance", "damping")
            },
        )
        assert result.converged
        reference = references / variant
        replay = replay_priorless_snapshot(reference, tmp_path / "replays" / variant)
        assert (
            validate_priorless_replay(reference, replay.directory)[
                "full_network_max_absolute_pmf_difference"
            ]
            == 0
        )
    with pytest.raises(FileNotFoundError):
        validate_priorless_against_context(
            update.context.directory, references / "quality_of_play", root=root
        )


def test_priorless_publication_requires_converged_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gippyrank.priorless_backfill import backfill_priorless
    from gippyrank.priorless_snapshot import replay_priorless_snapshot
    from gippyrank.site_data import SiteDataValidationError, build_site_data

    root = _root(tmp_path)
    timestamp = datetime(2026, 9, 12, 15, tzinfo=UTC)
    monkeypatch.setattr(
        weekly_update, "fetch_current_season", lambda **_: _acquisition(root, timestamp)
    )
    update = prepare_weekly_update(season=2026, root=root)
    diagnostics_path = update.context.directory / "diagnostics.json"
    diagnostics = json.loads(diagnostics_path.read_bytes())
    diagnostics["converged"] = False
    diagnostics_path.write_text(json.dumps(diagnostics))
    reason = f"{update.context.snapshot_id}: Inference did not converge"

    replay_priorless_snapshot(update.priorless[0], root / "standalone-replay")
    config = json.loads((root / "site/publish_config.json").read_bytes())
    sources = {
        snapshot.directory.relative_to(root).as_posix()
        for snapshot in (update.context, *update.priorless)
    }
    config["snapshots"] = [
        entry for entry in config["snapshots"] if entry["source"] in sources
    ]
    paired_config = root / "site/paired-publication.json"
    paired_config.write_text(json.dumps(config))
    with pytest.raises(SiteDataValidationError, match=reason):
        build_site_data(
            root=root, config_path=paired_config, output_directory=root / "export"
        )

    report = backfill_priorless(root=root)
    assert report["status"] == "blocked"
    assert reason in report["blockers"][0]

    # Reconstruction must also check Context before generating missing outputs.
    shutil.rmtree(update.priorless[0].directory.parent)
    report = backfill_priorless(root=root)
    assert report["status"] == "blocked"
    assert reason in report["blockers"][0]
    assert not update.priorless[0].directory.parent.exists()


@pytest.mark.parametrize("damage", ["missing", "population", "digest"])
def test_priorless_publication_requires_valid_context_posterior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    from gippyrank.priorless_backfill import backfill_priorless
    from gippyrank.priorless_snapshot import (
        replay_priorless_snapshot,
        validate_priorless_against_context,
    )
    from gippyrank.snapshot_artifacts import read_pmfs, write_pmfs

    root = _root(tmp_path)
    timestamp = datetime(2026, 9, 12, 15, tzinfo=UTC)
    monkeypatch.setattr(
        weekly_update, "fetch_current_season", lambda **_: _acquisition(root, timestamp)
    )
    update = prepare_weekly_update(season=2026, root=root)
    path = update.context.directory / "posterior_pmfs.csv"
    if damage == "missing":
        path.unlink()
        error, reason = FileNotFoundError, "posterior_pmfs.csv"
    else:
        pmfs = read_pmfs(path)
        if damage == "population":
            del pmfs["1"]
            reason = "Paired Context posterior population mismatch"
        else:
            assert pmfs["1"][0] != pmfs["1"][1]
            pmfs["1"] = pmfs["1"][::-1]
            reason = "Context posterior hash mismatch"
        error = ValueError
        write_pmfs(path, pmfs)

    snapshot = update.priorless[0]
    replay_priorless_snapshot(snapshot, root / "standalone-replay")
    with pytest.raises(error, match=reason):
        validate_priorless_against_context(update.context, snapshot, root=root)
    shutil.rmtree(snapshot.directory.parent)
    report = backfill_priorless(root=root)
    assert report["status"] == "blocked"
    assert reason in report["blockers"][0]
    assert not snapshot.directory.parent.exists()


@pytest.mark.parametrize(
    "damage", ["metadata", "removed variant", "inputs", "updated metadata and artifact"]
)
def test_stale_priorless_replay_assurance_is_discarded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    from gippyrank.posterior.snapshots import sha256
    from gippyrank.priorless_backfill import backfill_priorless
    from gippyrank.priorless_inputs import INFERENCE_INPUTS_FILE

    validate = runpy.run_path(str(ROOT / "scripts/validate_priorless.py"))
    retain = validate["retain_replay_assurances"]
    root = _root(tmp_path / "source")
    timestamp = datetime(2026, 9, 12, 15, tzinfo=UTC)
    monkeypatch.setattr(
        weekly_update, "fetch_current_season", lambda **_: _acquisition(root, timestamp)
    )
    update = prepare_weekly_update(season=2026, root=root, official=True)
    report = backfill_priorless(root=root)
    publication = report["publications"][0]
    previous = [
        {
            "publication_slot": publication["publication_slot"],
            "variants": {
                variant: {"retained_metadata_sha256": entry["metadata_sha256"]}
                for variant, entry in publication["variants"].items()
            },
        }
    ]
    assert retain(root, [publication], previous) == (previous, [])
    damaged = update.priorless[0].directory
    metadata_path = damaged / "metadata.json"
    if damage == "metadata":
        metadata_path.write_bytes(metadata_path.read_bytes() + b"\n")
    elif damage == "removed variant":
        shutil.rmtree(damaged)
    else:
        path = damaged / INFERENCE_INPUTS_FILE
        path.write_bytes(path.read_bytes() + b"\n")
        if damage == "updated metadata and artifact":
            metadata = json.loads(metadata_path.read_bytes())
            metadata["artifact_sha256"][path.name] = sha256(path)
            metadata_path.write_text(json.dumps(metadata))

    kept, blockers = retain(root, [publication], previous)

    assert set(kept[0]["variants"]) == {"quality_of_record", "quality_of_results"}
    assert len(blockers) == 1 and "quality_of_play" in blockers[0]


@pytest.mark.parametrize(
    "damage",
    [
        "ranking",
        "history_missing_rankings_json",
        "play_missing_rankings_json",
        "record_missing_rankings_json",
        "history_mismatched_rankings_json",
        "history_team_seasons",
        "history_diagnostics",
        "history_display_ranks",
        "record_converged",
        "record_iterations",
        "record_max_message_delta",
        "record_inference",
        "record_eligible_games",
        "record_eligible_evidence_count",
    ],
)
def test_failed_same_cutoff_promotion_preserves_published_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    from gippyrank.publication_artifacts import PublicationDataError
    from gippyrank.site_data import SiteDataValidationError

    root = _root(tmp_path)
    timestamp = datetime(2026, 9, 12, 15, tzinfo=UTC)
    monkeypatch.setattr(
        weekly_update, "fetch_current_season", lambda **_: _acquisition(root, timestamp)
    )
    interim = prepare_weekly_update(season=2026, root=root)
    paired_original = None
    if damage == "ranking":
        artifact = interim.performance.directory / "rankings.csv"
        original = artifact.read_bytes()
        with artifact.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        rows[0]["expected_rank"] = "1.9876"
        _write_csv(artifact, list(rows[0]), rows)
        companion = artifact.with_suffix(".json")
        paired_original = companion.read_bytes()
        json_rows = json.loads(paired_original)
        json_rows[0]["expected_rank"] = 1.9876
        companion.write_text(json.dumps(json_rows))
        error, reason = SiteDataValidationError, "PMF expected rank disagrees"
    elif damage.endswith("_missing_rankings_json"):
        snapshot = {
            "history": interim.history,
            "play": interim.performance,
            "record": interim.quality_of_record,
        }[damage.removesuffix("_missing_rankings_json")]
        artifact = snapshot.directory / "rankings.json"
        original = artifact.read_bytes()
        artifact.unlink()
        error, reason = FileNotFoundError, "rankings.json"
    elif damage == "history_mismatched_rankings_json":
        artifact = interim.history.directory / "rankings.json"
        original = artifact.read_bytes()
        rows = json.loads(original)
        rows[0]["expected_rank"] = 1.9876
        artifact.write_text(json.dumps(rows))
        error, reason = ValueError, r"rankings\.csv differs from rankings\.json"
    elif damage == "history_team_seasons":
        artifact = interim.history.directory / "team_seasons.json"
        original = artifact.read_bytes()
        artifact.unlink()
        error, reason = PublicationDataError, "team-season prediction source is invalid"
    elif damage == "history_diagnostics":
        artifact = interim.history.directory / "diagnostics.json"
        original = artifact.read_bytes()
        diagnostics = json.loads(original)
        diagnostics["converged"] = False
        artifact.write_text(json.dumps(diagnostics))
        error, reason = (
            ValueError,
            f"{interim.history.snapshot_id}: Inference did not converge",
        )
    elif damage == "history_display_ranks":
        artifact = interim.history.directory / "rankings.csv"
        original = artifact.read_bytes()
        with artifact.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        first, second = (row for row in rows if row["subdivision"] == "fbs")
        assert (
            abs(float(first["expected_rank"]) - float(second["expected_rank"])) > 0.01
        )
        first["display_rank"], second["display_rank"] = (
            second["display_rank"],
            first["display_rank"],
        )
        _write_csv(artifact, list(rows[0]), rows)
        error, reason = ValueError, "retained display ranks disagree with replay"
    elif damage.startswith("record_eligible_"):
        artifact = interim.quality_of_record.directory / "rankings.csv"
        original = artifact.read_bytes()
        with artifact.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        field = damage.removeprefix("record_")
        row = next(row for row in rows if row["team_id"] == "1")
        assert row[field] == "1"
        row[field] = "47"
        _write_csv(artifact, list(rows[0]), rows)
        error, reason = ValueError, f"retained {field} disagrees with replay"
    else:
        snapshot = interim.quality_of_record
        artifact = snapshot.directory / "diagnostics.json"
        original = artifact.read_bytes()
        diagnostics = json.loads(original)
        config = snapshot.metadata["posterior_inference_configuration"]
        field = damage.removeprefix("record_")
        diagnostics[field], reason = {
            "converged": (False, "Inference did not converge"),
            "iterations": (
                config["max_iterations"] + 1,
                "Invalid inference iteration count",
            ),
            "max_message_delta": (
                config["tolerance"] * 2,
                "Inference convergence tolerance mismatch",
            ),
            "inference": ("different_engine", "Inference implementation mismatch"),
        }[field]
        artifact.write_text(json.dumps(diagnostics))
        error, reason = ValueError, f"{snapshot.snapshot_id}: {reason}"

    config = root / "site/publish_config.json"
    before = config.read_bytes()
    site = weekly_update._tree_hash(root / "site/data")
    api = weekly_update._tree_hash(root / "site/api")
    with pytest.raises(error, match=reason):
        prepare_weekly_update(season=2026, root=root, official=True)
    assert config.read_bytes() == before
    assert weekly_update._tree_hash(root / "site/data") == site
    assert weekly_update._tree_hash(root / "site/api") == api

    artifact.write_bytes(original)
    if paired_original is not None:
        companion.write_bytes(paired_original)
    assert prepare_weekly_update(season=2026, root=root, official=True).published


@pytest.mark.parametrize("destination_kind", ["file", "symlink"])
def test_weekly_update_preserves_an_invalid_export_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, destination_kind: str
) -> None:
    root = _root(tmp_path)
    timestamp = datetime(2026, 9, 12, 15, tzinfo=UTC)
    monkeypatch.setattr(
        weekly_update, "fetch_current_season", lambda **_: _acquisition(root, timestamp)
    )
    config = root / "site/publish_config.json"
    original_config = config.read_bytes()
    site_data = root / "site/data"
    site_data.mkdir()
    (site_data / "original.txt").write_bytes(b"original site data\n")
    original_site = weekly_update._tree_hash(site_data)
    destination = root / "site/api"
    original_export = b"original file\r\n"
    if destination_kind == "file":
        destination.write_bytes(original_export)
        error = "export destination must be a directory"
    else:
        destination.symlink_to(root / "missing-export", target_is_directory=True)
        error = "export directory must not be a symlink"

    with pytest.raises(ValueError, match=error):
        prepare_weekly_update(season=2026, root=root)

    assert config.read_bytes() == original_config
    assert weekly_update._tree_hash(site_data) == original_site
    if destination_kind == "file":
        assert destination.read_bytes() == original_export
    else:
        assert destination.readlink() == root / "missing-export"


def test_retained_display_order_accepts_numerical_ties(tmp_path: Path) -> None:
    import numpy as np

    from gippyrank.snapshot_artifacts import summarize_rankings, write_csv

    counts = {"a": 1, "b": 1, "c": 1}
    teams = {team: {"team_name": team} for team in counts}
    near_tie = np.array([0.5 + 1e-9, 0.5 - 1e-9, 0])
    other = np.array([0.1, 0.2, 0.7])
    retained_pmfs = {"a": near_tie, "b": near_tie[[1, 0, 2]], "c": other}
    fresh_pmfs = {"a": retained_pmfs["b"], "b": near_tie, "c": other}
    retained = Snapshot("snapshot", tmp_path / "retained", {"snapshot_id": "snapshot"})
    fresh = Snapshot("snapshot", tmp_path / "fresh", {"snapshot_id": "snapshot"})
    for snapshot, pmfs in ((retained, retained_pmfs), (fresh, fresh_pmfs)):
        snapshot.directory.mkdir()
        write_csv(
            snapshot.directory / "rankings.csv", summarize_rankings(teams, counts, pmfs)
        )
    assert weekly_update._rows(retained)[0]["team_id"] == "a"
    assert weekly_update._rows(fresh)[0]["team_id"] == "b"

    weekly_update._validate_retained_rankings(
        retained, fresh, retained_pmfs, fresh_pmfs
    )


@pytest.mark.parametrize(
    "damage",
    [
        "blocked slot",
        "missing variant",
        "missing slot",
        "duplicate slot",
        "unexpected slot",
        "unregistered variant",
        "different registered source",
        "missing registered source",
        "reissued Context",
        "changed Context metadata",
        "missing Context posterior",
        "changed publication status",
        "changed publication order",
        "wrong Performance cutoff",
        "wrong Performance Context",
        "duplicate Performance counterpart",
    ],
)
def test_validate_priorless_rejects_partial_reconstruction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    from gippyrank.priorless_backfill import backfill_priorless

    root = _root(tmp_path)
    timestamp = datetime(2026, 9, 12, 15, tzinfo=UTC)
    monkeypatch.setattr(
        weekly_update, "fetch_current_season", lambda **_: _acquisition(root, timestamp)
    )
    first = prepare_weekly_update(season=2026, root=root)
    timestamp = datetime(2026, 9, 13, 15, tzinfo=UTC)
    prepare_weekly_update(season=2026, root=root)
    report = backfill_priorless(root=root)
    damaged = report["publications"][0]
    previous = [
        {
            "publication_slot": entry["publication_slot"],
            "variants": {
                variant: {"retained_metadata_sha256": detail["metadata_sha256"]}
                for variant, detail in entry["variants"].items()
            },
        }
        for entry in report["publications"]
    ]
    if damage == "blocked slot":
        reason = "Context inputs failed validation"
        damaged.update(validation_status="blocked", error=reason)
        del damaged["variants"]
        report["status"] = "blocked"
        report["blockers"] = [f"{damaged['publication_slot']}: {reason}"]
        expected = previous[1:]
    elif damage == "missing variant":
        reason = "reconstruction inventory must contain all three Priorless variants"
        del damaged["variants"]["quality_of_play"]
        expected = [
            {
                **previous[0],
                "variants": {
                    variant: previous[0]["variants"][variant]
                    for variant in damaged["variants"]
                },
            },
            previous[1],
        ]
    elif damage == "missing slot":
        reason = "retained Context publication missing from reconstruction inventory"
        report["publications"].pop(0)
        expected = previous[1:]
    elif damage == "duplicate slot":
        reason = "duplicate publication in reconstruction inventory"
        report["publications"].append(damaged)
        expected = previous[1:]
    elif damage == "unexpected slot":
        reason = "reconstruction inventory has no eligible retained Context publication"
        damaged["publication_slot"] = "2026-unconfigured"
        previous[0]["publication_slot"] = damaged["publication_slot"]
        expected = previous[1:]
    elif damage in {
        "reissued Context",
        "changed Context metadata",
        "missing Context posterior",
    }:
        context = first.context.directory
        if damage == "reissued Context":
            new_context = root / "reissued-context"
            shutil.copytree(context, new_context)
            path = new_context / "metadata.json"
            metadata = json.loads(path.read_bytes())
            metadata["snapshot_id"] += "-reissued"
            path.write_text(json.dumps(metadata))
            config_path = root / "site/publish_config.json"
            config = json.loads(config_path.read_bytes())
            item = next(
                entry
                for entry in config["snapshots"]
                if entry["source"] == context.relative_to(root).as_posix()
            )
            item["source"] = new_context.relative_to(root).as_posix()
            config_path.write_text(json.dumps(config))
        elif damage == "changed Context metadata":
            path = context / "metadata.json"
            path.write_bytes(path.read_bytes() + b"\n")
        else:
            (context / "posterior_pmfs.csv").unlink()
        reason = (
            "posterior_pmfs.csv"
            if damage == "missing Context posterior"
            else "configured Context identity or metadata hash differs from reconstruction inventory"
        )
        expected = previous[1:]
    elif damage.startswith("changed publication"):
        config_path = root / "site/publish_config.json"
        config = json.loads(config_path.read_bytes())
        if damage == "changed publication status":
            config["publication_slots"][0]["status"] = "official"
            field = "publication_status"
        else:
            config["publication_slots"].reverse()
            field = "publication_order"
        config_path.write_text(json.dumps(config))
        reason = f"configured {field} differs from reconstruction inventory"
        expected = previous
    elif damage.endswith(
        ("Performance cutoff", "Performance Context", "Performance counterpart")
    ):
        performance = first.performance.directory
        if damage == "duplicate Performance counterpart":
            config_path = root / "site/publish_config.json"
            config = json.loads(config_path.read_bytes())
            snapshot = next(
                entry
                for entry in config["snapshots"]
                if entry["source"] == performance.relative_to(root).as_posix()
            )
            config["snapshots"].append(snapshot)
            config_path.write_text(json.dumps(config))
            reason = "duplicate Performance counterpart"
        else:
            path = performance / "metadata.json"
            metadata = json.loads(path.read_bytes())
            if damage == "wrong Performance cutoff":
                metadata["effective_cutoff"] = timestamp.isoformat()
                reason = "Context/Performance evidence mismatch: effective_cutoff"
            else:
                metadata["source_context_snapshot_id"] += "-reissued"
                reason = "Performance source Context snapshot ID mismatch"
            path.write_text(json.dumps(metadata))
        expected = previous
    else:
        variant = "quality_of_play"
        source = damaged["variants"][variant]["source"]
        config_path = root / "site/publish_config.json"
        config = json.loads(config_path.read_bytes())
        item = next(entry for entry in config["snapshots"] if entry["source"] == source)
        if damage == "unregistered variant":
            config["snapshots"].remove(item)
        else:
            if damage == "different registered source":
                shutil.copytree(root / source, root / "different-source")
            item["source"] = "different-source"
        config_path.write_text(json.dumps(config))
        reason = f"{damaged['publication_slot']}/{variant}: reconstruction source must match exactly one retained publish configuration entry"
        expected = [
            {
                **previous[0],
                "variants": {
                    name: assurance
                    for name, assurance in previous[0]["variants"].items()
                    if name != variant
                },
            },
            previous[1],
        ]

    audit = root / "data/processed/priorless_backfill"
    (audit / "manifest.json").write_text(json.dumps(report))
    validation_path = audit / "validation.json"
    validation_path.write_text(json.dumps({"deterministic_replay": previous}))
    script = root / "scripts/validate_priorless.py"
    script.parent.mkdir()
    shutil.copyfile(ROOT / "scripts/validate_priorless.py", script)
    result = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, check=False
    )

    assert result.returncode != 0
    assert reason in result.stderr
    assert json.loads(validation_path.read_bytes())["deterministic_replay"] == expected


def test_failed_fresh_replay_discards_previous_assurance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import nullcontext

    from gippyrank import priorless_snapshot
    from gippyrank.priorless_backfill import backfill_priorless

    root = _root(tmp_path)
    timestamp = datetime(2026, 9, 12, 15, tzinfo=UTC)
    monkeypatch.setattr(
        weekly_update, "fetch_current_season", lambda **_: _acquisition(root, timestamp)
    )
    update = prepare_weekly_update(season=2026, root=root)
    backfill_priorless(root=root)
    path = root / "data/processed/priorless_backfill/validation.json"
    validate = runpy.run_path(str(ROOT / "scripts/validate_priorless.py"))["main"]
    scope = validate.__globals__
    monkeypatch.setitem(scope, "ROOT", root)
    monkeypatch.setitem(scope, "frozen_parity", dict)
    monkeypatch.setitem(
        scope,
        "ProcessPoolExecutor",
        lambda **_: nullcontext(SimpleNamespace(map=map)),
    )
    fresh = ["validate_priorless.py", "--replay-workers", "1"]
    monkeypatch.setattr(sys, "argv", fresh)
    validate()
    recorded = json.loads(path.read_bytes())["deterministic_replay"][0]["variants"]
    assert set(recorded) == {
        "quality_of_play",
        "quality_of_record",
        "quality_of_results",
    }

    infer = priorless_snapshot.infer_priorless

    def changed_inference(teams, games, likelihood, variant, **config):
        if variant == "quality_of_play":
            variant = "quality_of_record"
        return infer(teams, games, likelihood, variant, **config)

    with monkeypatch.context() as regression:
        regression.setattr(priorless_snapshot, "infer_priorless", changed_inference)
        with pytest.raises(
            ValueError,
            match=f"{update.publication_slot}/quality_of_play: .*replay PMFs",
        ):
            validate()

    partial = {
        variant: value
        for variant, value in recorded.items()
        if variant != "quality_of_play"
    }
    assert (
        json.loads(path.read_bytes())["deterministic_replay"][0]["variants"] == partial
    )
    monkeypatch.setattr(sys, "argv", ["validate_priorless.py"])
    validate()
    assert (
        json.loads(path.read_bytes())["deterministic_replay"][0]["variants"] == partial
    )

    monkeypatch.setattr(sys, "argv", fresh)
    validate()
    assert (
        json.loads(path.read_bytes())["deterministic_replay"][0]["variants"] == recorded
    )


def test_same_cutoff_restores_missing_variants_in_retained_families(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(tmp_path)
    timestamp = datetime(2026, 9, 12, 15, tzinfo=UTC)
    monkeypatch.setattr(
        weekly_update, "fetch_current_season", lambda **_: _acquisition(root, timestamp)
    )
    interim = prepare_weekly_update(season=2026, root=root)
    play_hash = weekly_update._tree_hash(interim.priorless[0].directory)
    interim.quality_of_results.directory.rename(root / "previous-results")
    interim.priorless[1].directory.rename(root / "previous-priorless-record")

    official = prepare_weekly_update(season=2026, root=root, official=True)

    assert official.published
    assert official.quality_of_results.directory.is_dir()
    assert official.priorless[1].directory.is_dir()
    assert weekly_update._tree_hash(official.priorless[0].directory) == play_hash


def test_backfill_rejects_variant_stored_in_wrong_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gippyrank.priorless_backfill import backfill_priorless

    root = _root(tmp_path)
    timestamp = datetime(2026, 9, 12, 15, tzinfo=UTC)
    monkeypatch.setattr(
        weekly_update, "fetch_current_season", lambda **_: _acquisition(root, timestamp)
    )
    update = prepare_weekly_update(season=2026, root=root, official=True)
    play, record, _ = update.priorless
    record.directory.rename(root / "previous-record")
    shutil.copytree(play.directory, record.directory)

    report = backfill_priorless(root=root)

    assert report["status"] == "blocked"
    assert (
        "quality_of_record: Priorless directory and variant disagree"
        in report["blockers"][0]
    )


@pytest.mark.parametrize("damage", ["missing", "invalid JSON", "missing season"])
def test_backfill_replaces_complete_inventory_when_source_metadata_is_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    from gippyrank.priorless_backfill import backfill_priorless

    root = _root(tmp_path)
    timestamp = datetime(2026, 9, 12, 15, tzinfo=UTC)
    monkeypatch.setattr(
        weekly_update, "fetch_current_season", lambda **_: _acquisition(root, timestamp)
    )
    update = prepare_weekly_update(season=2026, root=root, official=True)
    inventory = root / "data/processed/priorless_backfill/manifest.json"
    complete = backfill_priorless(root=root)
    assert complete["status"] == "complete"
    config = root / "site/publish_config.json"
    original_config = config.read_bytes()
    path = update.context.directory / "metadata.json"
    original_metadata = path.read_bytes()
    if damage == "missing":
        path.unlink()
    elif damage == "invalid JSON":
        path.write_text("{")
    else:
        path.write_text("{}")

    blocked = backfill_priorless(root=root)

    assert blocked["status"] == "blocked"
    assert json.loads(inventory.read_bytes()) == blocked
    (publication,) = blocked["publications"]
    assert publication["publication_slot"] == update.publication_slot
    assert publication["validation_status"] == "blocked"
    assert path.relative_to(root).as_posix() in publication["error"]
    assert "cannot read source metadata" in blocked["blockers"][0]
    assert config.read_bytes() == original_config
    path.write_bytes(original_metadata)
    assert backfill_priorless(root=root) == complete


@pytest.mark.parametrize("variant", ["quality_of_play", "quality_of_record"])
def test_priorless_publication_rejects_margin_weight_for_other_variants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: str
) -> None:
    from gippyrank.priorless_backfill import backfill_priorless
    from gippyrank.site_data import SiteDataValidationError, build_site_data

    root = _root(tmp_path)
    timestamp = datetime(2026, 9, 12, 15, tzinfo=UTC)
    monkeypatch.setattr(
        weekly_update, "fetch_current_season", lambda **_: _acquisition(root, timestamp)
    )
    update = prepare_weekly_update(season=2026, root=root, official=True)
    output = next(
        item for item in update.priorless if item.metadata["ranking_variant"] == variant
    )
    path = output.directory / "metadata.json"
    path.write_text(json.dumps({**output.metadata, "margin_weight": 0.25}))

    reason = "Priorless margin_weight is only valid for Quality of Results"
    report = backfill_priorless(root=root)
    assert report["status"] == "blocked"
    assert reason in report["blockers"][0]
    with pytest.raises(SiteDataValidationError, match=reason):
        build_site_data(
            root=root,
            config_path=root / "site/publish_config.json",
            output_directory=root / "export",
        )


@pytest.mark.parametrize("missing", ["all", "one"])
def test_backfill_regenerates_missing_registered_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    from gippyrank.priorless_backfill import backfill_priorless

    root = _root(tmp_path)
    timestamp = datetime(2026, 9, 12, 15, tzinfo=UTC)
    monkeypatch.setattr(
        weekly_update, "fetch_current_season", lambda **_: _acquisition(root, timestamp)
    )
    update = prepare_weekly_update(season=2026, root=root, official=True)
    config = root / "site/publish_config.json"
    original = config.read_bytes()
    play, record, results = update.priorless
    snapshot_tree = weekly_update._tree_hash(play.directory.parent)
    if missing == "all":
        play.directory.parent.rename(root / "previous-priorless")
    else:
        record.directory.rename(root / "previous-record")

    report = backfill_priorless(root=root)

    assert report["status"] == "complete"
    assert config.read_bytes() == original
    assert weekly_update._tree_hash(play.directory.parent) == snapshot_tree
    assert set(report["publications"][0]["variants"]) == {
        item.metadata["ranking_variant"] for item in (play, record, results)
    }


def test_packaged_publication_preserves_browser_data_and_stages_only_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gippyrank.publication_artifacts import load_publication_artifacts

    root = _root(tmp_path)
    timestamp = datetime(2026, 9, 12, 15, tzinfo=UTC)
    monkeypatch.setattr(
        weekly_update, "fetch_current_season", lambda **_: _acquisition(root, timestamp)
    )
    update = prepare_weekly_update(season=2026, root=root, official=True)
    local = root / "site/api"
    _write_candidate_file(local, "v1/index.json", "{}")
    _write_candidate_file(local, "rankings/stale.json", "{}")
    _write_candidate_file(
        local, f"predictions/{update.context.snapshot_id}/stale.json", "{}"
    )
    site = root / "site"
    for directory in (".publication-export-stale", ".weekly-export-stale"):
        _write_candidate_file(site, f"{directory}/previous-api/v1/index.json", "{}")

    staged = root / "pages"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/package_pages.py"),
            str(root / "site"),
            str(staged),
            "--reserve-next-publication",
        ],
        check=True,
    )
    manifest, publications = load_publication_artifacts(staged / "data")
    assert manifest["artifact_transport_version"] == "2.0"
    view = next(
        p
        for p in publications
        if p.metadata.snapshot_id == update.priorless[1].snapshot_id
    )
    assert view.metadata.source_context_snapshot_id == update.context.snapshot_id
    assert any(
        item.get("team_seasons_source_snapshot_id") == update.context.snapshot_id
        for item in manifest["snapshots"]
    )
    staged_api = staged / "api"
    assert not list(staged.glob(".*-export-*"))
    inventory = json.loads((staged_api / "publications.json").read_bytes())
    paths = {"publications.json"}
    for entry in inventory["publications"]:
        paths.add(entry["rankings_path"])
        paths.update(entry.get("prediction_weeks", {}).values())
    assert {
        p.relative_to(staged_api).as_posix() for p in staged_api.rglob("*.json")
    } == paths
    for path in paths:
        assert (staged_api / path).read_bytes() == (local / path).read_bytes()


def test_pages_reserve_uses_latest_complete_official_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gippyrank.site_data import build_site_data

    stage_pages = runpy.run_path(str(ROOT / "scripts/package_pages.py"))["stage_pages"]
    root = _root(tmp_path)
    site = root / "site"
    timestamps = iter(
        (datetime(2026, 9, 12, 15, tzinfo=UTC), datetime(2026, 9, 13, 15, tzinfo=UTC))
    )
    monkeypatch.setattr(
        weekly_update,
        "fetch_current_season",
        lambda **_: _acquisition(root, next(timestamps)),
    )

    complete = prepare_weekly_update(season=2026, root=root, official=True)
    complete_reserve = stage_pages(site, root / "pages-complete", reserve_next=True)
    assert complete_reserve > 0
    later = prepare_weekly_update(season=2026, root=root, official=True)

    config_path = site / "publish_config.json"
    config = json.loads(config_path.read_bytes())
    later_context = later.context.directory.relative_to(root).as_posix()
    config["snapshots"] = [
        entry
        for entry in config["snapshots"]
        if entry["publication_slot"] == complete.publication_slot
        or entry["source"] == later_context
    ]
    config_path.write_text(json.dumps(config), encoding="utf-8")
    build_site_data(root=root, config_path=config_path, output_directory=site / "data")

    assert (
        stage_pages(site, root / "pages-mixed", reserve_next=True) == complete_reserve
    )

    config["snapshots"] = [
        entry for entry in config["snapshots"] if entry["source"] == later_context
    ]
    config["publication_slots"] = [
        entry
        for entry in config["publication_slots"]
        if entry["id"] == later.publication_slot
    ]
    config_path.write_text(json.dumps(config), encoding="utf-8")
    build_site_data(root=root, config_path=config_path, output_directory=site / "data")

    assert stage_pages(site, root / "pages-partial", reserve_next=True) == 0
