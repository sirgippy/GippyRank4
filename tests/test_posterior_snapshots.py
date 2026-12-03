from __future__ import annotations

import csv
import hashlib
import json
import runpy
import shutil
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pytest

from gippyrank.context_comparison import (
    build_context_backfill,
    validate_context_backfill,
)
from gippyrank.performance_snapshot import build_performance_snapshot
from gippyrank.posterior.engine import LikelihoodV1
from gippyrank.posterior.snapshots import (
    _frozen_provenance,
    _prior_path,
    build_snapshot,
    corpus_provenance,
    filter_games,
    filter_games_with_audit,
    historical_schedule_rows_from_site_artifact,
    snapshot_id,
)
from gippyrank.publication_artifacts import load_publication_artifacts
from gippyrank.quality_of_record_snapshot import build_quality_of_record_snapshot
from gippyrank.site_data import (
    SiteDataValidationError,
    _validate_metadata,
    build_site_data,
)

ROOT = Path(__file__).resolve().parents[1]


def test_context14_snapshot_routing_is_default_and_versioned() -> None:
    annual = ROOT / "data/processed/preseason/context_v1_4/annual/2026/predictions.csv"
    assert _prior_path(ROOT, "context", 2026) == annual
    assert _prior_path(ROOT, "context", 2026, "1.4") == annual
    assert _prior_path(ROOT, "context", 2026, "1.3").is_file()
    assert _prior_path(ROOT, "context", 2026, "1.2").is_file()
    assert snapshot_id(2026, "preseason", "context", prior_model_version="1.4") == (
        "2026-preseason-context-v1.4"
    )


def _write(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_pac12_flex_week_rematches_are_distinct_cutoff_local_evidence(
    tmp_path: Path,
) -> None:
    fixture = ROOT / "tests/fixtures/cfbd_2026_pac12_flex_week.csv"
    with fixture.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    originals = [row for row in rows if row["week"] != "13"]
    rematches = [row for row in rows if row["week"] == "13"]
    path = tmp_path / "data/processed/cfbd/games.csv"
    fields = list(rows[0])
    _write(path, fields, rows)
    before_cutoff = datetime(2026, 11, 28, 23, 45, tzinfo=UTC)

    games, _, _, _, exclusions = filter_games_with_audit(
        tmp_path, 2026, before_cutoff, "weekly", source_retrieved_at=before_cutoff
    )
    assert Counter(game.game_id for game in games) == Counter(
        row["id"] for row in originals
    )
    assert not exclusions

    # Simulate a later CFBD response carrying eligible finals for all four games.
    finals = [
        {**row, "completed": "True", "homePoints": "24", "awayPoints": "21"}
        for row in rematches
    ]
    _write(path, fields, originals + finals + [finals[0]])
    after_cutoff = datetime(2026, 11, 29, 10, tzinfo=UTC)
    games, included, _, _, exclusions = filter_games_with_audit(
        tmp_path, 2026, before_cutoff, "weekly", source_retrieved_at=after_cutoff
    )
    assert not games and not included and not exclusions

    games, included, _, _, exclusions = filter_games_with_audit(
        tmp_path, 2026, after_cutoff, "weekly", source_retrieved_at=after_cutoff
    )
    assert len(games) == len(included) == 8
    assert Counter(
        (game.game_id, game.home_points, game.away_points) for game in games
    ) == Counter(
        (row["id"], int(row["homePoints"]), int(row["awayPoints"]))
        for row in originals + finals
    )
    assert not exclusions


def _root(tmp_path: Path) -> Path:
    fields = ["season", "subdivision", "team_id", "team_name", "pmf"]
    rows = [
        {
            "season": "2026",
            "subdivision": "fbs",
            "team_id": "1",
            "team_name": "One",
            "pmf": "[0.7,0.3]",
        },
        {
            "season": "2026",
            "subdivision": "fbs",
            "team_id": "2",
            "team_name": "Two",
            "pmf": "[0.3,0.7]",
        },
        {
            "season": "2026",
            "subdivision": "fcs",
            "team_id": "3",
            "team_name": "Three",
            "pmf": "[0.5,0.5]",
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
                fields,
                rows,
            )
    game_fields = [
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
        game_fields,
        [
            {
                "id": "early",
                "season": "2026",
                "week": "1",
                "seasonType": "regular",
                "startDate": "2026-08-29T00:00:00Z",
                "startTimeTBD": "False",
                "completed": "True",
                "neutralSite": "False",
                "conferenceGame": "True",
                "homeId": "1",
                "homeTeam": "One",
                "homeClassification": "fbs",
                "homeConference": "",
                "homePoints": "20",
                "awayId": "3",
                "awayTeam": "Three",
                "awayClassification": "fcs",
                "awayConference": "",
                "awayPoints": "10",
            },
            {
                "id": "lower",
                "season": "2026",
                "week": "1",
                "seasonType": "regular",
                "startDate": "2026-08-28T00:00:00Z",
                "startTimeTBD": "False",
                "completed": "True",
                "neutralSite": "False",
                "conferenceGame": "False",
                "homeId": "1",
                "homeTeam": "One",
                "homeClassification": "fbs",
                "homeConference": "",
                "homePoints": "20",
                "awayId": "4",
                "awayTeam": "Four",
                "awayClassification": "ii",
                "awayConference": "",
                "awayPoints": "10",
            },
            {
                "id": "later",
                "season": "2026",
                "week": "2",
                "seasonType": "regular",
                "startDate": "2026-09-10T00:00:00Z",
                "startTimeTBD": "False",
                "completed": "True",
                "neutralSite": "False",
                "conferenceGame": "True",
                "homeId": "1",
                "homeTeam": "One",
                "homeClassification": "fbs",
                "homeConference": "",
                "homePoints": "20",
                "awayId": "2",
                "awayTeam": "Two",
                "awayClassification": "fbs",
                "awayConference": "",
                "awayPoints": "10",
            },
        ],
    )
    return tmp_path


def _write_current_provenance(
    root: Path, fbs_retrieved_at: datetime, fcs_retrieved_at: datetime | None = None
) -> None:
    directory = root / "data/raw/cfbd/games"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "2026.json").write_text("[]", encoding="utf-8")
    (directory / "2026-fcs.json").write_text(
        '[{"homeId": "3", "homeClassification": "fcs"}]', encoding="utf-8"
    )
    fcs_retrieved_at = (
        fbs_retrieved_at if fcs_retrieved_at is None else fcs_retrieved_at
    )
    for name, retrieved_at in (
        ("2026.json", fbs_retrieved_at),
        ("2026-fcs.json", fcs_retrieved_at),
    ):
        (directory / f"{name}.provenance.json").write_text(
            json.dumps(
                {
                    "content_sha256": f"hash-{name}",
                    "retrieved_at": retrieved_at.isoformat(),
                    "source_kind": "cfbd_api",
                }
            ),
            encoding="utf-8",
        )


def _add_campbell_prior_rows(root: Path) -> None:
    for path in root.glob("data/processed/preseason/**/annual/2026/predictions.csv"):
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fields = list(reader.fieldnames or [])
            rows = list(reader)
        for team_id, name in (("2097", "Campbell"), ("2717", "Western Carolina")):
            if not any(row["team_id"] == team_id for row in rows):
                rows.append(
                    {
                        "season": "2026",
                        "subdivision": "fcs",
                        "team_id": team_id,
                        "team_name": name,
                        "pmf": "[0.5,0.5]",
                    }
                )
        _write(path, fields, rows)


def _campbell_game(
    game_id: str,
    *,
    start: str,
    home_points: str,
    away_points: str,
) -> dict[str, str]:
    return {
        "id": game_id,
        "season": "2026",
        "week": "1",
        "seasonType": "regular",
        "startDate": start,
        "startTimeTBD": "False",
        "completed": "True",
        "status": "",
        "gameStatus": "",
        "neutralSite": "False",
        "conferenceGame": "False",
        "homeId": "2097",
        "homeTeam": "Campbell",
        "homeClassification": "fcs",
        "homeConference": "Coastal Athletic",
        "homePoints": home_points,
        "awayId": "2717",
        "awayTeam": "Western Carolina",
        "awayClassification": "fcs",
        "awayConference": "Southern",
        "awayPoints": away_points,
    }


def _write_campbell_games(root: Path, *, include_result: bool) -> None:
    path = root / "data/processed/cfbd/games.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    for field in ("status", "gameStatus"):
        if field not in fields:
            fields.append(field)
    rows.extend(
        [
            _campbell_game(
                "401866625",
                start="2026-09-05T19:30:00Z",
                home_points="0",
                away_points="0",
            )
        ]
    )
    if include_result:
        rows.append(
            _campbell_game(
                "401917058",
                start="2026-09-06T15:00:00Z",
                home_points="28",
                away_points="19",
            )
        )
    _write(path, fields, rows)


def test_campbell_evidence_is_cutoff_local_across_context_history_and_performance(
    tmp_path: Path,
) -> None:
    root = _root(tmp_path)
    _add_campbell_prior_rows(root)
    _write_campbell_games(root, include_result=False)
    before_result_cutoff = datetime(2026, 9, 6, 23, 59, tzinfo=UTC)
    _write_current_provenance(root, datetime(2026, 9, 6, 20, tzinfo=UTC))

    before_result = build_snapshot(
        season=2026,
        cutoff=before_result_cutoff,
        prior_family="context",
        snapshot_type="weekly",
        root=root,
        output_root=root / "snapshots-before-result",
        likelihood=LikelihoodV1(np.zeros(34), 1.0, 15.0),
    )
    assert before_result.metadata["included_game_ids"] == ["early"]
    assert "401866625" not in before_result.metadata["included_game_ids"]
    assert before_result.metadata["game_evidence_exclusions"] == [
        {
            "game_id": "401866625",
            "reason": "suspicious_completed_zero_zero_score",
            "replacement_game_ids": [],
            "investigation_required": True,
        }
    ]

    # A later CFBD response containing the actual score cannot be used to
    # revise a snapshot whose evidence cutoff predates that response.
    _write_campbell_games(root, include_result=True)
    result_available_at = datetime(2026, 9, 7, 13, 30, tzinfo=UTC)
    _write_current_provenance(root, result_available_at)
    unavailable_result = build_snapshot(
        season=2026,
        cutoff=before_result_cutoff,
        prior_family="context",
        snapshot_type="weekly",
        root=root,
        output_root=root / "snapshots-result-unavailable",
        likelihood=LikelihoodV1(np.zeros(34), 1.0, 15.0),
    )
    assert unavailable_result.metadata["included_game_ids"] == []
    assert "401917058" not in unavailable_result.metadata["included_game_ids"]

    after_result_cutoff = datetime(2026, 9, 7, 14, tzinfo=UTC)
    common = {
        "season": 2026,
        "cutoff": after_result_cutoff,
        "snapshot_type": "weekly",
        "root": root,
        "output_root": root / "snapshots-after-result",
        "likelihood": LikelihoodV1(np.zeros(34), 1.0, 15.0),
    }
    context = build_snapshot(prior_family="context", **common)
    history = build_snapshot(prior_family="history", **common)
    for snapshot in (context, history):
        game_ids = snapshot.metadata["included_game_ids"]
        assert game_ids.count("401917058") == 1
        assert "401866625" not in game_ids
        assert snapshot.metadata["game_evidence_exclusions"][0][
            "replacement_game_ids"
        ] == ["401917058"]

    performance = build_performance_snapshot(context, root=root)
    quality_of_record = build_quality_of_record_snapshot(context, root=root)
    for snapshot in (performance, quality_of_record):
        assert snapshot.metadata["included_game_ids"].count("401917058") == 1
        assert "401866625" not in snapshot.metadata["included_game_ids"]
        assert (
            snapshot.metadata["game_evidence_exclusions"]
            == context.metadata["game_evidence_exclusions"]
        )


def test_preseason_snapshot_is_prior_only_and_complete(tmp_path: Path) -> None:
    root = _root(tmp_path)
    snapshot = build_snapshot(
        season=2026,
        cutoff=None,
        prior_family="context",
        snapshot_type="preseason",
        root=root,
    )
    metadata = json.loads((snapshot.directory / "metadata.json").read_text())
    assert metadata["included_game_count"] == 0
    assert "canonical_public_model" not in metadata
    assert metadata["prior_family"] == "context"
    assert metadata["source_mode"] == "preseason_prior_only"
    assert metadata["source_retrieved_at"] is None
    assert metadata["source_retrieval_times"] == {}
    assert metadata["prior_artifact_sha256"]
    assert {path.name for path in snapshot.directory.iterdir()} >= {
        "metadata.json",
        "rankings.json",
        "rankings.csv",
        "posterior_pmfs.csv",
        "included_games.csv",
        "diagnostics.json",
    }
    assert len(json.loads((snapshot.directory / "rankings.json").read_text())) == 3


def test_missing_active_context_does_not_fall_back_to_legacy_prior(
    tmp_path: Path,
) -> None:
    root = _root(tmp_path)
    active_prior = (
        root / "data/processed/preseason/context_v1_4/annual/2026/predictions.csv"
    )
    legacy_prior = root / "data/processed/preseason/context/annual/2026/predictions.csv"
    active_prior.unlink()
    assert legacy_prior.exists()

    with pytest.raises(FileNotFoundError, match="context_v1_4"):
        build_snapshot(
            season=2026,
            cutoff=None,
            prior_family="context",
            snapshot_type="preseason",
            root=root,
        )


def test_cutoff_and_lower_division_policy_are_explicit(tmp_path: Path) -> None:
    root = _root(tmp_path)
    # A date cutoff includes the complete UTC calendar day.
    snapshot = build_snapshot(
        season=2026,
        cutoff=date(2026, 8, 29),
        prior_family="history",
        snapshot_type="weekly",
        root=root,
        likelihood=LikelihoodV1(np.zeros(34), 1.0, 15.0),
    )
    assert snapshot.metadata["included_game_count"] == 1
    assert snapshot.metadata["excluded_lower_division_games"] == 1
    assert snapshot.metadata["source_mode"] == "historical_frozen"
    assert (
        snapshot.metadata["requested_cutoff"] == snapshot.metadata["effective_cutoff"]
    )
    assert snapshot.metadata["source_retrieval_times"] == {}


def test_prior_families_have_equivalent_neutral_snapshot_schema(tmp_path: Path) -> None:
    root = _root(tmp_path)
    context = build_snapshot(
        season=2026,
        cutoff=None,
        prior_family="context",
        snapshot_type="preseason",
        root=root,
    )
    history = build_snapshot(
        season=2026,
        cutoff=None,
        prior_family="history",
        snapshot_type="preseason",
        root=root,
    )
    assert context.metadata.keys() == history.metadata.keys()
    assert context.metadata["prior_family"] == "context"
    assert history.metadata["prior_family"] == "history"
    assert "canonical_public_model" not in context.metadata


def test_live_snapshot_clamps_stale_cache_to_explicit_effective_cutoff(
    tmp_path: Path,
) -> None:
    root = _root(tmp_path)
    retrieved_at = datetime(2026, 8, 30, 12, tzinfo=UTC)
    _write_current_provenance(root, retrieved_at)
    snapshot = build_snapshot(
        season=2026,
        cutoff=datetime(2026, 9, 11, 23, 59, tzinfo=UTC),
        prior_family="context",
        snapshot_type="live",
        root=root,
        likelihood=LikelihoodV1(np.zeros(34), 1.0, 15.0),
    )
    metadata = snapshot.metadata
    assert metadata["source_mode"] == "current_cached_cfbd"
    assert metadata["requested_cutoff"] == "2026-09-11T23:59:00+00:00"
    assert metadata["source_retrieved_at"] == "2026-08-30T12:00:00+00:00"
    assert metadata["source_retrieval_times"] == {
        "fbs": "2026-08-30T12:00:00+00:00",
        "fcs": "2026-08-30T12:00:00+00:00",
    }
    assert metadata["effective_cutoff"] == metadata["source_retrieved_at"]
    assert metadata["effective_cutoff"] < metadata["requested_cutoff"]
    assert metadata["source_response_hashes"] == {
        "2026-fcs.json.provenance.json": "hash-2026-fcs.json",
        "2026.json.provenance.json": "hash-2026.json",
    }
    assert metadata["included_game_ids"] == ["early"]


@pytest.mark.parametrize(
    ("fbs_time", "fcs_time", "expected"),
    [
        (
            datetime(2026, 8, 30, 12, tzinfo=UTC),
            datetime(2026, 8, 30, 12, 8, tzinfo=UTC),
            datetime(2026, 8, 30, 12, 8, tzinfo=UTC),
        ),
        (
            datetime(2026, 8, 30, 12, 8, tzinfo=UTC),
            datetime(2026, 8, 30, 12, tzinfo=UTC),
            datetime(2026, 8, 30, 12, 8, tzinfo=UTC),
        ),
    ],
)
def test_combined_current_source_boundary_is_latest_required_response(
    tmp_path: Path, fbs_time: datetime, fcs_time: datetime, expected: datetime
) -> None:
    root = _root(tmp_path)
    _write_current_provenance(root, fbs_time, fcs_time)
    provenance = corpus_provenance(root, 2026)
    assert provenance.source_retrieved_at == expected
    assert provenance.source_retrieval_times == {"fbs": fbs_time, "fcs": fcs_time}
    snapshot = build_snapshot(
        season=2026,
        cutoff=datetime(2026, 9, 11, 23, 59, tzinfo=UTC),
        prior_family="context",
        snapshot_type="weekly",
        root=root,
        likelihood=LikelihoodV1(np.zeros(34), 1.0, 15.0),
    )
    assert snapshot.metadata["effective_cutoff"] == expected.isoformat()
    assert snapshot.metadata["effective_cutoff"] >= fbs_time.isoformat()
    assert snapshot.metadata["effective_cutoff"] >= fcs_time.isoformat()
    assert snapshot.metadata["effective_cutoff"] < snapshot.metadata["requested_cutoff"]


def test_cutoff_between_source_retrievals_cannot_use_later_response(
    tmp_path: Path,
) -> None:
    root = _root(tmp_path)
    fbs_time = datetime(2026, 8, 30, 12, tzinfo=UTC)
    fcs_time = datetime(2026, 8, 30, 12, 8, tzinfo=UTC)
    cutoff = datetime(2026, 8, 30, 12, 4, tzinfo=UTC)
    _write_current_provenance(root, fbs_time, fcs_time)
    provenance = corpus_provenance(root, 2026)
    assert provenance.source_retrieved_at == fcs_time
    corpus = root / "data/processed/cfbd/games.csv"
    with corpus.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        original_rows = list(reader)
    fcs_only = dict(original_rows[0])
    fcs_only.update(
        id="fcs-only",
        homeId="3",
        awayId="4",
        homeClassification="fcs",
        awayClassification="fcs",
    )
    _write(corpus, fields, [*original_rows, fcs_only])
    games, rows, _, _ = filter_games(
        root,
        2026,
        cutoff,
        "weekly",
        source_retrieved_at=provenance.source_retrieved_at,
    )
    assert games == []
    assert rows == []
    _write(corpus, fields, original_rows)
    snapshot = build_snapshot(
        season=2026,
        cutoff=cutoff,
        prior_family="context",
        snapshot_type="weekly",
        root=root,
        likelihood=LikelihoodV1(np.zeros(34), 1.0, 15.0),
    )
    assert snapshot.metadata["effective_cutoff"] == cutoff.isoformat()
    assert snapshot.metadata["included_game_ids"] == []


def test_partial_current_source_provenance_cannot_look_frozen(tmp_path: Path) -> None:
    root = _root(tmp_path)
    _write_current_provenance(root, datetime(2026, 8, 30, 12, tzinfo=UTC))
    (root / "data/raw/cfbd/games/2026-fcs.json.provenance.json").unlink()
    with pytest.raises(ValueError, match="both retrieval manifests"):
        corpus_provenance(root, 2026)


def test_identical_eligible_inputs_produce_identical_ranking_rows(
    tmp_path: Path,
) -> None:
    root = _root(tmp_path)
    retrieved_at = datetime(2026, 8, 30, 12, tzinfo=UTC)
    _write_current_provenance(root, retrieved_at)
    common = {
        "season": 2026,
        "cutoff": datetime(2026, 9, 11, 23, 59, tzinfo=UTC),
        "prior_family": "history",
        "snapshot_type": "live",
        "root": root,
        "likelihood": LikelihoodV1(np.zeros(34), 1.0, 15.0),
    }
    first = build_snapshot(**common, output_root=tmp_path / "one")
    second = build_snapshot(**common, output_root=tmp_path / "two")
    assert (first.directory / "rankings.json").read_bytes() == (
        second.directory / "rankings.json"
    ).read_bytes()


@pytest.mark.parametrize("replay_version", ["1.3", "1.4"])
def test_context_replay_uses_frozen_included_games_after_schedule_mutation(
    tmp_path: Path,
    replay_version: str,
) -> None:
    root = _root(tmp_path)
    _write_current_provenance(root, datetime(2026, 8, 30, 12, tzinfo=UTC))
    likelihood_path = root / "data/processed/posterior/historical_likelihood_v1.json"
    likelihood_path.parent.mkdir(parents=True)
    shutil.copyfile(
        ROOT / "data/processed/posterior/historical_likelihood_v1.json", likelihood_path
    )
    target_prior = (
        root
        / f"data/processed/preseason/context_v{replay_version.replace('.', '_')}/annual/2026/predictions.csv"
    )
    target_prior.write_text(target_prior.read_text().replace("[0.7,0.3]", "[0.6,0.4]"))
    cutoff = datetime(2026, 9, 11, 23, 59, tzinfo=UTC)
    source = build_snapshot(
        season=2026,
        cutoff=cutoff,
        prior_family="context",
        prior_model_version="1.2",
        snapshot_type="weekly",
        root=root,
        output_root=tmp_path / "source-output",
    )
    source_rows = (source.directory / "included_games.csv").read_bytes()
    source_metadata_path = source.directory / "metadata.json"
    source_metadata = json.loads(source_metadata_path.read_text())
    source_metadata["snapshot_id"] = source_metadata["snapshot_id"].removesuffix(
        "-v1.2"
    )
    source_metadata["source_retrieval_times"]["fcs"] = "2026-08-30T12:00:01+00:00"
    source_metadata["combined_source_available_at"] = "2026-08-30T12:00:01+00:00"
    source_metadata["source_retrieved_at_contract"] = "legacy_first_response"
    source_metadata_path.write_text(json.dumps(source_metadata))
    games_path = root / "data/processed/cfbd/games.csv"
    games = []
    with games_path.open(newline="", encoding="utf-8") as handle:
        games = list(csv.DictReader(handle))
    games[-1]["homePoints"] = "99"
    _write(games_path, list(games[0]), games)

    replay = build_snapshot(
        season=2026,
        cutoff=cutoff,
        prior_family="context",
        prior_model_version=replay_version,
        snapshot_type="weekly",
        root=root,
        output_root=tmp_path / "replay-output",
        evidence_snapshot=source.directory,
        canonical_lineage_replay=replay_version == "1.4",
    )

    assert (replay.directory / "included_games.csv").read_bytes() == source_rows
    if replay_version == "1.4":
        assert (
            replay.metadata["lineage_migration"] == "context_1_4_production_promotion"
        )
    else:
        assert replay.metadata["backfill"] is True
    assert (
        replay.metadata["source_evidence_snapshot_id"] == source_metadata["snapshot_id"]
    )
    assert (
        replay.metadata["game_corpus_sha256"] == source.metadata["game_corpus_sha256"]
    )
    assert replay.metadata["source_retrieved_at_contract"] == "legacy_first_response"
    assert (
        replay.metadata["combined_source_available_at"] == "2026-08-30T12:00:01+00:00"
    )
    if replay_version == "1.3":
        validate_context_backfill(source.directory, replay.directory)
    _validate_metadata(replay.metadata, replay.directory)
    team_seasons = json.loads(
        (replay.directory / "team_seasons.json").read_text(encoding="utf-8")
    )
    assert team_seasons["schedule_source"]["kind"] == "frozen_included_games"


def test_historical_evidence_correction_replay_preserves_frozen_prior(
    tmp_path: Path,
) -> None:
    root = _root(tmp_path)
    _write_current_provenance(root, datetime(2026, 8, 30, 12, tzinfo=UTC))
    likelihood_path = root / "data/processed/posterior/historical_likelihood_v1.json"
    likelihood_path.parent.mkdir(parents=True)
    shutil.copyfile(
        ROOT / "data/processed/posterior/historical_likelihood_v1.json",
        likelihood_path,
    )
    cutoff = datetime(2026, 9, 11, 23, 59, tzinfo=UTC)
    source = build_snapshot(
        season=2026,
        cutoff=cutoff,
        prior_family="context",
        prior_model_version="1.2",
        snapshot_type="weekly",
        root=root,
        output_root=tmp_path / "source-output",
    )

    common = {
        "season": 2026,
        "cutoff": cutoff,
        "prior_family": "context",
        "prior_model_version": "1.2",
        "snapshot_type": "weekly",
        "root": root,
        "evidence_snapshot": source.directory,
    }
    with pytest.raises(ValueError, match="must change the prior model version"):
        build_snapshot(**common, output_root=tmp_path / "unmarked-output")

    correction = {
        "issue": "238",
        "source_snapshot_id": source.snapshot_id,
        "excluded_games": [{"game_id": "401866625"}],
    }
    metadata_path = source.directory / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["historical_evidence_correction"] = correction
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    replay = build_snapshot(
        **common,
        output_root=tmp_path / "corrected-output",
        lineage_suffix="issue-238",
        evidence_correction_replay=True,
    )

    assert replay.metadata["prior_model_version"] == "1.2"
    assert replay.metadata["lineage_migration"] == "historical_evidence_correction"
    assert replay.metadata["historical_evidence_correction"] == correction


def test_posterior_docs_name_the_80_percent_interval() -> None:
    text = Path("docs/posterior_v1.md").read_text(encoding="utf-8")
    assert "80% interval coverage" in text
    assert "90%" not in text


def test_frozen_schedule_round_trips_scored_out_of_scope_game(tmp_path: Path) -> None:
    path = tmp_path / "weekly.json"
    path.write_text(
        json.dumps(
            {
                "artifact_kind": "weekly_games",
                "snapshot_id": "frozen",
                "included_game_ids": [],
                "weeks": [
                    {
                        "games": [
                            {
                                "game_id": "unmodeled",
                                "week": 1,
                                "date": "2026-09-01T18:00:00+00:00",
                                "state": "out_of_scope",
                                "score": {"home": 31, "away": 7},
                                "home_team": {
                                    "team_id": "1",
                                    "team_name": "One",
                                    "subdivision": "fbs",
                                },
                                "away_team": {
                                    "team_id": "3",
                                    "team_name": "Three",
                                    "subdivision": "fcs",
                                },
                            }
                        ]
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    rows = historical_schedule_rows_from_site_artifact(
        path,
        season=2026,
        expected_snapshot_id="frozen",
        expected_included_game_ids=[],
    )
    assert rows[0]["completed"] == "True"
    assert (rows[0]["homePoints"], rows[0]["awayPoints"]) == ("31", "7")


def test_frozen_scored_unmodeled_result_survives_snapshot_publication_and_api(
    tmp_path: Path,
) -> None:
    root = _root(tmp_path)
    _write_current_provenance(root, datetime(2026, 8, 29, 12, tzinfo=UTC))
    schedule_path = root / "data/processed/cfbd/games.csv"
    with schedule_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        schedule_rows = list(reader)
    for row in schedule_rows:
        for side in ("home", "away"):
            if row[f"{side}Classification"] == "fbs":
                row[f"{side}Conference"] = "Test Conference"
    _write(schedule_path, fields, schedule_rows)
    likelihood_path = root / "data/processed/posterior/historical_likelihood_v1.json"
    likelihood_path.parent.mkdir(parents=True)
    shutil.copyfile(
        ROOT / "data/processed/posterior/historical_likelihood_v1.json",
        likelihood_path,
    )
    next_prior = (
        root / "data/processed/preseason/context_v1_3/annual/2026/predictions.csv"
    )
    next_prior.write_text(next_prior.read_text().replace("[0.7,0.3]", "[0.6,0.4]"))
    cutoff = datetime(2026, 8, 29, 23, 59, tzinfo=UTC)
    source = build_snapshot(
        season=2026,
        cutoff=cutoff,
        prior_family="context",
        prior_model_version="1.2",
        snapshot_type="weekly",
        root=root,
    )
    source_metadata_path = source.directory / "metadata.json"
    source_metadata = json.loads(source_metadata_path.read_text())
    source_snapshot_id = source_metadata["snapshot_id"].removesuffix("-v1.2")
    source_metadata["snapshot_id"] = source_snapshot_id
    source_metadata_path.write_text(json.dumps(source_metadata))
    frozen_path = root / "frozen-weekly.json"
    frozen_path.write_text(
        json.dumps(
            {
                "artifact_kind": "weekly_games",
                "snapshot_id": source_snapshot_id,
                "included_game_ids": ["early"],
                "weeks": [
                    {
                        "games": [
                            {
                                "game_id": game_id,
                                "week": 1,
                                "date": date_value,
                                "state": state,
                                "score": {"home": 20, "away": 10},
                                "home_team": {
                                    "team_id": "1",
                                    "team_name": "One",
                                    "subdivision": "fbs",
                                },
                                "away_team": {
                                    "team_id": opponent_id,
                                    "team_name": opponent_name,
                                    "subdivision": subdivision,
                                },
                            }
                            for game_id, date_value, state, opponent_id, opponent_name, subdivision in (
                                (
                                    "early",
                                    "2026-08-29T00:00:00+00:00",
                                    "completed",
                                    "3",
                                    "Three",
                                    "fcs",
                                ),
                                (
                                    "lower",
                                    "2026-08-28T00:00:00+00:00",
                                    "out_of_scope",
                                    "4",
                                    "Four",
                                    "ii",
                                ),
                            )
                        ]
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    rows = historical_schedule_rows_from_site_artifact(
        frozen_path,
        season=2026,
        expected_snapshot_id=source_snapshot_id,
        expected_included_game_ids=["early"],
    )
    assert next(row for row in rows if row["id"] == "lower")["completed"] == "True"
    forged_path = root / "forged-weekly.json"
    forged = json.loads(frozen_path.read_text(encoding="utf-8"))
    forged["snapshot_id"] = "another-snapshot"
    forged_path.write_text(json.dumps(forged), encoding="utf-8")
    with pytest.raises(ValueError, match="snapshot ID does not match frozen evidence"):
        build_snapshot(
            season=2026,
            cutoff=cutoff,
            prior_family="context",
            prior_model_version="1.3",
            snapshot_type="weekly",
            root=root,
            evidence_snapshot=source.directory,
            presentation_schedule_path=forged_path,
        )
    replay_path, parity = build_context_backfill(
        source_context_1_2=source.directory,
        root=root,
        presentation_schedule_path=frozen_path,
    )
    assert parity["parity_validation"] == "passed"
    team_seasons = json.loads((replay_path / "team_seasons.json").read_text())
    lower = next(
        game
        for game in team_seasons["teams"]["1"]["games"]
        if game["game_id"] == "lower"
    )
    assert lower["game_state"] == "out_of_scope"
    assert lower["score"] == {"team": 20, "opponent": 10}
    assert (
        team_seasons["schedule_source"]["sha256"] != team_seasons["game_corpus_sha256"]
    )
    assert (
        team_seasons["schedule_source"]["sha256"]
        == hashlib.sha256(frozen_path.read_bytes()).hexdigest()
    )

    config = root / "publish.json"
    config.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "publication_slots": [{"id": "week-1", "status": "official"}],
                "snapshots": [
                    {
                        "source": str(replay_path.relative_to(root)),
                        "display_label": "Week 1",
                        "publication_slot": "week-1",
                    }
                ],
            }
        )
    )
    manifest = build_site_data(
        root=root, config_path=config, output_directory=root / "site-data"
    )
    published_path = (
        root
        / "site-data"
        / manifest["snapshots"][0]["team_seasons_path"].removeprefix("data/")
    )
    published = json.loads(published_path.read_text(encoding="utf-8"))
    published_lower = next(
        game for game in published["teams"]["1"]["games"] if game["game_id"] == "lower"
    )
    assert published_lower["score"] == {"team": 20, "opponent": 10}
    _, publications = load_publication_artifacts(root / "site-data")
    assert publications

    team_seasons["schedule_source"] = {
        **team_seasons["schedule_source"],
        "sha256": "0" * 64,
    }
    (replay_path / "team_seasons.json").write_text(
        json.dumps(team_seasons), encoding="utf-8"
    )
    with pytest.raises(
        SiteDataValidationError,
        match="frozen presentation schedule provenance mismatch",
    ):
        build_site_data(
            root=root, config_path=config, output_directory=root / "forged-site-data"
        )


def test_forced_one_game_backfill_is_byte_identical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(tmp_path)
    _write_current_provenance(root, datetime(2026, 8, 29, 12, tzinfo=UTC))
    likelihood_path = root / "data/processed/posterior/historical_likelihood_v1.json"
    likelihood_path.parent.mkdir(parents=True)
    shutil.copyfile(
        ROOT / "data/processed/posterior/historical_likelihood_v1.json", likelihood_path
    )
    snapshot = build_snapshot(
        season=2026,
        cutoff=datetime(2026, 8, 29, 23, 59, tzinfo=UTC),
        prior_family="context",
        snapshot_type="weekly",
        root=root,
    )
    backfill = runpy.run_path(
        str(ROOT / "scripts/backfill_retrospective_game_expectations.py")
    )["backfill"]
    monkeypatch.setitem(backfill.__globals__, "ROOT", root)
    backfill(snapshot.directory)
    first = (snapshot.directory / "team_seasons.json").read_bytes()
    assert len(json.loads(first)["retrospective_game_expectations"]["games"]) == 1
    backfill(snapshot.directory)
    assert (snapshot.directory / "team_seasons.json").read_bytes() == first


def test_legacy_frozen_provenance_infers_missing_contract(tmp_path: Path) -> None:
    provenance = _frozen_provenance(
        {
            "source_retrieved_at": "2026-09-01T12:00:00+00:00",
            "source_retrieval_times": {
                "fbs": "2026-09-01T12:00:00+00:00",
                "fcs": "2026-09-01T12:00:01+00:00",
            },
        },
        tmp_path,
    )
    assert provenance.source_retrieved_at_contract == "legacy_first_response"


def test_snapshot_ids_are_stable_and_human_readable() -> None:
    assert snapshot_id(2026, "preseason", "context") == "2026-preseason-context"
    assert (
        snapshot_id(2026, "weekly", "history", date(2026, 9, 1))
        == "2026-weekly-2026-09-01-history"
    )
