from __future__ import annotations

import csv
import hashlib
import json
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from gippyrank import site_data
from gippyrank.methodology import (
    HISTORICAL_LIKELIHOOD_SHA256,
    PRODUCTION_MODEL_VERSIONS,
    PRODUCTION_SCHEMA_VERSIONS,
    production_methodology_metadata,
)
from gippyrank.site_data import (
    SiteDataValidationError,
    build_fbs_conference_map,
    build_site_data,
)
from gippyrank.team_logos import logo_url, missing_team_logos, team_logo_handle

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "site/publish_config.json"
TEAM_HANDLE_MAPPING = ROOT / "data/reference/redditcfb_team_handles.csv"
SCHEDULE_FIELDS = [
    "season",
    "homeId",
    "homeClassification",
    "homeConference",
    "awayId",
    "awayClassification",
    "awayConference",
]
SYNTHETIC_PRESEASON_SNAPSHOT_ID = "2032-preseason-context"
SYNTHETIC_WEEK_1_SNAPSHOT_ID = "2032-week-1-context"
SYNTHETIC_INTERIM_SNAPSHOT_ID = "2032-interim-context"
SYNTHETIC_WEEK_2_SNAPSHOT_ID = "2032-week-2-context"


@pytest.fixture(scope="session")
def production_site_data(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, dict[str, object]]:
    output = tmp_path_factory.mktemp("production-site-data")
    manifest = build_site_data(
        root=ROOT,
        config_path=CONFIG,
        output_directory=output,
        publication_export_directory=output.with_name(f"{output.name}-api"),
    )
    return output, manifest


@pytest.fixture(scope="session")
def pinned_interim_site_data(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, dict[str, object]]:
    output = tmp_path_factory.mktemp("pinned-interim-site-data")
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    pinned_slots = {"2026-sep-05", "2026-09-26"}
    for slot in config["publication_slots"]:
        if slot["id"] in pinned_slots:
            slot["pinned"] = True
    config_path = output / "publish-config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    manifest = build_site_data(
        root=ROOT,
        config_path=config_path,
        output_directory=output / "site-data",
    )
    return output / "site-data", manifest


def _hash_tree(directory: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            digest.update(path.relative_to(directory).as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _config_for(source: Path, tmp_path: Path, *, slot: str = "test") -> Path:
    config = tmp_path / "publish.json"
    config.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "publication_slots": [{"id": slot, "status": "official"}],
                "snapshots": [
                    {
                        "source": str(source.relative_to(tmp_path)),
                        "display_label": "Test",
                        "publication_slot": slot,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return config


def _copied_snapshot(tmp_path: Path, relative_source: str | None = None) -> Path:
    source = ROOT / (
        relative_source
        or "data/processed/snapshots/2026/2026-preseason-context/predictive/context"
    )
    destination = tmp_path / "snapshot"
    shutil.copytree(source, destination)
    schedule = tmp_path / "data/processed/cfbd/games.csv"
    schedule.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "data/processed/cfbd/games.csv", schedule)
    return destination


def _schedule_row(
    season: int,
    home_id: str,
    home_classification: str,
    home_conference: str,
    away_id: str,
    away_classification: str,
    away_conference: str,
) -> dict[str, str]:
    return {
        "season": str(season),
        "homeId": home_id,
        "homeClassification": home_classification,
        "homeConference": home_conference,
        "awayId": away_id,
        "awayClassification": away_classification,
        "awayConference": away_conference,
    }


def _write_schedule(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCHEDULE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _pmf_rows(source: Path) -> tuple[Path, list[str], list[dict[str, str]]]:
    path = source / "posterior_pmfs.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
        fields = list(rows[0])
    return path, fields, rows


def _write_pmf_rows(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_synthetic_context_snapshot(
    root: Path,
    *,
    snapshot_id: str,
    snapshot_type: str,
    cutoff: str | None,
    alpha_pmf: tuple[float, float],
    display_label: str,
    preseason_inputs: dict[str, object] | None = None,
) -> dict[str, object]:
    """Write the smallest validated Context bundle needed by trajectory tests."""
    source = root / "snapshots" / snapshot_id
    source.mkdir(parents=True)
    beta_pmf = (alpha_pmf[1], alpha_pmf[0])
    pmfs = {"alpha": alpha_pmf, "beta": beta_pmf}
    rankings: list[dict[str, str]] = []
    for display_rank, (team_id, _) in enumerate(
        sorted(pmfs.items(), key=lambda item: item[1][0], reverse=True), start=1
    ):
        pmf = pmfs[team_id]
        rankings.append(
            {
                "team_id": team_id,
                "team_name": "Alpha" if team_id == "alpha" else "Beta",
                "subdivision": "fbs",
                "conference": "",
                "expected_rank": str(pmf[0] + 2 * pmf[1]),
                "median_rank": "1" if pmf[0] >= 0.5 else "2",
                "interval_80_low": "1",
                "interval_80_high": "2",
                "top5_probability": "1",
                "top10_probability": "1",
                "top25_probability": "1",
                "display_rank": str(display_rank),
            }
        )
    with (source / "rankings.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rankings[0]))
        writer.writeheader()
        writer.writerows(rankings)
    with (source / "posterior_pmfs.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=["team_id", "rank", "probability"])
        writer.writeheader()
        writer.writerows(
            {
                "team_id": team_id,
                "rank": str(rank),
                "probability": str(probability),
            }
            for team_id, pmf in pmfs.items()
            for rank, probability in enumerate(pmf, start=1)
        )
    with (source / "included_games.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "homeId",
                "awayId",
                "homePoints",
                "awayPoints",
                "homeClassification",
                "awayClassification",
            ],
        )
        writer.writeheader()

    metadata: dict[str, object] = {
        "schema_version": "1.0",
        "season": 2032,
        "snapshot_id": snapshot_id,
        "snapshot_type": snapshot_type,
        "ranking_family": "predictive",
        "prior_family": "context",
        "prior_model_version": "1.3",
        "prior_lineage": "synthetic_context",
        "model_versions": {
            "context_prior": "1.3",
            "history_prior": "1.1",
            "historical_likelihood": "V1",
        },
        "historical_likelihood_version": "V1",
        "historical_likelihood_sha256": HISTORICAL_LIKELIHOOD_SHA256,
        "rank_count": 2,
        "requested_cutoff": cutoff,
        "effective_cutoff": cutoff,
        "generation_timestamp": "2032-08-01T00:00:00+00:00",
        "source_retrieved_at": None,
        "source_retrieval_times": {},
        "source_response_hashes": {},
        "game_corpus_sha256": "0" * 64,
        "source_mode": "historical_frozen",
        "included_game_ids": [],
        "included_game_count": 0,
        "prior_artifact_sha256": "1" * 64,
        "valid": True,
    }
    (source / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    team_seasons: dict[str, object] = {
        "schema_version": "1.0",
        "artifact_kind": "team_season",
        "snapshot_id": snapshot_id,
        "season": 2032,
        "snapshot_type": snapshot_type,
        "anchor_family": "context",
        "source_context_snapshot_id": snapshot_id,
        "requested_cutoff": cutoff,
        "effective_cutoff": cutoff,
        "source_retrieved_at": None,
        "source_retrieval_times": {},
        "source_response_hashes": {},
        "game_corpus_sha256": "0" * 64,
        "source_mode": "historical_frozen",
        "included_game_ids": [],
        "historical_likelihood_version": "V1",
        "rank_count": 2,
        "schedule_source": {
            "kind": "frozen_included_games",
            "path": "fixtures/synthetic-included-games.csv",
            "sha256": "2" * 64,
        },
        "teams": {
            "alpha": {
                "team_id": "alpha",
                "team_name": "Alpha",
                "conference": "Synthetic Conference",
                "games": [],
            },
            "beta": {
                "team_id": "beta",
                "team_name": "Beta",
                "conference": "Synthetic Conference",
                "games": [],
            },
        },
    }
    if preseason_inputs is not None:
        team_seasons["preseason_inputs"] = preseason_inputs
    (source / "team_seasons.json").write_text(
        json.dumps(team_seasons), encoding="utf-8"
    )
    return {
        "source": f"snapshots/{snapshot_id}",
        "display_label": display_label,
        "publication_slot": snapshot_id,
    }


@pytest.fixture
def synthetic_context_site_data(tmp_path: Path) -> tuple[Path, dict[str, object]]:
    """Export official and interim checkpoints for trajectory filtering tests."""
    schedule = tmp_path / "data/processed/cfbd/games.csv"
    schedule.parent.mkdir(parents=True)
    _write_schedule(
        schedule,
        [
            _schedule_row(
                2032,
                "alpha",
                "fbs",
                "Synthetic Conference",
                "beta",
                "fbs",
                "Synthetic Conference",
            )
        ],
    )
    preseason_inputs = {
        "schema_version": "1.0",
        "artifact_kind": "preseason_input_projection",
        "season": 2032,
        "prior_family": "context",
        "prior_model_version": "1.3",
        "prior_lineage": "synthetic_context",
        "provenance": {"source": "synthetic preseason evidence"},
        "teams": {
            "alpha": {
                "recruiting": {
                    "title": "Recruiting",
                    "availability": "observed",
                    "fields": [
                        {
                            "id": "synthetic_recruiting",
                            "label": "Synthetic recruiting evidence",
                            "raw_value": 42.0,
                            "display_value": "42.0",
                            "availability": "observed",
                        }
                    ],
                }
            }
        },
    }
    snapshots = [
        _write_synthetic_context_snapshot(
            tmp_path,
            snapshot_id=SYNTHETIC_PRESEASON_SNAPSHOT_ID,
            snapshot_type="preseason",
            cutoff=None,
            alpha_pmf=(0.7, 0.3),
            display_label="Preseason",
            preseason_inputs=preseason_inputs,
        ),
        _write_synthetic_context_snapshot(
            tmp_path,
            snapshot_id=SYNTHETIC_WEEK_1_SNAPSHOT_ID,
            snapshot_type="weekly",
            cutoff="2032-09-07T00:00:00+00:00",
            alpha_pmf=(0.4, 0.6),
            display_label="Week 1",
        ),
        _write_synthetic_context_snapshot(
            tmp_path,
            snapshot_id=SYNTHETIC_INTERIM_SNAPSHOT_ID,
            snapshot_type="weekly",
            cutoff="2032-09-10T00:00:00+00:00",
            alpha_pmf=(0.5, 0.5),
            display_label="Sep. 10",
        ),
        _write_synthetic_context_snapshot(
            tmp_path,
            snapshot_id=SYNTHETIC_WEEK_2_SNAPSHOT_ID,
            snapshot_type="weekly",
            cutoff="2032-09-14T00:00:00+00:00",
            alpha_pmf=(0.8, 0.2),
            display_label="Week 2",
        ),
    ]
    config = {
        "schema_version": "1.0",
        "publication_slots": [
            {"id": SYNTHETIC_PRESEASON_SNAPSHOT_ID, "status": "official"},
            {"id": SYNTHETIC_WEEK_1_SNAPSHOT_ID, "status": "official"},
            {
                "id": SYNTHETIC_INTERIM_SNAPSHOT_ID,
                "status": "temporary",
                "pinned": True,
            },
            {"id": SYNTHETIC_WEEK_2_SNAPSHOT_ID, "status": "official"},
        ],
        "snapshots": snapshots,
    }
    config_path = tmp_path / "publish.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    output = tmp_path / "site-data"
    return output, build_site_data(
        root=tmp_path,
        config_path=config_path,
        output_directory=output,
    )


def test_publication_slot_status_is_required_and_closed(tmp_path: Path) -> None:
    source = _copied_snapshot(tmp_path)
    config = _config_for(source, tmp_path)
    payload = json.loads(config.read_text(encoding="utf-8"))
    del payload["publication_slots"]
    config.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SiteDataValidationError, match="publication_slots"):
        build_site_data(
            root=tmp_path, config_path=config, output_directory=tmp_path / "data"
        )

    payload["publication_slots"] = [{"id": "test", "status": "unknown"}]
    config.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SiteDataValidationError, match="official or temporary"):
        build_site_data(
            root=tmp_path, config_path=config, output_directory=tmp_path / "data"
        )

    payload["publication_slots"] = [
        {"id": "test", "status": "temporary", "pinned": "yes"}
    ]
    config.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SiteDataValidationError, match="pinned must be a boolean"):
        build_site_data(
            root=tmp_path, config_path=config, output_directory=tmp_path / "data"
        )

    payload["publication_slots"] = [
        {"id": "test", "status": "official", "pinned": True}
    ]
    config.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SiteDataValidationError, match="only temporary"):
        build_site_data(
            root=tmp_path, config_path=config, output_directory=tmp_path / "data"
        )


def test_logo_url_uses_canonical_handle_and_supports_template_override() -> None:
    assert team_logo_handle("194", "Ohio State") == "ohiostate"
    assert logo_url("ohiostate") == "https://cdn.redditcfb.com/60x40/cfb/ohiostate.png"
    assert logo_url("ohiostate", "https://assets.example/{handle}/mark.svg") == (
        "https://assets.example/ohiostate/mark.svg"
    )


def test_logo_mapping_fails_closed_on_unknown_or_renamed_identity() -> None:
    assert team_logo_handle("194", "The Ohio State University") is None
    assert team_logo_handle("not-a-team", "Ohio State") is None
    assert missing_team_logos([("194", "Ohio State"), ("194", "Renamed")]) == [
        ("194", "Renamed")
    ]


def test_exported_team_logos_are_canonical_and_audited(
    production_site_data: tuple[Path, dict[str, object]],
) -> None:
    output, manifest = production_site_data
    assert manifest["team_logos"]["source"] == "RedditCFB"
    assert manifest["team_logos"]["url_template"] == (
        "https://cdn.redditcfb.com/60x40/cfb/{handle}.png"
    )
    assert manifest["team_logos"]["handles"]["194"] == "ohiostate"
    assert manifest["team_logos"]["handles"]["311"] == "maine"
    assert "2277" not in manifest["team_logos"]["handles"]
    audit = manifest["team_logo_audit"]
    assert audit["published_fbs"] == {"mapped": 138, "total": 138}
    assert audit["all_rendered_team_identities"] == {"mapped": 235, "total": 238}
    assert audit["missing"] == [
        {"team_id": "2277", "team_name": "Houston Christian"},
        {"team_id": "2546", "team_name": "Southeast Missouri State"},
        {"team_id": "2837", "team_name": "East Texas A&M"},
    ]
    entry = manifest["snapshots"][0]
    snapshot = json.loads(
        (output / entry["data_path"].removeprefix("data/")).read_text()
    )
    assert "logo_handle" not in snapshot["rankings"][0]
    methodology = json.loads((output / "methodology.json").read_text(encoding="utf-8"))
    assert methodology == production_methodology_metadata()
    assert manifest["methodology_path"] == "data/methodology.json"
    assert manifest["methodology_schema_version"] == methodology["schema_version"]


def test_site_export_publishes_preseason_evidence_and_belief_trajectory(
    synthetic_context_site_data: tuple[Path, dict[str, object]],
) -> None:
    output, manifest = synthetic_context_site_data
    entries = {entry["snapshot_id"]: entry for entry in manifest["snapshots"]}
    preseason_entry = entries[SYNTHETIC_PRESEASON_SNAPSHOT_ID]
    week_1_entry = entries[SYNTHETIC_WEEK_1_SNAPSHOT_ID]
    week_2_entry = entries[SYNTHETIC_WEEK_2_SNAPSHOT_ID]

    assert week_1_entry["preseason_snapshot_id"] == SYNTHETIC_PRESEASON_SNAPSHOT_ID
    assert week_1_entry["preseason_team_seasons_path"] == (
        f"data/team-seasons/{SYNTHETIC_PRESEASON_SNAPSHOT_ID}.json"
    )
    assert week_1_entry["season_trajectory_path"] == (
        f"data/team-trajectories/{SYNTHETIC_WEEK_1_SNAPSHOT_ID}.json"
    )
    preseason = json.loads(
        (
            output / week_1_entry["preseason_team_seasons_path"].removeprefix("data/")
        ).read_text(encoding="utf-8")
    )
    assert preseason_entry["preseason_snapshot_id"] == SYNTHETIC_PRESEASON_SNAPSHOT_ID
    assert (
        preseason["preseason_inputs"]["teams"]["alpha"]["recruiting"]["fields"][0][
            "raw_value"
        ]
        == 42.0
    )
    assert preseason["preseason_inputs"]["provenance"] == {
        "source": "synthetic preseason evidence"
    }

    week_2_trajectory = json.loads(
        (
            output / week_2_entry["season_trajectory_path"].removeprefix("data/")
        ).read_text(encoding="utf-8")
    )
    assert week_2_trajectory["artifact_kind"] == "team_belief_trajectory"
    assert [point["snapshot_id"] for point in week_2_trajectory["points"]] == [
        SYNTHETIC_PRESEASON_SNAPSHOT_ID,
        SYNTHETIC_WEEK_1_SNAPSHOT_ID,
        SYNTHETIC_WEEK_2_SNAPSHOT_ID,
    ]
    alpha_week_2 = week_2_trajectory["points"][-1]["teams"]["alpha"]
    assert alpha_week_2["interval_80_width"] == 2
    assert alpha_week_2["interval_80_width_change"] == 0

    interim_entry = entries[SYNTHETIC_INTERIM_SNAPSHOT_ID]
    interim_trajectory = json.loads(
        (
            output / interim_entry["season_trajectory_path"].removeprefix("data/")
        ).read_text(encoding="utf-8")
    )
    assert [point["snapshot_id"] for point in interim_trajectory["points"]] == [
        SYNTHETIC_PRESEASON_SNAPSHOT_ID,
        SYNTHETIC_WEEK_1_SNAPSHOT_ID,
        SYNTHETIC_INTERIM_SNAPSHOT_ID,
    ]

    exported_week_1 = json.loads(
        (output / week_1_entry["data_path"].removeprefix("data/")).read_text(
            encoding="utf-8"
        )
    )
    assert (
        exported_week_1["season_trajectory_path"]
        == week_1_entry["season_trajectory_path"]
    )
    week_1_trajectory = json.loads(
        (
            output / exported_week_1["season_trajectory_path"].removeprefix("data/")
        ).read_text(encoding="utf-8")
    )
    assert [point["snapshot_id"] for point in week_1_trajectory["points"]] == [
        SYNTHETIC_PRESEASON_SNAPSHOT_ID,
        SYNTHETIC_WEEK_1_SNAPSHOT_ID,
    ]
    assert SYNTHETIC_WEEK_2_SNAPSHOT_ID not in json.dumps(week_1_trajectory)


def test_production_trajectory_artifacts_end_at_their_selected_snapshot(
    production_site_data: tuple[Path, dict[str, object]],
) -> None:
    """Production smoke invariant that stays true as new snapshots are added."""
    output, manifest = production_site_data
    entries = {entry["snapshot_id"]: entry for entry in manifest["snapshots"]}
    for entry in manifest["snapshots"]:
        if entry["ranking_family"] != "predictive":
            continue
        if entry["season_trajectory_path"] is None:
            assert entry["preseason_snapshot_id"] is None
            continue
        trajectory = json.loads(
            (output / entry["season_trajectory_path"].removeprefix("data/")).read_text(
                encoding="utf-8"
            )
        )
        assert trajectory["preseason_snapshot_id"] == entry["preseason_snapshot_id"]
        assert trajectory["points"][-1]["snapshot_id"] == entry["snapshot_id"]
        for point in trajectory["points"][:-1]:
            source = entries[point["snapshot_id"]]
            assert source["snapshot_type"] == "preseason" or (
                source["snapshot_type"] == "weekly"
                and source["publication_status"] == "official"
            )


def test_site_export_includes_publication_export_when_requested(tmp_path: Path) -> None:
    source = _copied_snapshot(tmp_path)
    output = tmp_path / "site-data"
    api_output = tmp_path / "site" / "api"
    manifest = build_site_data(
        root=tmp_path,
        config_path=_config_for(source, tmp_path),
        output_directory=output,
        publication_export_directory=api_output,
    )

    assert manifest["publication_export"]["publications_path"] == "api/publications.json"
    inventory = json.loads((api_output / "publications.json").read_bytes())
    assert inventory["default_publication_slot"] is None
    assert manifest["publication_export"]["publication_count"] == 1


def test_ballot_mapping_identity_mismatch_is_refused(tmp_path: Path) -> None:
    source = _copied_snapshot(tmp_path)
    mapping = tmp_path / "handles.csv"
    shutil.copyfile(TEAM_HANDLE_MAPPING, mapping)
    with mapping.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
        fields = list(rows[0])
    rows[0]["team_name"] = "Wrong team for this ID"
    with mapping.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    config = _config_for(source, tmp_path)
    payload = json.loads(config.read_text(encoding="utf-8"))
    payload["redditcfb_team_handles"] = {
        "path": "handles.csv",
        "source": "test fixture",
    }
    config.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(SiteDataValidationError, match="identity mismatch"):
        build_site_data(
            root=tmp_path, config_path=config, output_directory=tmp_path / "data"
        )


def test_absent_ballot_mapping_does_not_reuse_logo_handles(tmp_path: Path) -> None:
    source = _copied_snapshot(tmp_path)
    manifest = build_site_data(
        root=tmp_path,
        config_path=_config_for(source, tmp_path),
        output_directory=tmp_path / "data",
    )

    assert manifest["redditcfb"]["team_handles"] == {}
    assert manifest["redditcfb"]["mapping_audit"]["mapped_count"] == 0
    assert manifest["redditcfb"]["mapping_audit"]["current_fbs_team_count"] == 138


def test_export_refuses_artifact_version_drift(tmp_path: Path) -> None:
    source = _copied_snapshot(tmp_path)
    metadata_path = source / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["model_versions"]["context_prior"] = "not-production"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(SiteDataValidationError, match="context_prior model"):
        build_site_data(
            root=tmp_path,
            config_path=_config_for(source, tmp_path),
            output_directory=tmp_path / "data",
        )


def test_export_accepts_activated_context_1_3_version(tmp_path: Path) -> None:
    source = _copied_snapshot(tmp_path)
    metadata_path = source / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["model_versions"]["context_prior"] = "1.3"
    metadata["prior_model_version"] = "1.3"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    manifest = build_site_data(
        root=tmp_path,
        config_path=_config_for(source, tmp_path),
        output_directory=tmp_path / "data",
    )
    assert manifest["snapshots"][0]["model_versions"]["context_prior"] == "1.3"


def test_export_accepts_retained_snapshot_when_current_version_advances(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _copied_snapshot(tmp_path)
    monkeypatch.setitem(PRODUCTION_MODEL_VERSIONS, "context_prior", "1.3")
    monkeypatch.setitem(PRODUCTION_SCHEMA_VERSIONS, "snapshot", "2.0")

    manifest = build_site_data(
        root=tmp_path,
        config_path=_config_for(source, tmp_path),
        output_directory=tmp_path / "data",
    )

    methodology = json.loads(
        (tmp_path / "data" / "methodology.json").read_text(encoding="utf-8")
    )
    assert methodology["model_versions"]["context_prior"] == "1.3"
    assert methodology["schema_versions"]["snapshot"] == "2.0"
    assert manifest["snapshots"][0]["model_versions"]["context_prior"] == "1.2"


def test_publish_config_logo_template_override_is_manifest_visible(
    tmp_path: Path,
) -> None:
    source = _copied_snapshot(tmp_path)
    config = _config_for(source, tmp_path)
    payload = json.loads(config.read_text())
    payload["team_logos"] = {
        "url_template": "https://static.example/logos/{handle}.svg"
    }
    config.write_text(json.dumps(payload), encoding="utf-8")
    manifest = build_site_data(
        root=tmp_path, config_path=config, output_directory=tmp_path / "output"
    )
    assert manifest["team_logos"]["url_template"] == (
        "https://static.example/logos/{handle}.svg"
    )


def test_team_season_export_uses_manifest_logo_handles(
    production_site_data: tuple[Path, dict[str, object]],
) -> None:
    output, manifest = production_site_data
    entry = manifest["snapshots"][0]
    artifact = json.loads(
        (output / entry["team_seasons_path"].removeprefix("data/")).read_text()
    )
    ohio_state = artifact["teams"]["194"]
    assert "logo_handle" not in ohio_state
    assert all("opponent_logo_handle" not in game for game in ohio_state["games"])
    assert manifest["team_logos"]["handles"]["194"] == "ohiostate"
    assert manifest["team_logos"]["handles"]["311"] == "maine"


def test_weekly_artifact_deduplicates_games_and_reuses_canonical_sources(
    production_site_data: tuple[Path, dict[str, object]],
) -> None:
    output, manifest = production_site_data
    entry = next(
        item
        for item in manifest["snapshots"]
        if item["ranking_family"] == "predictive"
        and item["prior_family"] == "context"
        and item["snapshot_type"] == "weekly"
    )
    weekly = json.loads(
        (output / entry["week_games_path"].removeprefix("data/")).read_text()
    )
    team_seasons = json.loads(
        (output / entry["team_seasons_path"].removeprefix("data/")).read_text()
    )
    games = [game for week in weekly["weeks"] for game in week["games"]]
    assert weekly["artifact_kind"] == "weekly_games"
    assert (
        weekly["game_count"] == len(games) == len({game["game_id"] for game in games})
    )
    assert weekly["week_count"] == len(weekly["weeks"])
    assert weekly["future_predictions"] == team_seasons["future_predictions"]
    assert entry["week_game_count"] == weekly["game_count"]
    assert entry["week_count"] == weekly["week_count"]
    completed = next(game for game in games if game["state"] == "completed")
    assert completed["home_performance"] or completed["away_performance"]
    for side in ("home", "away"):
        performance = completed[f"{side}_performance"]
        if performance is not None:
            assert performance["display_pmf_ref"] in weekly["performance_displays"]
    future = next(game for game in games if game["state"] == "future")
    assert future["future_prediction_id"] in weekly["future_predictions"]
    assert future["home_performance"] is None
    assert future["away_performance"] is None
    assert completed["date_display_mode"] == "local_time"
    assert future["date_display_mode"] == "utc_calendar"
    invalid = json.loads(json.dumps(weekly))
    changed = next(
        game
        for week in invalid["weeks"]
        for game in week["games"]
        if game["game_id"] == future["game_id"]
    )
    changed["date_display_mode"] = "local_time"
    rankings = json.loads(
        (output / entry["data_path"].removeprefix("data/")).read_text()
    )["rankings"]
    with pytest.raises(
        SiteDataValidationError, match="weekly date display mode mismatch"
    ):
        site_data._validate_weekly_game_artifact(invalid, team_seasons, entry, rankings)


def test_week_5_kickoff_certainty_uses_only_its_exact_cfbd_responses(
    production_site_data: tuple[Path, dict[str, object]],
) -> None:
    output, manifest = production_site_data
    cases = {
        "401871049": ("2026-10-02T00:00:00.000Z", True, "local_time"),
        "401856707": ("2026-10-03T16:00:00.000Z", True, "local_time"),
        "401858260": ("2026-10-10T04:00:00.000Z", False, "utc_calendar"),
    }
    entries = {
        entry["prior_family"]: entry
        for entry in manifest["snapshots"]
        if entry.get("publication_slot") == "2026-09-27"
        and entry.get("ranking_family") == "predictive"
    }
    assert set(entries) >= {"context", "history"}
    for family, entry in entries.items():
        snapshot = json.loads(
            (output / entry["team_seasons_path"].removeprefix("data/")).read_text()
        )
        schedule_games = [
            game
            for team in snapshot["teams"].values()
            for game in team["games"]
            if game["game_id"] in cases
        ]
        assert snapshot["kickoff_time_certainty_version"] == "1"
        assert len(schedule_games) == 6
        for game in schedule_games:
            date, kickoff_known, display_mode = cases[game["game_id"]]
            assert game["date"] == date
            assert game["kickoff_time_known"] is kickoff_known
            assert game["date_display_mode"] == display_mode

        weekly = json.loads(
            (output / entry["week_games_path"].removeprefix("data/")).read_text()
        )
        weekly_games = [
            game
            for week in weekly["weeks"]
            for game in week["games"]
            if game["game_id"] in cases
        ]
        assert {game["game_id"] for game in weekly_games} == set(cases)
        for game in weekly_games:
            date, _, display_mode = cases[game["game_id"]]
            assert game["date"] == date
            assert game["date_display_mode"] == display_mode

        schedule_family = "context" if family == "context" else "history"
        source_path = (
            ROOT
            / "data/processed/snapshots/2026"
            / entry["snapshot_id"]
            / "predictive"
            / schedule_family
        )
        source_metadata = json.loads((source_path / "metadata.json").read_text())
        source_artifact = json.loads((source_path / "team_seasons.json").read_text())
        expected_provenance = {
            "schema_version": "1.0",
            "source_kind": "cfbd_api_schedule_responses",
            "snapshot_id": entry["snapshot_id"],
            "source_response_hashes": {
                "2026.json.provenance.json": "8bc73e07cb96af9105f38330e4e3b7ed465a961edd091c8d1f3fb1e6fbc001c9",
                "2026-fcs.json.provenance.json": "62dbcb0d1f702c387fb858ce3efc2ecf8d028c3f00790b7a11ef2acefac8a2c8",
            },
            "source_retrieval_times": {
                "fbs": "2026-09-27T12:27:35.698895+00:00",
                "fcs": "2026-09-27T12:27:36.196164+00:00",
            },
        }
        if family == "history":
            assert source_artifact["kickoff_time_certainty_version"] == "1"
            assert (
                source_artifact["kickoff_time_certainty_provenance"]
                == expected_provenance
            )
            assert snapshot["kickoff_time_certainty_provenance"] == expected_provenance
        else:
            assert source_artifact.get("kickoff_time_certainty_version") is None
            projection = snapshot["kickoff_time_certainty_provenance"]
            retained = ROOT / projection["retained_site_team_season_path"]
            assert retained.is_file()
            assert (
                hashlib.sha256(retained.read_bytes()).hexdigest()
                == projection["retained_site_team_season_sha256"]
            )
            assert {
                key: value
                for key, value in projection.items()
                if not key.startswith("retained_")
            } == expected_provenance
        for source, filename in (("fbs", "2026.json"), ("fcs", "2026-fcs.json")):
            raw_path = ROOT / "data/raw/cfbd/games" / filename
            raw_hash = hashlib.sha256(raw_path.read_bytes()).hexdigest()
            rows = json.loads(raw_path.read_text())
            assert all(type(row.get("startTimeTBD")) is bool for row in rows)
            provenance = json.loads(
                raw_path.with_name(f"{filename}.provenance.json").read_text()
            )
            assert (
                source_metadata["source_response_hashes"][f"{filename}.provenance.json"]
                != raw_hash
            )
            assert provenance["content_sha256"] == raw_hash
            assert datetime.fromisoformat(
                source_metadata["source_retrieval_times"][source]
            ) < datetime.fromisoformat(provenance["retrieved_at"])


def test_persisted_week_5_kickoff_provenance_is_bound_to_snapshot() -> None:
    source = (
        ROOT
        / "data/processed/snapshots/2026"
        / "2026-weekly-2026-09-27T12-27-35.698895Z-context-v1.3"
        / "predictive/context"
    )
    metadata = json.loads((source / "metadata.json").read_text())
    artifact = json.loads((source / "team_seasons.json").read_text())
    site_data._validate_kickoff_time_certainty_provenance(
        artifact, metadata, str(metadata["snapshot_id"])
    )

    changed_hash = json.loads(json.dumps(artifact))
    changed_hash["kickoff_time_certainty_provenance"]["source_response_hashes"][
        "2026.json.provenance.json"
    ] = "0" * 64
    with pytest.raises(SiteDataValidationError, match="response hashes do not match"):
        site_data._validate_kickoff_time_certainty_provenance(
            changed_hash, metadata, str(metadata["snapshot_id"])
        )

    changed_retrieval = json.loads(json.dumps(artifact))
    changed_retrieval["kickoff_time_certainty_provenance"]["source_retrieval_times"][
        "fbs"
    ] = "2026-09-27T12:27:36.000000+00:00"
    with pytest.raises(SiteDataValidationError, match="retrieval times do not match"):
        site_data._validate_kickoff_time_certainty_provenance(
            changed_retrieval, metadata, str(metadata["snapshot_id"])
        )


def _isolated_publication_root(tmp_path: Path, dependency_source: Path) -> Path:
    """Build under a repository-shaped root with replaceable canonical raw paths."""
    root = tmp_path / "repo"
    (root / "data/processed").parent.mkdir(parents=True)
    (root / "data/processed").symlink_to(
        ROOT / "data/processed", target_is_directory=True
    )
    reference = root / "data/reference"
    reference.mkdir(parents=True)
    shutil.copyfile(
        ROOT / "data/reference/redditcfb_team_handles.csv",
        reference / "redditcfb_team_handles.csv",
    )
    raw_directory = root / "data/raw/cfbd/games"
    raw_directory.mkdir(parents=True)
    for filename in (
        "2026.json",
        "2026.json.provenance.json",
        "2026-fcs.json",
        "2026-fcs.json.provenance.json",
    ):
        shutil.copyfile(
            ROOT / "data/raw/cfbd/games" / filename, raw_directory / filename
        )
    site = root / "site"
    site.mkdir()
    shutil.copyfile(CONFIG, site / "publish_config.json")
    retained = site / "data/team-seasons"
    retained.mkdir(parents=True)
    for source_name in ("2026-weekly-2026-09-27T12-27-35.698895Z-context-v1.4.json",):
        shutil.copyfile(
            dependency_source / "team-seasons" / source_name,
            retained / source_name,
        )
    return root


def _week_5_schedule_views(
    output: Path,
    manifest: dict[str, object],
) -> tuple[dict[str, dict[str, object]], dict[str, dict[str, object]]]:
    cases = {
        "401871049": {"home": "166", "away": "98", "known": True},
        "401856707": {"home": "344", "away": "333", "known": True},
        "401858260": {"home": None, "away": None, "known": False},
    }
    team_views: dict[str, dict[str, object]] = {}
    weekly_views: dict[str, dict[str, object]] = {}
    entries = [
        entry
        for entry in manifest["snapshots"]
        if entry.get("publication_slot") == "2026-09-27"
        and entry.get("ranking_family") == "predictive"
        and entry.get("prior_family") in {"context", "history"}
    ]
    assert {entry["prior_family"] for entry in entries} == {"context", "history"}
    for entry in entries:
        family = str(entry["prior_family"])
        snapshot = json.loads(
            (output / entry["team_seasons_path"].removeprefix("data/")).read_text()
        )
        weekly = json.loads(
            (output / entry["week_games_path"].removeprefix("data/")).read_text()
        )
        source_games = {
            str(game["game_id"]): (str(team_id), game)
            for team_id, team in snapshot["teams"].items()
            for game in team["games"]
            if game["game_id"] in cases
        }
        assert set(source_games) == set(cases)
        for game_id, expected in cases.items():
            team_id, game = source_games[game_id]
            assert type(game.get("kickoff_time_known")) is bool
            assert game["kickoff_time_known"] is expected["known"]
            if expected["home"] is not None:
                assert game["site"] == (
                    "away" if team_id == expected["away"] else "home"
                )
                assert game["opponent_id"] == (
                    expected["home"]
                    if team_id == expected["away"]
                    else expected["away"]
                )
            team_views[f"{family}:{game_id}"] = game
        weekly_games = {
            str(game["game_id"]): game
            for week in weekly["weeks"]
            for game in week["games"]
            if game["game_id"] in cases
        }
        assert set(weekly_games) == set(cases)
        for game_id, game in weekly_games.items():
            if cases[game_id]["home"] is not None:
                assert game["home_team_id"] == cases[game_id]["home"]
                assert game["away_team_id"] == cases[game_id]["away"]
            weekly_views[f"{family}:{game_id}"] = game
    return team_views, weekly_views


def _replace_canonical_raw_with_later_acquisition(root: Path) -> None:
    for filename in ("2026.json", "2026-fcs.json"):
        raw_path = root / "data/raw/cfbd/games" / filename
        provenance_path = raw_path.with_name(f"{filename}.provenance.json")
        rows = json.loads(raw_path.read_text())
        assert isinstance(rows, list) and rows
        assert all(type(row.get("startTimeTBD")) is bool for row in rows)
        rows[0]["notes"] = f"Later valid acquisition of {filename}"
        encoded = (json.dumps(rows, indent=2) + "\n").encode()
        new_hash = hashlib.sha256(encoded).hexdigest()
        old_provenance = json.loads(provenance_path.read_text())
        old_retrieved_at = datetime.fromisoformat(old_provenance["retrieved_at"])
        new_provenance = {
            **old_provenance,
            "content_sha256": new_hash,
            "retrieved_at": (old_retrieved_at + timedelta(days=7)).isoformat(),
        }
        raw_path.write_bytes(encoded)
        provenance_path.write_text(json.dumps(new_provenance, indent=2) + "\n")
        assert hashlib.sha256(raw_path.read_bytes()).hexdigest() == new_hash
        assert new_hash != old_provenance["content_sha256"]
        assert datetime.fromisoformat(new_provenance["retrieved_at"]) > old_retrieved_at


def _focus_week_5_publish_config(root: Path) -> Path:
    config_path = root / "site/publish_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    slot = "2026-09-27"
    snapshots = [
        entry
        for entry in config["snapshots"]
        if entry["publication_slot"] == slot
        and entry["source"].endswith(("/predictive/context", "/predictive/history"))
    ]
    assert {entry["source"].rsplit("/", 1)[-1] for entry in snapshots} == {
        "context",
        "history",
    }
    config["publication_slots"] = [
        entry for entry in config["publication_slots"] if entry["id"] == slot
    ]
    config["default_publication_slot"] = slot
    config["snapshots"] = snapshots
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return config_path


def test_week_5_kickoff_certainty_survives_replacing_mutable_cfbd_cache(
    tmp_path: Path,
    production_site_data: tuple[Path, dict[str, object]],
) -> None:
    baseline_output, baseline_manifest = production_site_data
    root = _isolated_publication_root(tmp_path, baseline_output)
    source_metadata_path = (
        root
        / "data/processed/snapshots/2026"
        / "2026-weekly-2026-09-27T12-27-35.698895Z-context-v1.4"
        / "predictive/context/metadata.json"
    )
    source_metadata = json.loads(source_metadata_path.read_text())
    for classification, filename in (("fbs", "2026.json"), ("fcs", "2026-fcs.json")):
        raw_path = root / "data/raw/cfbd/games" / filename
        raw_hash = hashlib.sha256(raw_path.read_bytes()).hexdigest()
        provenance = json.loads(
            raw_path.with_name(f"{filename}.provenance.json").read_text()
        )
        assert (
            raw_hash
            != source_metadata["source_response_hashes"][f"{filename}.provenance.json"]
        )
        assert provenance["content_sha256"] == raw_hash
        assert datetime.fromisoformat(
            source_metadata["source_retrieval_times"][classification]
        ) < datetime.fromisoformat(provenance["retrieved_at"])

    initial_team_views, initial_weekly_views = _week_5_schedule_views(
        baseline_output, baseline_manifest
    )
    assert _local_time(initial_team_views["context:401871049"]["date"]) == (
        2026,
        10,
        1,
        19,
        0,
    )
    assert _local_time(initial_team_views["context:401856707"]["date"]) == (
        2026,
        10,
        3,
        11,
        0,
    )
    for family in ("context", "history"):
        assert initial_team_views[f"{family}:401871049"]["date"] == (
            "2026-10-02T00:00:00.000Z"
        )
        assert (
            initial_team_views[f"{family}:401871049"]["date_display_mode"]
            == "local_time"
        )
        assert initial_weekly_views[f"{family}:401871049"]["date"] == (
            "2026-10-02T00:00:00.000Z"
        )
        assert (
            initial_weekly_views[f"{family}:401871049"]["date_display_mode"]
            == "local_time"
        )
        assert initial_team_views[f"{family}:401856707"]["date"] == (
            "2026-10-03T16:00:00.000Z"
        )
        assert (
            initial_team_views[f"{family}:401856707"]["date_display_mode"]
            == "local_time"
        )
        assert (
            initial_weekly_views[f"{family}:401856707"]["date_display_mode"]
            == "local_time"
        )
        assert initial_team_views[f"{family}:401858260"]["date"] == (
            "2026-10-10T04:00:00.000Z"
        )
        assert initial_weekly_views[f"{family}:401858260"]["date"] == (
            "2026-10-10T04:00:00.000Z"
        )
    assert (
        initial_team_views["context:401858260"]["date_display_mode"] == "utc_calendar"
    )
    assert initial_team_views["context:401858260"]["kickoff_time_known"] is False
    assert (
        initial_weekly_views["context:401858260"]["date_display_mode"] == "utc_calendar"
    )

    _replace_canonical_raw_with_later_acquisition(root)
    focused_config = _focus_week_5_publish_config(root)
    later_output = root / "test-output/week-5-site-data"
    later_manifest = build_site_data(
        root=root,
        config_path=focused_config,
        output_directory=later_output,
    )
    assert len(later_manifest["snapshots"]) == 2
    assert not (root / "site/api").exists()
    later_team_views, later_weekly_views = _week_5_schedule_views(
        later_output, later_manifest
    )
    assert later_team_views == initial_team_views
    assert later_weekly_views == initial_weekly_views


def _local_time(value: object) -> tuple[int, int, int, int, int]:
    parsed = datetime.fromisoformat(str(value))
    local = parsed.astimezone(ZoneInfo("America/Chicago"))
    return local.year, local.month, local.day, local.hour, local.minute


def test_retained_pre_certainty_snapshot_keeps_legacy_score_display(
    pinned_interim_site_data: tuple[Path, dict[str, object]],
) -> None:
    output, manifest = pinned_interim_site_data
    entry = next(
        item
        for item in manifest["snapshots"]
        if item.get("publication_slot") == "2026-09-26"
        and item.get("ranking_family") == "predictive"
        and item.get("prior_family") == "context"
    )
    snapshot = json.loads(
        (output / entry["team_seasons_path"].removeprefix("data/")).read_text()
    )
    games = {game["game_id"]: game for game in snapshot["teams"]["61"]["games"]}
    assert "kickoff_time_known" not in games["401856686"]
    assert games["401856686"]["score"] is not None
    assert games["401856686"]["date_display_mode"] == "local_time"
    assert "kickoff_time_known" not in games["401856700"]
    assert games["401856700"]["score"] is None
    assert games["401856700"]["date_display_mode"] == "utc_calendar"


def test_weekly_rank_lookup_matches_every_selected_ranking_view(
    pinned_interim_site_data: tuple[Path, dict[str, object]],
) -> None:
    output, manifest = pinned_interim_site_data
    saw_performance_nr = False
    for entry in manifest["snapshots"]:
        snapshot = json.loads(
            (output / entry["data_path"].removeprefix("data/")).read_text()
        )
        weekly = json.loads(
            (output / entry["week_games_path"].removeprefix("data/")).read_text()
        )
        expected = {
            str(row["team_id"]): {
                "rated": bool(row["rated"]),
                "display_rank": row["display_rank"] if row["rated"] else "NR",
            }
            for row in snapshot["rankings"]
        }
        assert weekly["team_rankings"] == expected
        if entry["ranking_family"] == "performance":
            saw_performance_nr |= any(
                row["display_rank"] == "NR" for row in snapshot["rankings"]
            )
    assert saw_performance_nr


def test_weekly_builder_orders_week_zero_and_named_weeks_once() -> None:
    artifact = {
        "schema_version": "1.0",
        "artifact_kind": "team_season",
        "snapshot_id": "2026-weekly-test-context",
        "season": 2026,
        "snapshot_type": "weekly",
        "effective_cutoff": "2026-08-20T00:00:00+00:00",
        "included_game_ids": [],
        "prediction_schema_version": "1.0",
        "prediction_source": "predictive_context",
        "future_predictions": {
            "week-0": {
                "game_id": "week-0",
                "home_team_id": "3",
                "away_team_id": "1",
                "home_team_name": "Three",
                "away_team_name": "One",
                "home_subdivision": "fcs",
                "away_subdivision": "fbs",
            }
        },
        "teams": {
            "1": {
                "team_id": "1",
                "team_name": "One",
                "conference": "A",
                "games": [
                    {
                        "game_id": "week-1",
                        "week": 1,
                        "date": "2026-08-29T12:00:00Z",
                        "date_display_mode": "local_time",
                        "kickoff_time_known": True,
                        "opponent_id": "2",
                        "opponent_name": "Two",
                        "opponent_classification": "fbs",
                        "site": "home",
                        "game_state": "future",
                        "future_prediction_id": None,
                    },
                    {
                        "game_id": "week-0",
                        "week": 0,
                        "date": "2026-08-22T12:00:00Z",
                        "date_display_mode": "utc_calendar",
                        "kickoff_time_known": False,
                        "opponent_id": "3",
                        "opponent_name": "Three",
                        "opponent_classification": "fcs",
                        "site": "home",
                        "game_state": "future",
                        "future_prediction_id": "week-0",
                    },
                ],
            }
        },
    }
    weekly = site_data.build_weekly_game_artifact(artifact, rankings=[])
    assert [week["week"] for week in weekly["weeks"]] == [0, 1]
    assert [game["game_id"] for week in weekly["weeks"] for game in week["games"]] == [
        "week-0",
        "week-1",
    ]
    assert weekly["weeks"][0]["games"][0]["home_team_id"] == "3"
    assert weekly["weeks"][0]["games"][0]["away_team_id"] == "1"
    assert [
        (game["game_id"], game["date_display_mode"])
        for week in weekly["weeks"]
        for game in week["games"]
    ] == [("week-0", "utc_calendar"), ("week-1", "local_time")]


@pytest.mark.parametrize(
    ("game", "expected", "legacy"),
    [
        ({"kickoff_time_known": True, "score": None}, "local_time", False),
        ({"kickoff_time_known": False, "score": None}, "utc_calendar", False),
        ({"score": {"team": 21, "opponent": 14}}, "local_time", True),
        ({"score": None}, "utc_calendar", True),
    ],
)
def test_date_display_mode_uses_certainty_with_legacy_fallback(
    game: dict[str, object], expected: str, legacy: bool
) -> None:
    assert (
        site_data._schedule_date_display_mode(game, allow_legacy_fallback=legacy)
        == expected
    )


def test_date_display_mode_fails_closed_without_current_source_certainty() -> None:
    with pytest.raises(SiteDataValidationError, match="missing kickoff-time certainty"):
        site_data._schedule_date_display_mode(
            {"game_id": "current-game", "score": {"team": 21, "opponent": 14}}
        )


def test_legacy_fallback_requires_pre_certainty_schedule_provenance() -> None:
    old_metadata = {"generation_timestamp": "2026-09-27T12:27:35+00:00"}
    current_metadata = {"generation_timestamp": "2026-10-01T12:00:00+00:00"}
    current_schedule = {"kind": "current_processed_schedule"}
    frozen_schedule = {"kind": "frozen_included_games"}
    assert site_data._legacy_kickoff_fallback_allowed(old_metadata, current_schedule)
    assert site_data._legacy_kickoff_fallback_allowed(current_metadata, frozen_schedule)
    assert not site_data._legacy_kickoff_fallback_allowed(
        current_metadata, current_schedule
    )


def test_context_history_schedule_equivalence_includes_kickoff_certainty() -> None:
    context = {
        "teams": {"1": {"games": [{"game_id": "game", "kickoff_time_known": True}]}}
    }
    history = {
        "teams": {"1": {"games": [{"game_id": "game", "kickoff_time_known": False}]}}
    }

    with pytest.raises(
        SiteDataValidationError, match="Context/History schedule differs"
    ):
        site_data._validate_matching_team_schedules(context, history, "snapshot")


def test_weekly_builder_freezes_rank_and_marquee_v1_semantics() -> None:
    def game(
        game_id: str,
        home_id: str,
        away_id: str,
        state: str,
        *,
        prediction_id: str | None = None,
        away_classification: str = "fbs",
    ) -> tuple[str, dict[str, object]]:
        return home_id, {
            "game_id": game_id,
            "week": 2,
            "date": "2026-09-12T12:00:00Z",
            "date_display_mode": "local_time"
            if state == "completed"
            else "utc_calendar",
            "opponent_id": away_id,
            "opponent_name": f"Team {away_id}",
            "opponent_classification": away_classification,
            "site": "home",
            "game_state": state,
            "future_prediction_id": prediction_id,
        }

    games = [
        game("top40", "1", "2", "completed"),
        game("margin-149", "3", "5", "future", prediction_id="margin-149"),
        game("margin-150", "3", "6", "future", prediction_id="margin-150"),
        game("low-ranked-close", "7", "8", "future", prediction_id="low-ranked-close"),
        game("completed-no-prediction", "9", "10", "completed"),
        game("completed-top40", "11", "12", "completed"),
        game("fcs", "1", "99", "future", away_classification="fcs"),
    ]
    teams: dict[str, dict[str, object]] = {}
    for team_id, entry in games:
        teams.setdefault(
            team_id,
            {
                "team_id": team_id,
                "team_name": f"Team {team_id}",
                "conference": "Test",
                "games": [],
            },
        )["games"].append(entry)
    predictions = {
        game_id: {
            "game_id": game_id,
            "home_team_id": home_id,
            "away_team_id": entry["opponent_id"],
            "expected_home_margin": margin,
        }
        for game_id, home_id, margin in (
            ("margin-149", "3", 14.9),
            ("margin-150", "3", 15.0),
            ("low-ranked-close", "7", 1.0),
        )
        for _, entry in games
        if entry["game_id"] == game_id
    }
    source = {
        "snapshot_id": "2026-weekly-marquee-test-context",
        "season": 2026,
        "snapshot_type": "weekly",
        "effective_cutoff": "2026-09-01T00:00:00+00:00",
        "future_predictions": predictions,
        "teams": teams,
    }
    rankings = [
        {"team_id": team_id, "rated": rated, "display_rank": display_rank}
        for team_id, rated, display_rank in (
            ("1", True, 40),
            ("2", True, 30),
            ("3", True, 12),
            ("5", True, 70),
            ("6", True, 70),
            ("7", True, 41),
            ("8", True, 42),
            ("9", True, 15),
            ("10", True, 60),
            ("11", True, 15),
            ("12", True, 30),
            ("13", False, 999),
        )
    ]

    weekly = site_data.build_weekly_game_artifact(source, rankings=rankings)
    games_by_id = {
        game["game_id"]: game for week in weekly["weeks"] for game in week["games"]
    }
    assert weekly["team_rankings"]["13"] == {"rated": False, "display_rank": "NR"}
    assert "99" not in weekly["team_rankings"]
    assert games_by_id["top40"]["marquee"] is True
    assert games_by_id["top40"]["marquee_reasons"] == ["top40_matchup"]
    assert games_by_id["margin-149"]["marquee"] is True
    assert games_by_id["margin-150"]["marquee"] is False
    assert games_by_id["low-ranked-close"]["marquee"] is False
    assert games_by_id["completed-no-prediction"]["marquee"] is False
    assert games_by_id["completed-top40"]["marquee"] is True
    assert games_by_id["fcs"]["marquee"] is False

    invalid = json.loads(json.dumps(weekly))
    next(
        game
        for week in invalid["weeks"]
        for game in week["games"]
        if game["game_id"] == "top40"
    )["marquee"] = False
    with pytest.raises(SiteDataValidationError, match="Marquee flag"):
        site_data._validate_weekly_game_artifact(
            invalid, source, {"snapshot_id": source["snapshot_id"]}, rankings
        )


def test_default_week_key_follows_snapshot_cutoff() -> None:
    weekly = {
        "weeks": [
            {"key": "1", "games": [{"date": "2026-08-29T12:00:00Z"}]},
            {"key": "2", "games": [{"date": "2026-09-05T12:00:00Z"}]},
        ]
    }
    assert (
        site_data.default_week_key(
            weekly,
            {"snapshot_type": "preseason", "effective_cutoff": "2026-09-08T00:00:00Z"},
        )
        == "1"
    )
    assert (
        site_data.default_week_key(
            weekly,
            {"snapshot_type": "weekly", "effective_cutoff": "2026-09-08T00:00:00Z"},
        )
        == "2"
    )


def test_weekly_browser_preserves_matchup_order_and_accessible_labels() -> None:
    week = (ROOT / "site/assets/week.js").read_text(encoding="utf-8")
    assert "function ordinal(rank)" in week
    assert "ordinal(rating.performance_percentile)" in week
    assert (
        "const firstTeam = game.neutral_site ? game.home_team : game.away_team;" in week
    )
    assert (
        "const secondTeam = game.neutral_site ? game.away_team : game.home_team;"
        in week
    )
    assert "const firstScore = game.neutral_site ? homeScore : awayScore;" in week
    assert 'const link = node("a", "weekly-team-link", team.team_name);' in week
    assert 'const label = node("span", "weekly-team-link", team.team_name);' in week
    assert (
        "const defaultWeek = weeks.find((week) => week.key === String(entry?.default_week));"
        in week
    )


def test_weekly_kickoff_labels_and_groups_use_browser_local_time() -> None:
    week = (ROOT / "site/assets/week.js").read_text(encoding="utf-8")
    kickoff = datetime.fromisoformat("2026-09-13T02:15:00+00:00")
    assert (
        kickoff.astimezone(ZoneInfo("America/Chicago")).date().isoformat()
        == "2026-09-12"
    )
    assert "function localDateKey(value, mode" in week
    assert "date.getUTCDate()" in week
    assert "date.getDate()" in week


def test_static_site_uses_manifest_logo_config_and_decorative_fallback() -> None:
    app = (ROOT / "site/assets/app.js").read_text(encoding="utf-8")
    team = (ROOT / "site/assets/team.js").read_text(encoding="utf-8")
    css = (ROOT / "site/assets/style.css").read_text(encoding="utf-8")
    assert "state.manifest?.team_logos?.url_template" in app
    assert "state.manifest?.team_logos?.handles?.[teamId]" in app
    assert "teamLogo(row.team_id" in app
    assert 'image.alt = ""' in app
    assert 'image.addEventListener("error", () => frame.remove()' in app
    assert "logoUrlTemplate = manifest.team_logos?.url_template || null" in team
    assert "logoHandles = manifest.team_logos?.handles || {}" in team
    assert "teamLogo(game.opponent_id)" in team
    assert "row.logo_handle" not in app + team
    assert "opponent_logo_handle" not in app + team
    assert ".team-logo-frame" in css
    assert 'loading = "lazy"' in app


def _counterpart(
    entries: list[dict[str, object]], current: dict[str, object], prior: str
) -> dict[str, object]:
    """Mirror the UI's slot-based counterpart lookup contract."""
    return next(
        (
            entry
            for entry in entries
            if entry["season"] == current["season"]
            and entry["ranking_family"] == current["ranking_family"]
            and entry["publication_slot"] == current["publication_slot"]
            and entry.get("prior_family") == prior
        ),
        current,
    )


def test_conference_map_uses_both_home_and_away_appearances(tmp_path: Path) -> None:
    schedule = tmp_path / "games.csv"
    _write_schedule(
        schedule,
        [_schedule_row(2026, "1", "fbs", "Home League", "2", "fbs", "Away League")],
    )

    assert build_fbs_conference_map(schedule) == {
        (2026, "1"): "Home League",
        (2026, "2"): "Away League",
    }


def test_conference_map_is_season_specific(tmp_path: Path) -> None:
    schedule = tmp_path / "games.csv"
    _write_schedule(
        schedule,
        [
            _schedule_row(2025, "1", "fbs", "Old League", "2", "fbs", "Other"),
            _schedule_row(2026, "1", "fbs", "New League", "3", "fbs", "Other"),
        ],
    )

    conference_map = build_fbs_conference_map(schedule)

    assert conference_map[(2025, "1")] == "Old League"
    assert conference_map[(2026, "1")] == "New League"


def test_fcs_conference_values_cannot_overwrite_fbs_metadata(tmp_path: Path) -> None:
    schedule = tmp_path / "games.csv"
    _write_schedule(
        schedule,
        [
            _schedule_row(2026, "1", "fbs", "FBS League", "1", "fcs", "FCS League"),
        ],
    )

    assert build_fbs_conference_map(schedule) == {(2026, "1"): "FBS League"}


def test_conflicting_fbs_conferences_fail_closed(tmp_path: Path) -> None:
    schedule = tmp_path / "games.csv"
    _write_schedule(
        schedule,
        [
            _schedule_row(2026, "1", "fbs", "First League", "2", "fbs", "Other"),
            _schedule_row(2026, "3", "fbs", "Other", "1", "fbs", "Second League"),
        ],
    )

    with pytest.raises(
        SiteDataValidationError, match="Conflicting nonblank FBS conferences"
    ):
        build_fbs_conference_map(schedule)


def test_preseason_zero_game_team_uses_schedule_conference(tmp_path: Path) -> None:
    schedule = tmp_path / "games.csv"
    _write_schedule(
        schedule,
        [_schedule_row(2026, "1", "fbs", "Future League", "2", "fcs", "FCS League")],
    )

    conference_map = build_fbs_conference_map(schedule, seasons={2026})

    assert conference_map[(2026, "1")] == "Future League"


def test_blank_ranking_conferences_are_enriched_from_schedule(tmp_path: Path) -> None:
    source = _copied_snapshot(tmp_path)
    with (source / "rankings.csv").open(newline="", encoding="utf-8") as handle:
        source_rows = list(csv.DictReader(handle))
    assert all(row["conference"] == "" for row in source_rows)

    manifest = build_site_data(
        root=tmp_path,
        config_path=_config_for(source, tmp_path),
        output_directory=tmp_path / "data",
    )
    entry = manifest["snapshots"][0]
    snapshot = json.loads((tmp_path / entry["data_path"]).read_text(encoding="utf-8"))
    conference_map = build_fbs_conference_map(
        tmp_path / "data/processed/cfbd/games.csv", seasons={2026}
    )

    assert all(
        row["conference"] == conference_map[(2026, row["team_id"])]
        for row in snapshot["rankings"]
    )


def test_all_ranking_families_receive_consistent_season_conferences(
    production_site_data: tuple[Path, dict[str, object]],
) -> None:
    output, manifest = production_site_data
    conferences_by_team: dict[tuple[int, str], set[str]] = {}
    for entry in manifest["snapshots"]:
        snapshot = json.loads(
            (output / entry["data_path"].removeprefix("data/")).read_text(
                encoding="utf-8"
            )
        )
        for row in snapshot["rankings"]:
            conferences_by_team.setdefault(
                (entry["season"], row["team_id"]), set()
            ).add(row["conference"])

    assert conferences_by_team
    assert all(len(conferences) == 1 for conferences in conferences_by_team.values())


def test_conference_enrichment_preserves_ranking_pmf_and_record_values(
    tmp_path: Path,
) -> None:
    source = _copied_snapshot(tmp_path)
    with (source / "rankings.csv").open(newline="", encoding="utf-8") as handle:
        source_rows = {row["team_id"]: row for row in csv.DictReader(handle)}
    source_records = site_data._records(source / "included_games.csv")
    source_pmfs: dict[str, dict[int, float]] = {}
    with (source / "posterior_pmfs.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["team_id"] in source_rows:
                source_pmfs.setdefault(row["team_id"], {})[int(row["rank"])] = float(
                    row["probability"]
                )

    manifest = build_site_data(
        root=tmp_path,
        config_path=_config_for(source, tmp_path),
        output_directory=tmp_path / "data",
    )
    entry = manifest["snapshots"][0]
    snapshot = json.loads((tmp_path / entry["data_path"]).read_text(encoding="utf-8"))
    distribution = json.loads(
        (tmp_path / entry["distribution_path"]).read_text(encoding="utf-8")
    )

    numeric_fields = (
        "expected_rank",
        "median_rank",
        "top5_probability",
        "top10_probability",
        "top25_probability",
    )
    for row in snapshot["rankings"]:
        original = source_rows[row["team_id"]]
        for field in numeric_fields:
            assert row[field] == pytest.approx(float(original[field]))
        assert str(row["display_rank"]) == original["display_rank"]
        assert row["record"] == source_records.get(row["team_id"], "0-0")
        assert distribution["teams"][row["team_id"]]["pmf"] == pytest.approx(
            [
                source_pmfs[row["team_id"]][rank]
                for rank in range(1, len(source_pmfs[row["team_id"]]) + 1)
            ]
        )


def test_site_data_publishes_retained_preseason_and_weekly_snapshots(
    production_site_data: tuple[Path, dict[str, object]],
) -> None:
    output, manifest = production_site_data
    assert manifest["seasons"] == [2026]
    configured_default_slot = json.loads(CONFIG.read_text(encoding="utf-8"))[
        "default_publication_slot"
    ]
    assert manifest["default_publication_slot"] == configured_default_slot
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    publication_slots = config["publication_slots"]
    latest_official_order_by_season: dict[int, int] = {}
    for order, slot in enumerate(publication_slots):
        for entry in config["snapshots"]:
            if entry["publication_slot"] != slot["id"]:
                continue
            metadata = json.loads(
                (ROOT / entry["source"] / "metadata.json").read_text(encoding="utf-8")
            )
            if slot["status"] == "official":
                latest_official_order_by_season[metadata["season"]] = max(
                    latest_official_order_by_season.get(metadata["season"], -1), order
                )
    retained_slots = {
        slot["id"]
        for order, slot in enumerate(publication_slots)
        if slot["status"] == "official"
        or slot.get("pinned", False)
        or any(
            order > latest_official_order_by_season[metadata["season"]]
            for entry in config["snapshots"]
            if entry["publication_slot"] == slot["id"]
            for metadata in [
                json.loads(
                    (ROOT / entry["source"] / "metadata.json").read_text(
                        encoding="utf-8"
                    )
                )
            ]
        )
    }
    assert {
        entry["publication_slot"] for entry in manifest["snapshots"]
    } == retained_slots
    expected_build_dependencies = {
        metadata["source_evidence_snapshot_id"]
        for entry in config["snapshots"]
        if entry["publication_slot"] in retained_slots
        for metadata in [
            json.loads(
                (ROOT / entry["source"] / "metadata.json").read_text(encoding="utf-8")
            )
        ]
        if metadata.get("lineage_migration") == "context_1_4_production_promotion"
    }
    assert {
        dependency["snapshot_id"] for dependency in manifest["build_dependencies"]
    } == expected_build_dependencies
    for dependency in manifest["build_dependencies"]:
        assert (
            output / dependency["team_seasons_path"].removeprefix("data/")
        ).is_file()
        assert dependency["snapshot_id"] not in {
            entry["snapshot_id"] for entry in manifest["snapshots"]
        }
    predictive = [
        entry
        for entry in manifest["snapshots"]
        if entry["ranking_family"] == "predictive"
    ]
    assert {
        (entry["snapshot_type"], entry["prior_family"]) for entry in predictive
    } == {
        ("preseason", "context"),
        ("preseason", "history"),
        ("weekly", "context"),
        ("weekly", "history"),
    }
    performance = [
        entry
        for entry in manifest["snapshots"]
        if entry["ranking_family"] == "performance"
        and entry["publication_slot"] == configured_default_slot
    ]
    assert {entry["performance_variant"] for entry in performance} == {
        "quality_of_play",
        "quality_of_record",
        "quality_of_results",
    }
    assert len(performance) == 3
    for entry in performance:
        assert entry["publication_slot"] == configured_default_slot
        assert "prior_family" not in entry
        assert entry["rated_count"] + entry["unrated_count"] == entry["rank_count"]
    weekly = [
        entry
        for entry in manifest["snapshots"]
        if entry["snapshot_type"] == "weekly"
        and entry["publication_slot"] == configured_default_slot
    ]
    assert {entry["effective_cutoff"] for entry in weekly} == {
        performance[0]["effective_cutoff"]
    }
    assert (
        next(entry for entry in predictive if entry["snapshot_type"] == "preseason")[
            "default_week"
        ]
        == "1"
    )
    assert (
        next(
            entry
            for entry in predictive
            if entry["snapshot_type"] == "weekly"
            and entry["publication_slot"] == "2026-09-08"
        )["default_week"]
        == "2"
    )


def test_interim_retention_is_per_season_and_honors_pins() -> None:
    publications = [
        site_data.PublishedSnapshot(
            Path("preseason"), "Preseason", "preseason", "official", 0
        ),
        site_data.PublishedSnapshot(
            Path("old-interim"), "Old Interim", "old-interim", "temporary", 1
        ),
        site_data.PublishedSnapshot(
            Path("pinned-interim"),
            "Pinned Interim",
            "pinned-interim",
            "temporary",
            2,
            True,
        ),
        site_data.PublishedSnapshot(Path("week-2"), "Week 2", "week-2", "official", 3),
        site_data.PublishedSnapshot(
            Path("current-interim"), "Current", "current-interim", "temporary", 4
        ),
        site_data.PublishedSnapshot(
            Path("other-season-a"), "Other A", "other-season-a", "temporary", 5
        ),
        site_data.PublishedSnapshot(
            Path("other-season-b"), "Other B", "other-season-b", "temporary", 6
        ),
    ]
    metadata = {
        publication.source: {
            "season": 2027
            if publication.source.name.startswith("other-season")
            else 2026
        }
        for publication in publications
    }

    retained, retired = site_data._retained_publications(publications, metadata)

    assert [publication.publication_slot for publication in retained] == [
        "preseason",
        "pinned-interim",
        "week-2",
        "current-interim",
        "other-season-a",
        "other-season-b",
    ]
    assert [publication.publication_slot for publication in retired] == ["old-interim"]


def test_retained_inventory_has_no_browser_data_orphans(
    production_site_data: tuple[Path, dict[str, object]],
) -> None:
    output, manifest = production_site_data
    expected_artifacts = site_data._manifest_generated_artifacts(manifest)
    actual_artifacts = {
        f"data/{directory}/{path.name}"
        for directory in site_data._GENERATED_ARTIFACT_DIRECTORIES
        for path in (output / directory).glob("*.json")
    }
    assert actual_artifacts == expected_artifacts


def test_retention_dry_run_reports_cleanup_without_writing(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    output = root / "site/data"
    output.mkdir(parents=True)
    config_path = root / "site/publish_config.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    slots = [
        {"id": "preseason", "status": "official"},
        {"id": "old-interim", "status": "temporary"},
        {"id": "week-2", "status": "official"},
        {"id": "current-interim", "status": "temporary"},
    ]
    snapshots = []
    for slot, snapshot_id in (
        ("preseason", "season-preseason"),
        ("old-interim", "season-old-interim"),
        ("week-2", "season-week-2"),
        ("current-interim", "season-current-interim"),
    ):
        source = root / "data/processed/snapshots" / snapshot_id
        source.mkdir(parents=True)
        metadata = {"season": 2032, "snapshot_id": snapshot_id}
        if slot in {"preseason", "week-2", "current-interim"}:
            metadata.update(
                {
                    "ranking_family": "predictive",
                    "prior_family": "context",
                    "prior_model_version": "1.4",
                    "model_versions": {"context_prior": "1.4"},
                    "snapshot_type": "preseason" if slot == "preseason" else "weekly",
                }
            )
        if slot == "current-interim":
            metadata.update(
                {
                    "lineage_migration": "context_1_4_production_promotion",
                    "source_evidence_snapshot_id": "retained-source-context",
                }
            )
        (source / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        snapshots.append(
            {
                "source": source.relative_to(root).as_posix(),
                "display_label": slot,
                "publication_slot": slot,
            }
        )
    config_path.write_text(
        json.dumps(
            {
                "schema_version": site_data.SITE_SCHEMA_VERSION,
                "publication_slots": slots,
                "snapshots": snapshots,
                "default_publication_slot": "old-interim",
            }
        ),
        encoding="utf-8",
    )
    retired_artifact = output / "snapshots/season-old-interim.json"
    retained_artifact = output / "snapshots/season-week-2.json"
    newly_retained_artifact = output / "snapshots/season-current-interim.json"
    retired_artifact.parent.mkdir(parents=True)
    retired_artifact.write_text("retired", encoding="utf-8")
    retained_artifact.write_text("retained", encoding="utf-8")
    newly_retained_artifact.write_text("newly retained", encoding="utf-8")
    orphan_artifact = output / "team-seasons/legacy-orphan.json"
    orphan_artifact.parent.mkdir(parents=True)
    orphan_artifact.write_text("orphan", encoding="utf-8")
    dependency_artifact = output / "team-seasons/retained-source-context.json"
    dependency_artifact.write_text("dependency", encoding="utf-8")
    retired_trajectory = output / "team-trajectories/season-old-interim.json"
    newly_retained_trajectory = output / "team-trajectories/season-current-interim.json"
    retired_trajectory.parent.mkdir(parents=True)
    retired_trajectory.write_text("retired trajectory", encoding="utf-8")
    newly_retained_trajectory.write_text("new trajectory", encoding="utf-8")
    manifest_path = output / "manifest.json"
    previous_manifest = {
        "snapshots": [
            {
                "snapshot_id": "season-old-interim",
                "season_trajectory_path": "data/team-trajectories/season-old-interim.json",
            },
            {"snapshot_id": "season-week-2"},
        ]
    }
    manifest_path.write_text(json.dumps(previous_manifest), encoding="utf-8")
    manifest_before = manifest_path.read_bytes()
    config_before = config_path.read_bytes()
    artifacts_before = {
        path.relative_to(output).as_posix(): path.read_bytes()
        for directory in site_data._GENERATED_ARTIFACT_DIRECTORIES
        for path in (output / directory).glob("*.json")
    }

    preview = site_data.plan_publication_retention(
        root=root, config_path=config_path, output_directory=output
    )

    assert preview["default_publication_slot"] == "current-interim"
    assert preview["retired_publication_slots"] == ["old-interim"]
    assert preview["artifacts_to_remove"] == [
        "data/snapshots/season-old-interim.json",
        "data/team-seasons/legacy-orphan.json",
        "data/team-trajectories/season-old-interim.json",
    ]
    assert retired_artifact.read_text(encoding="utf-8") == "retired"
    assert newly_retained_artifact.read_text(encoding="utf-8") == "newly retained"
    assert dependency_artifact.read_text(encoding="utf-8") == "dependency"
    assert newly_retained_trajectory.read_text(encoding="utf-8") == "new trajectory"
    assert manifest_path.read_bytes() == manifest_before
    assert config_path.read_bytes() == config_before
    assert {
        path.relative_to(output).as_posix(): path.read_bytes()
        for directory in site_data._GENERATED_ARTIFACT_DIRECTORIES
        for path in (output / directory).glob("*.json")
    } == artifacts_before


def test_retired_artifact_cleanup_is_scoped_and_idempotent(tmp_path: Path) -> None:
    output = tmp_path / "site/data"
    retired = output / "snapshots/old.json"
    retained = output / "snapshots/current.json"
    orphan = output / "unmanaged/keep.json"
    generated_orphan = output / "snapshots/unlisted.json"
    trajectory = output / "team-trajectories/old.json"
    external = tmp_path / "outside.json"
    external.write_text("outside", encoding="utf-8")
    for path in (retired, retained, orphan, generated_orphan, trajectory):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("artifact", encoding="utf-8")
    symlink = output / "snapshots/external.json"
    symlink.symlink_to(external)
    previous = {
        "snapshots": [
            {
                "snapshot_id": "old",
                "season_trajectory_path": "data/team-trajectories/old.json",
            },
            {"snapshot_id": "current"},
            {"snapshot_id": "external"},
        ]
    }
    current = {"snapshots": [{"snapshot_id": "current"}]}

    removed = site_data._remove_retired_artifacts(
        output_directory=output,
        previous_manifest=previous,
        current_manifest=current,
    )

    assert removed == [
        "data/snapshots/old.json",
        "data/snapshots/unlisted.json",
        "data/team-trajectories/old.json",
    ]
    assert not retired.exists()
    assert not trajectory.exists()
    assert retained.exists()
    assert orphan.exists()
    assert not generated_orphan.exists()
    assert symlink.is_symlink()
    assert external.read_text(encoding="utf-8") == "outside"
    assert (
        site_data._remove_retired_artifacts(
            output_directory=output,
            previous_manifest=previous,
            current_manifest=current,
        )
        == []
    )


def test_publication_status_and_official_comparison_chain(
    production_site_data: tuple[Path, dict[str, object]],
) -> None:
    _, manifest = production_site_data
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    publication_slots = config["publication_slots"]
    expected_status_by_slot = {slot["id"]: slot["status"] for slot in publication_slots}
    context_entries = [
        entry
        for entry in manifest["snapshots"]
        if entry["ranking_family"] == "predictive"
        and entry["prior_family"] == "context"
    ]
    latest_official_order = max(
        index
        for index, slot in enumerate(publication_slots)
        if slot["status"] == "official"
    )
    retained_slots = {
        slot["id"]
        for index, slot in enumerate(publication_slots)
        if slot["status"] == "official"
        or slot.get("pinned", False)
        or index > latest_official_order
    }
    assert len(context_entries) == len(retained_slots)
    assert {entry["publication_slot"] for entry in context_entries} == retained_slots
    for entry in context_entries:
        assert (
            entry["publication_status"]
            == expected_status_by_slot[entry["publication_slot"]]
        )

    context_by_slot_version = {
        (
            entry["publication_slot"],
            entry["model_versions"]["context_prior"],
        ): entry
        for entry in context_entries
    }
    for index, slot in enumerate(publication_slots):
        versions = {
            version
            for publication_slot, version in context_by_slot_version
            if publication_slot == slot["id"]
        }
        for current_version in versions:
            current = context_by_slot_version[(slot["id"], current_version)]
            previous_official_slot = next(
                (
                    previous["id"]
                    for previous in reversed(publication_slots[:index])
                    if previous["status"] == "official"
                    and (previous["id"], current_version) in context_by_slot_version
                ),
                None,
            )
            expected_snapshot_id = (
                context_by_slot_version[(previous_official_slot, current_version)][
                    "snapshot_id"
                ]
                if previous_official_slot is not None
                else None
            )
            assert current["comparison_snapshot_id"] == expected_snapshot_id

    week4_history = next(
        entry
        for entry in manifest["snapshots"]
        if entry["publication_slot"] == "2026-09-20"
        and entry["ranking_family"] == "predictive"
        and entry["prior_family"] == "history"
    )
    assert week4_history["comparison_snapshot_id"] == (
        "2026-weekly-2026-09-13T12-02-55.255941Z-history"
    )

    publication_order_by_slot = {
        slot["id"]: index for index, slot in enumerate(publication_slots)
    }
    performance_entries = [
        entry
        for entry in manifest["snapshots"]
        if entry["ranking_family"] == "performance"
    ]
    for current in performance_entries:
        current_order = publication_order_by_slot[current["publication_slot"]]
        previous_official = max(
            (
                candidate
                for candidate in performance_entries
                if expected_status_by_slot[candidate["publication_slot"]] == "official"
                and candidate["performance_variant"] == current["performance_variant"]
                and publication_order_by_slot[candidate["publication_slot"]]
                < current_order
            ),
            key=lambda candidate: publication_order_by_slot[
                candidate["publication_slot"]
            ],
            default=None,
        )
        expected_snapshot_id = (
            previous_official["snapshot_id"] if previous_official is not None else None
        )
        assert current["comparison_snapshot_id"] == expected_snapshot_id


def test_predictive_entries_reference_the_matching_published_preseason_artifact(
    production_site_data: tuple[Path, dict[str, object]],
) -> None:
    output, manifest = production_site_data
    by_id = {entry["snapshot_id"]: entry for entry in manifest["snapshots"]}
    predictive = [
        entry
        for entry in manifest["snapshots"]
        if entry["ranking_family"] == "predictive"
    ]

    for entry in predictive:
        preseason_id = entry["preseason_snapshot_id"]
        if preseason_id is None:
            assert entry["preseason_distribution_path"] is None
            continue
        preseason = by_id[preseason_id]
        assert preseason["snapshot_type"] == "preseason"
        assert preseason["publication_status"] == "official"
        assert preseason["season"] == entry["season"]
        assert preseason["prior_family"] == entry["prior_family"]
        assert entry["preseason_distribution_path"] == preseason["distribution_path"]
        assert entry["preseason_display_label"] == preseason["display_label"]

        exported = json.loads(
            (output / entry["data_path"].removeprefix("data/")).read_text(
                encoding="utf-8"
            )
        )
        assert exported["preseason_snapshot_id"] == preseason_id
        assert exported["preseason_distribution_path"] == preseason["distribution_path"]

    assert all(
        "preseason_snapshot_id" not in entry
        for entry in manifest["snapshots"]
        if entry["ranking_family"] == "performance"
    )


def test_comparison_resolution_uses_explicit_order_and_compatible_family() -> None:
    def prepared(
        slot: str,
        order: int,
        status: str,
        *,
        family: str = "context",
        ranking_family: str = "predictive",
    ) -> site_data.PreparedSnapshot:
        selected = site_data.PublishedSnapshot(Path(slot), slot, slot, status, order)
        metadata = {
            "season": 2026,
            "ranking_family": ranking_family,
            "prior_family": family,
        }
        return site_data.PreparedSnapshot(selected, metadata, slot, [], {}, {}, {})

    preseason = prepared("week-z", 0, "official")
    temporary = prepared("week-a", 1, "temporary")
    history = prepared("week-b", 2, "official", family="history")
    current = prepared("week-c", 3, "official")
    performance = prepared(
        "week-d", 4, "official", ranking_family="performance", family="context"
    )
    week_2_performance = prepared(
        "week-e", 5, "official", ranking_family="performance", family="context"
    )
    later_performance = prepared(
        "week-f", 6, "temporary", ranking_family="performance", family="context"
    )
    assert (
        site_data._previous_official_snapshot(
            temporary,
            [
                preseason,
                temporary,
                history,
                current,
                performance,
                week_2_performance,
                later_performance,
            ],
        )
        is preseason
    )
    assert (
        site_data._previous_official_snapshot(
            current,
            [
                preseason,
                temporary,
                history,
                current,
                performance,
                week_2_performance,
                later_performance,
            ],
        )
        is preseason
    )
    assert (
        site_data._previous_official_snapshot(
            performance,
            [
                preseason,
                temporary,
                history,
                current,
                performance,
                week_2_performance,
                later_performance,
            ],
        )
        is None
    )
    assert (
        site_data._previous_official_snapshot(
            later_performance,
            [
                preseason,
                temporary,
                history,
                current,
                performance,
                week_2_performance,
                later_performance,
            ],
        )
        is week_2_performance
    )


def test_future_predictive_official_chain_advances_past_interim() -> None:
    def prepared(slot: str, order: int, status: str) -> site_data.PublicationComparison:
        return site_data.PublicationComparison(
            season=2026,
            ranking_family="predictive",
            prior_family="context",
            publication_slot=slot,
            publication_status=status,
            publication_order=order,
            snapshot_id=slot,
            display_label=slot,
        )

    preseason = prepared("2026-preseason", 0, "official")
    week_2 = prepared("2026-09-08", 1, "official")
    interim = prepared("2026-09-09", 2, "temporary")
    week_3 = prepared("2026-09-15", 3, "official")
    next_interim = prepared("2026-09-16", 4, "temporary")
    snapshots = [preseason, week_2, interim, week_3, next_interim]

    assert site_data.resolve_previous_official(preseason, snapshots) is None
    assert site_data.resolve_previous_official(week_2, snapshots) is preseason
    assert site_data.resolve_previous_official(interim, snapshots) is week_2
    assert site_data.resolve_previous_official(week_3, snapshots) is week_2
    assert site_data.resolve_previous_official(next_interim, snapshots) is week_3


def test_rank_change_uses_display_rank_and_handles_nr_transitions() -> None:
    previous = site_data.PreparedSnapshot(
        site_data.PublishedSnapshot(Path("old"), "Preseason", "old", "official", 0),
        {"season": 2026, "ranking_family": "performance"},
        "old",
        [
            {"team_id": "up", "rated": True, "display_rank": 17},
            {"team_id": "same", "rated": True, "display_rank": 4},
            {"team_id": "new", "rated": False, "display_rank": "NR"},
            {"team_id": "gone", "rated": True, "display_rank": 35},
            {"team_id": "still-nr", "rated": False, "display_rank": "NR"},
        ],
        {},
        {},
        {},
    )
    current = site_data.PreparedSnapshot(
        site_data.PublishedSnapshot(Path("new"), "Week 2", "new", "official", 1),
        {"season": 2026, "ranking_family": "performance"},
        "new",
        [
            {"team_id": "up", "rated": True, "display_rank": 12},
            {"team_id": "same", "rated": True, "display_rank": 4},
            {"team_id": "new", "rated": True, "display_rank": 22},
            {"team_id": "gone", "rated": False, "display_rank": "NR"},
            {"team_id": "still-nr", "rated": False, "display_rank": "NR"},
        ],
        {},
        {},
        {},
    )
    site_data._apply_rank_changes(current, previous)
    rows = {row["team_id"]: row for row in current.rankings}
    assert (rows["up"]["rank_change"], rows["up"]["rank_change_status"]) == (
        5,
        "ranked",
    )
    assert rows["same"]["rank_change_display"] == "—"
    assert rows["new"]["rank_change_status"] == "newly_rated"
    assert rows["new"]["rank_change"] is None
    assert rows["gone"]["rank_change_status"] == "became_unrated"
    assert rows["gone"]["rank_change"] is None
    assert rows["still-nr"]["rank_change_status"] == "unrated"


@pytest.mark.parametrize(
    ("slot", "from_prior", "to_prior"),
    [
        ("2026-preseason", "context", "history"),
        ("2026-preseason", "history", "context"),
        ("2026-09-08", "context", "history"),
        ("2026-09-08", "history", "context"),
    ],
)
def test_logical_publication_slots_pair_context_and_history(
    production_site_data: tuple[Path, dict[str, object]],
    slot: str,
    from_prior: str,
    to_prior: str,
) -> None:
    _, manifest = production_site_data
    current = next(
        entry
        for entry in manifest["snapshots"]
        if entry["publication_slot"] == slot and entry["prior_family"] == from_prior
    )
    counterpart = _counterpart(manifest["snapshots"], current, to_prior)
    assert counterpart["prior_family"] == to_prior
    assert counterpart["publication_slot"] == slot
    assert counterpart["snapshot_id"] != current["snapshot_id"]
    assert counterpart["distribution_path"] != current["distribution_path"]


def test_missing_logical_counterpart_keeps_current_selection(
    production_site_data: tuple[Path, dict[str, object]],
) -> None:
    _, manifest = production_site_data
    current = next(
        entry
        for entry in manifest["snapshots"]
        if entry["publication_slot"] == "2026-09-08"
        and entry["prior_family"] == "context"
    )
    entries = [
        entry
        for entry in manifest["snapshots"]
        if not (
            entry["publication_slot"] == "2026-09-08"
            and entry.get("prior_family") == "history"
        )
    ]
    assert _counterpart(entries, current, "history") == current


def test_site_data_is_byte_deterministic(tmp_path: Path) -> None:
    source = _copied_snapshot(tmp_path)
    config = _config_for(source, tmp_path)
    output = tmp_path / "data"
    build_site_data(root=tmp_path, config_path=config, output_directory=output)
    first = _hash_tree(output)
    build_site_data(root=tmp_path, config_path=config, output_directory=output)
    assert _hash_tree(output) == first


def test_distribution_artifact_contains_complete_fbs_pmfs_and_summaries(
    production_site_data: tuple[Path, dict[str, object]],
) -> None:
    output, manifest = production_site_data
    entry = next(
        item for item in manifest["snapshots"] if item["prior_family"] == "context"
    )
    distribution = json.loads(
        (output / entry["distribution_path"].removeprefix("data/")).read_text()
    )
    snapshot = json.loads(
        (output / entry["data_path"].removeprefix("data/")).read_text()
    )
    assert distribution["schema_version"] == "1.0"
    assert distribution["snapshot_id"] == entry["snapshot_id"]
    assert distribution["rank_count"] == 138
    assert set(distribution["teams"]) == {
        row["team_id"] for row in snapshot["rankings"]
    }
    team = distribution["teams"][snapshot["rankings"][0]["team_id"]]
    assert len(team["pmf"]) == distribution["rank_count"]
    assert sum(team["pmf"]) == pytest.approx(1.0, abs=1e-9)
    assert set(team["summary"]) == {
        "expected_rank",
        "median_rank",
        "modal_rank",
        "interval_50",
        "interval_80",
        "interval_95",
        "interval_widths",
        "rank_1_probability",
        "top5_probability",
        "top10_probability",
        "top25_probability",
    }


def test_performance_export_keeps_nr_after_rated_teams_and_out_of_top25(
    pinned_interim_site_data: tuple[Path, dict[str, object]],
) -> None:
    output, manifest = pinned_interim_site_data
    entry = next(
        item
        for item in manifest["snapshots"]
        if item["ranking_family"] == "performance"
        and item["publication_slot"] == "2026-sep-05"
        and item["performance_variant"] == "quality_of_play"
    )
    snapshot = json.loads(
        (output / entry["data_path"].removeprefix("data/")).read_text()
    )
    assert all(row["rated"] for row in snapshot["rankings"][:25])
    assert all(row["display_rank"] == "NR" for row in snapshot["rankings"][131:])


def test_pmf_summary_uses_established_discrete_quantiles() -> None:
    summary = site_data._pmf_summary([0.1, 0.2, 0.3, 0.2, 0.2])
    assert summary["expected_rank"] == pytest.approx(3.2)
    assert summary["median_rank"] == 3
    assert summary["modal_rank"] == 3
    assert summary["interval_50"] == [2, 4]
    assert summary["interval_80"] == [1, 5]
    assert summary["interval_95"] == [1, 5]
    assert summary["interval_widths"] == {"50": 3, "80": 5, "95": 5}


def test_exported_80_percent_interval_remains_the_ranking_interval(
    production_site_data: tuple[Path, dict[str, object]],
) -> None:
    output, manifest = production_site_data
    for entry in manifest["snapshots"]:
        snapshot = json.loads(
            (output / entry["data_path"].removeprefix("data/")).read_text()
        )
        distribution = json.loads(
            (output / entry["distribution_path"].removeprefix("data/")).read_text()
        )
        for row in snapshot["rankings"]:
            assert (
                distribution["teams"][row["team_id"]]["summary"]["interval_80"]
                == row["interval_80"]
            )


@pytest.mark.parametrize(
    "relative_source",
    [
        "data/processed/snapshots/2026/2026-preseason-context/predictive/context",
        "data/processed/snapshots/2026/2026-live-2026-09-05T23-59-59Z-context/predictive/context",
    ],
)
def test_preseason_and_in_season_distribution_exports_work(
    tmp_path: Path, relative_source: str
) -> None:
    source = _copied_snapshot(tmp_path, relative_source)
    manifest = build_site_data(
        root=tmp_path,
        config_path=_config_for(source, tmp_path),
        output_directory=tmp_path / "data",
    )
    entry = manifest["snapshots"][0]
    distribution = json.loads(
        (
            tmp_path / "data" / entry["distribution_path"].removeprefix("data/")
        ).read_text()
    )
    assert distribution["rank_count"] == 138
    assert len(distribution["teams"]) == 138


def test_team_season_source_mode_must_match_snapshot(tmp_path: Path) -> None:
    source = _copied_snapshot(tmp_path)
    path = source / "team_seasons.json"
    artifact = json.loads(path.read_text(encoding="utf-8"))
    artifact["source_mode"] = "historical_frozen"
    path.write_text(json.dumps(artifact), encoding="utf-8")
    with pytest.raises(
        SiteDataValidationError, match="provenance mismatch: source_mode"
    ):
        build_site_data(
            root=tmp_path,
            config_path=_config_for(source, tmp_path),
            output_directory=tmp_path / "data",
        )


def test_schedule_sha256_requires_producer_lowercase_hex(tmp_path: Path) -> None:
    source = _copied_snapshot(tmp_path)
    path = source / "team_seasons.json"
    artifact = json.loads(path.read_text(encoding="utf-8"))
    artifact["schedule_source"]["sha256"] = "A" * 64
    path.write_text(json.dumps(artifact), encoding="utf-8")
    with pytest.raises(SiteDataValidationError, match="schedule provenance"):
        build_site_data(
            root=tmp_path,
            config_path=_config_for(source, tmp_path),
            output_directory=tmp_path / "data",
        )


def test_context_and_history_export_distinct_distribution_artifacts(
    production_site_data: tuple[Path, dict[str, object]],
) -> None:
    output, manifest = production_site_data
    for slot in {entry["publication_slot"] for entry in manifest["snapshots"]}:
        context, history = (
            next(
                entry
                for entry in manifest["snapshots"]
                if entry["publication_slot"] == slot and entry["prior_family"] == prior
            )
            for prior in ("context", "history")
        )
        context_path = output / context["distribution_path"].removeprefix("data/")
        history_path = output / history["distribution_path"].removeprefix("data/")
        assert context_path != history_path
        assert context_path.read_bytes() != history_path.read_bytes()


def test_missing_pmf_rank_is_refused(tmp_path: Path) -> None:
    source = _copied_snapshot(tmp_path)
    path, fields, rows = _pmf_rows(source)
    team_id = rows[0]["team_id"]
    _write_pmf_rows(
        path,
        fields,
        [row for row in rows if not (row["team_id"] == team_id and row["rank"] == "1")],
    )
    with pytest.raises(SiteDataValidationError, match="missing or unexpected ranks"):
        build_site_data(
            root=tmp_path,
            config_path=_config_for(source, tmp_path),
            output_directory=tmp_path / "data",
        )


def test_duplicate_pmf_rank_is_refused(tmp_path: Path) -> None:
    source = _copied_snapshot(tmp_path)
    path, fields, rows = _pmf_rows(source)
    team_id = rows[0]["team_id"]
    next(row for row in rows if row["team_id"] == team_id and row["rank"] == "2")[
        "rank"
    ] = "1"
    _write_pmf_rows(path, fields, rows)
    with pytest.raises(SiteDataValidationError, match="duplicate PMF rank"):
        build_site_data(
            root=tmp_path,
            config_path=_config_for(source, tmp_path),
            output_directory=tmp_path / "data",
        )


def test_pmf_team_mismatch_is_refused(tmp_path: Path) -> None:
    source = _copied_snapshot(tmp_path)
    path, fields, rows = _pmf_rows(source)
    team_id = rows[0]["team_id"]
    for row in rows:
        if row["team_id"] == team_id:
            row["team_id"] = "not-a-ranking-team"
    _write_pmf_rows(path, fields, rows)
    with pytest.raises(
        SiteDataValidationError, match=f"missing PMF for FBS team {team_id}"
    ):
        build_site_data(
            root=tmp_path,
            config_path=_config_for(source, tmp_path),
            output_directory=tmp_path / "data",
        )


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("nan", "must be finite"),
        ("-0.01", "must be between 0 and 1"),
        ("1.01", "must be between 0 and 1"),
    ],
)
def test_malformed_pmf_probability_is_refused(
    tmp_path: Path, value: str, message: str
) -> None:
    source = _copied_snapshot(tmp_path)
    path, fields, rows = _pmf_rows(source)
    rows[0]["probability"] = value
    _write_pmf_rows(path, fields, rows)
    with pytest.raises(SiteDataValidationError, match=message):
        build_site_data(
            root=tmp_path,
            config_path=_config_for(source, tmp_path),
            output_directory=tmp_path / "data",
        )


def test_unnormalized_pmf_is_refused_without_renormalizing(tmp_path: Path) -> None:
    source = _copied_snapshot(tmp_path)
    path, fields, rows = _pmf_rows(source)
    rows[0]["probability"] = "0.1"
    _write_pmf_rows(path, fields, rows)
    with pytest.raises(SiteDataValidationError, match="sum to"):
        build_site_data(
            root=tmp_path,
            config_path=_config_for(source, tmp_path),
            output_directory=tmp_path / "data",
        )


BOUNDARY_WEEKLY_SOURCE = (
    "data/processed/snapshots/2026/"
    "2026-weekly-2026-10-16T13-19-09.273219Z-context-v1.4/predictive/context"
)


def _boundary_weekly_artifact(
    tmp_path: Path,
) -> tuple[Path, Path, dict[str, object], str]:
    source = _copied_snapshot(tmp_path, BOUNDARY_WEEKLY_SOURCE)
    path = source / "team_seasons.json"
    artifact = json.loads(path.read_text(encoding="utf-8"))
    teams = artifact["season_simulation"]["teams"]
    team_id = next(
        team_id
        for team_id, summary in teams.items()
        if summary.get("forecast_status") == "available"
        and summary.get("completed_wins", 0) >= 6
        and summary["threshold_probabilities"].get("wins_6_plus", 1.0) < 1.0
    )
    return source, path, artifact, team_id


def test_site_export_accepts_exact_guaranteed_threshold(tmp_path: Path) -> None:
    source, path, artifact, team_id = _boundary_weekly_artifact(tmp_path)
    artifact["season_simulation"]["teams"][team_id]["threshold_probabilities"][
        "wins_6_plus"
    ] = 1.0
    path.write_text(json.dumps(artifact), encoding="utf-8")

    manifest = build_site_data(
        root=tmp_path,
        config_path=_config_for(source, tmp_path),
        output_directory=tmp_path / "data",
    )
    exported = json.loads(
        (tmp_path / manifest["snapshots"][0]["team_seasons_path"]).read_text(
            encoding="utf-8"
        )
    )
    assert (
        exported["season_simulation"]["teams"][team_id]["threshold_probabilities"][
            "wins_6_plus"
        ]
        == 1.0
    )


def test_site_export_rejects_invalid_threshold_with_context(tmp_path: Path) -> None:
    source, path, artifact, team_id = _boundary_weekly_artifact(tmp_path)
    artifact["season_simulation"]["teams"][team_id]["threshold_probabilities"][
        "wins_6_plus"
    ] = 1.01
    path.write_text(json.dumps(artifact), encoding="utf-8")

    with pytest.raises(SiteDataValidationError) as error:
        build_site_data(
            root=tmp_path,
            config_path=_config_for(source, tmp_path),
            output_directory=tmp_path / "data",
        )
    assert f"team {team_id}" in str(error.value)
    assert "wins_6_plus=1.01" in str(error.value)
    assert "must be between 0 and 1" in str(error.value)


HASHED_WEEKLY_SOURCE = (
    "data/processed/snapshots/2026/"
    "2026-weekly-2026-09-08T11-43-00.275833Z-context-v1.3/predictive/context"
)


def test_declared_included_game_rows_hash_rejects_changed_evidence(
    tmp_path: Path,
) -> None:
    source = _copied_snapshot(tmp_path, HASHED_WEEKLY_SOURCE)
    path = source / "included_games.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    rows[0]["neutralSite"] = "false" if rows[0]["neutralSite"] == "true" else "true"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(
        SiteDataValidationError, match="included_game_rows_sha256 disagrees"
    ):
        build_site_data(
            root=tmp_path,
            config_path=_config_for(source, tmp_path),
            output_directory=tmp_path / "data",
        )


def test_declared_posterior_hash_rejects_normalized_fcs_change(tmp_path: Path) -> None:
    source = _copied_snapshot(tmp_path, HASHED_WEEKLY_SOURCE)
    with (source / "rankings.csv").open(newline="", encoding="utf-8") as handle:
        fcs_id = next(
            row["team_id"]
            for row in csv.DictReader(handle)
            if row["subdivision"].casefold() == "fcs"
        )
    path, fields, rows = _pmf_rows(source)
    fcs_rows = [row for row in rows if row["team_id"] == fcs_id]
    first, second = next(
        (first, second)
        for first in fcs_rows
        for second in fcs_rows
        if first["probability"] != second["probability"]
    )
    first["probability"], second["probability"] = (
        second["probability"],
        first["probability"],
    )
    _write_pmf_rows(path, fields, rows)
    with pytest.raises(
        SiteDataValidationError, match="posterior_pmfs_sha256 disagrees"
    ):
        build_site_data(
            root=tmp_path,
            config_path=_config_for(source, tmp_path),
            output_directory=tmp_path / "data",
        )


def test_invalid_snapshot_is_refused(tmp_path: Path) -> None:
    source = _copied_snapshot(tmp_path)
    metadata = json.loads((source / "metadata.json").read_text())
    metadata["valid"] = False
    (source / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(SiteDataValidationError, match="not valid"):
        build_site_data(
            root=tmp_path,
            config_path=_config_for(source, tmp_path),
            output_directory=tmp_path / "data",
        )


def test_lower_division_game_does_not_change_modeled_record(tmp_path: Path) -> None:
    source = _copied_snapshot(
        tmp_path,
        "data/processed/snapshots/2026/2026-live-2026-09-05T23-59-59Z-context/"
        "predictive/context",
    )
    config = _config_for(source, tmp_path)
    build_site_data(
        root=tmp_path, config_path=config, output_directory=tmp_path / "first"
    )
    snapshot_id = json.loads((source / "metadata.json").read_text())["snapshot_id"]
    first_data = json.loads(
        (tmp_path / f"first/snapshots/{snapshot_id}.json").read_text()
    )
    team = first_data["rankings"][0]
    games = source / "included_games.csv"
    with games.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
        fields = list(rows[0])
    lower_division = dict(rows[0])
    lower_division.update(
        {
            "id": "not-eligible",
            "homeId": team["team_id"],
            "homeClassification": "fbs",
            "homePoints": "99",
            "awayId": "division-ii",
            "awayClassification": "ii",
            "awayPoints": "0",
        }
    )
    rows.append(lower_division)
    with games.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    build_site_data(
        root=tmp_path, config_path=config, output_directory=tmp_path / "second"
    )
    second_data = json.loads(
        (tmp_path / f"second/snapshots/{snapshot_id}.json").read_text()
    )
    assert second_data["rankings"][0]["record"] == team["record"]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("display_rank", "1", "duplicate or invalid FBS display rank"),
        ("top25_probability", "1.1", "must be between 0 and 1"),
    ],
)
def test_malformed_ranking_values_are_refused(
    tmp_path: Path, field: str, value: str, message: str
) -> None:
    source = _copied_snapshot(tmp_path)
    rankings = source / "rankings.csv"
    with rankings.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
        fields = list(rows[0])
    rows[1][field] = value
    with rankings.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(SiteDataValidationError, match=message):
        build_site_data(
            root=tmp_path,
            config_path=_config_for(source, tmp_path),
            output_directory=tmp_path / "data",
        )


def test_unsupported_snapshot_schema_is_refused(tmp_path: Path) -> None:
    source = _copied_snapshot(tmp_path)
    metadata_path = source / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["schema_version"] = "999.0"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(SiteDataValidationError, match="unsupported snapshot schema"):
        build_site_data(
            root=tmp_path,
            config_path=_config_for(source, tmp_path),
            output_directory=tmp_path / "data",
        )


def test_unknown_ranking_family_is_refused(tmp_path: Path) -> None:
    source = _copied_snapshot(tmp_path)
    metadata_path = source / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["ranking_family"] = "unknown"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(SiteDataValidationError, match="unsupported ranking family"):
        build_site_data(
            root=tmp_path,
            config_path=_config_for(source, tmp_path),
            output_directory=tmp_path / "data",
        )


def test_registered_published_families_drive_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _copied_snapshot(tmp_path)
    metadata_path = source / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["ranking_family"] = "resume"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    monkeypatch.setitem(site_data.RANKING_FAMILIES, "resume", {"label": "Résumé"})
    manifest = build_site_data(
        root=tmp_path,
        config_path=_config_for(source, tmp_path),
        output_directory=tmp_path / "data",
    )
    assert manifest["ranking_families"] == [{"id": "resume", "label": "Résumé"}]


def test_site_builder_has_no_model_import_path() -> None:
    source = (ROOT / "src/gippyrank/site_data.py").read_text(encoding="utf-8")
    assert "gippyrank.posterior" not in source
    assert "gippyrank.preseason" not in source


def test_site_uses_base_safe_relative_paths() -> None:
    index = (ROOT / "site/index.html").read_text(encoding="utf-8")
    app = (ROOT / "site/assets/app.js").read_text(encoding="utf-8")
    site_data = (ROOT / "site/assets/site-data.js").read_text(encoding="utf-8")
    assert 'href="./assets/style.css"' in index
    assert 'src="./assets/app.js"' in index
    assert 'fetch("./data/manifest.json")' in app
    assert "fetchSiteData(entry.distribution_path," in app
    assert "fetch(`./${path}`)" in site_data
    assert "distributionCache" in app
    assert "selectedEntry()?.snapshot_id !== entry.snapshot_id" in app
    assert "publication_slot" in app
    assert "publication_status" in app
    assert "rank_change_accessible" in app
    assert "Change vs" in app
    assert "rank-change-inline" in app
    assert "staying on" in app
    assert 'state.family === "performance"' in app
    assert "No eligible games played" in app


def test_rankings_header_is_compact_and_links_to_existing_about_disclosure() -> None:
    index = (ROOT / "site/index.html").read_text(encoding="utf-8")
    app = (ROOT / "site/assets/app.js").read_text(encoding="utf-8")

    assert "<title>GippyRank4</title>" in index
    assert 'aria-label="GippyRank4 home">GippyRank4</a>' in index
    assert '<details id="about-rankings" class="about-rankings">' in index
    assert "<summary>About these rankings</summary>" in index
    assert '<section class="intro"' not in index
    assert "GippyRank 4.0" not in index
    assert "College football rankings, built from the games." not in index
    assert "Expected rank and an 80% interval for every team." not in index
    assert "aboutRankings.open = true" in app


def test_bare_rankings_url_defaults_to_a_published_season() -> None:
    """Keep the dependency-free site bootstrap safe when the URL has no query."""
    app = (ROOT / "site/assets/app.js").read_text(encoding="utf-8")
    manifest = json.loads(
        (ROOT / "site/data/manifest.json").read_text(encoding="utf-8")
    )
    assert 'pageParams.has("season") ? Number(pageParams.get("season")) : null' in app
    assert "Number.isSafeInteger(requestedSeason) && requestedSeason > 0" in app
    assert "if (!seasons.includes(state.season)) state.season = seasons[0];" in app
    assert manifest["seasons"]
    assert manifest["default_publication_slot"] in {
        entry["publication_slot"] for entry in manifest["snapshots"]
    }


def test_uncertainty_copy_uses_central_interval_language() -> None:
    app = (ROOT / "site/assets/app.js").read_text(encoding="utf-8")
    assert "The central 50% interval spans" in app
    assert "The central 80% interval spans" in app
    assert "The central 95% interval spans" in app
    assert "Half of the posterior lies between" not in app
    assert "80% lies between" not in app
    assert "95% lies between" not in app


def test_percentage_formatter_preserves_nonzero_and_noncertainty_distinctions() -> None:
    """Rankings deliberately retain finer tails through the shared formatter."""
    app = (ROOT / "site/assets/app.js").read_text(encoding="utf-8")
    probability = (ROOT / "site/assets/probability.js").read_text(encoding="utf-8")
    assert 'import { rankingPercentage as percentage } from "./probability.js";' in app
    assert 'if (percent === 100) return "100%";' in probability
    assert 'if (percent < 0.01) return "<0.01%";' in probability
    assert 'if (percent >= 99.95) return "<100%";' in probability
    assert "if (percent < 10 || percent >= 95)" in probability


def _assert_performance_backfill_coverage(
    manifest: dict[str, object], audit: dict[str, object], *, config_path: Path = CONFIG
) -> None:
    snapshots = manifest["snapshots"]
    public_eligible_slots = {
        entry["publication_slot"]
        for entry in snapshots
        if entry.get("prior_family") == "context"
        and entry["snapshot_type"] != "preseason"
    }
    variants = ("quality_of_play", "quality_of_record")
    variant_snapshots: dict[str, dict[str, dict[str, object]]] = {
        variant: {} for variant in variants
    }
    for entry in snapshots:
        variant = entry.get("performance_variant")
        if variant not in variant_snapshots:
            continue
        slot = entry["publication_slot"]
        assert slot not in variant_snapshots[variant], (
            f"duplicate {variant} snapshot for publication slot {slot}"
        )
        variant_snapshots[variant][slot] = entry

    plays = set(variant_snapshots["quality_of_play"])
    records = set(variant_snapshots["quality_of_record"])
    assert plays == public_eligible_slots, (
        "Quality of Play coverage must match retained public slots"
    )
    assert records == public_eligible_slots, (
        "Quality of Record coverage must match retained public slots"
    )

    config = json.loads(config_path.read_text(encoding="utf-8"))
    configured_eligible_slots: set[str] = set()
    source_by_snapshot_id: dict[str, Path] = {}
    for configured in config["snapshots"]:
        source = ROOT / configured["source"]
        metadata = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
        if (
            metadata.get("ranking_family") == "predictive"
            and metadata.get("prior_family") == "context"
            and metadata.get("snapshot_type") != "preseason"
        ):
            configured_eligible_slots.add(configured["publication_slot"])
        source_by_snapshot_id[metadata["snapshot_id"]] = source

    publications = audit["publications"]
    audited_slots = {publication["publication_slot"] for publication in publications}
    blocked = {blocker.split(" / ", 1)[0] for blocker in audit["blockers"]}
    historical_slots = audited_slots | blocked
    assert len(audited_slots) == len(publications), (
        "historical backfill audit contains duplicate publication slots"
    )
    assert not audited_slots & blocked, (
        "historical publication cannot be both backfilled and blocked"
    )
    # The one-time backfill's population is frozen independently of the live
    # publication config, which continues to grow as new rankings are published.
    frozen_slots = json.loads(
        (ROOT / "tests/fixtures/performance_backfill_slots.json").read_text()
    )
    assert len(frozen_slots) == len(set(frozen_slots))
    assert historical_slots == set(frozen_slots), (
        "historical backfill audit must cover its frozen publication slots"
    )
    assert historical_slots <= configured_eligible_slots, (
        "historical backfill source slots must remain configured"
    )
    assert len(historical_slots) == audit["eligible_publication_count"], (
        "historical eligible publication count does not match audit scope"
    )
    assert len(audited_slots) == audit["publication_count"], (
        "historical publication count does not match audit"
    )
    assert len(blocked) == audit["blocked_publication_count"], (
        "historical blocked publication count does not match audit"
    )
    assert not records & blocked
    assert audit["status"] == "complete"
    assert not blocked

    for publication in publications:
        slot = publication["publication_slot"]
        audited_variants = publication.get("variants", {})
        for variant in variants:
            assert variant in audited_variants, (
                f"historical audit is missing {variant} artifact for {slot}"
            )
            audited_artifact = audited_variants[variant]
            source = source_by_snapshot_id.get(audited_artifact.get("snapshot_id"))
            assert source is not None, (
                f"historical {variant} artifact is missing for {slot}"
            )
            assert source.is_dir(), f"historical {variant} bundle is missing for {slot}"
            for filename, digest_field in (
                ("posterior_pmfs.csv", "pmf_file_sha256"),
                ("rankings.csv", "rankings_sha256"),
            ):
                assert (
                    hashlib.sha256((source / filename).read_bytes()).hexdigest()
                    == (audited_artifact[digest_field])
                ), f"historical {variant} source hash does not match audit for {slot}"
            published_artifact = variant_snapshots[variant].get(slot)
            if slot in public_eligible_slots:
                assert published_artifact is not None, (
                    f"historical public {variant} artifact is missing for {slot}"
                )
                assert published_artifact["snapshot_id"] == audited_artifact.get(
                    "snapshot_id"
                ), (
                    f"historical public {variant} artifact does not match audit for {slot}"
                )
            else:
                assert published_artifact is None, (
                    f"retired {variant} artifact remains in the public inventory for {slot}"
                )
            for digest_field in ("pmf_file_sha256", "rankings_sha256"):
                digest = audited_artifact.get(digest_field)
                assert (
                    isinstance(digest, str)
                    and len(digest) == 64
                    and all(character in "0123456789abcdef" for character in digest)
                ), (
                    f"historical {variant} artifact has invalid {digest_field} for {slot}"
                )


def test_every_historical_performance_slot_is_backfilled_or_explicitly_blocked(
    production_site_data: tuple[Path, dict[str, object]],
) -> None:
    _, manifest = production_site_data
    audit = json.loads(
        (ROOT / "data/processed/quality_of_record_backfill/manifest.json").read_text()
    )
    _assert_performance_backfill_coverage(manifest, audit)


def test_new_publication_does_not_invalidate_historical_backfill_audit(
    production_site_data: tuple[Path, dict[str, object]],
    tmp_path: Path,
) -> None:
    _, manifest = production_site_data
    audit = json.loads(
        (ROOT / "data/processed/quality_of_record_backfill/manifest.json").read_text()
    )
    eligible_snapshot = next(
        entry
        for entry in manifest["snapshots"]
        if entry.get("prior_family") == "context"
        and entry["snapshot_type"] != "preseason"
    )
    source_slot = eligible_snapshot["publication_slot"]
    new_slot = "issue-228-new-publication"
    new_snapshots = [
        {
            **eligible_snapshot,
            "publication_slot": new_slot,
            "snapshot_id": f"{eligible_snapshot['snapshot_id']}-issue-228",
        }
    ]
    for variant in ("quality_of_play", "quality_of_record"):
        source = next(
            entry
            for entry in manifest["snapshots"]
            if entry.get("performance_variant") == variant
            and entry["publication_slot"] == source_slot
        )
        new_snapshots.append(
            {
                **source,
                "publication_slot": new_slot,
                "snapshot_id": f"{source['snapshot_id']}-issue-228",
            }
        )
    manifest_with_new_publication = {
        **manifest,
        "snapshots": [*manifest["snapshots"], *new_snapshots],
    }

    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    configured_context = next(
        entry
        for entry in config["snapshots"]
        if entry["publication_slot"] == source_slot
        and json.loads((ROOT / entry["source"] / "metadata.json").read_text()).get(
            "ranking_family"
        )
        == "predictive"
        and json.loads((ROOT / entry["source"] / "metadata.json").read_text()).get(
            "prior_family"
        )
        == "context"
    )
    config["snapshots"].append({**configured_context, "publication_slot": new_slot})
    config_path = tmp_path / "publish_config.json"
    config_path.write_text(json.dumps(config))
    _assert_performance_backfill_coverage(
        manifest_with_new_publication, audit, config_path=config_path
    )

    # Even a publication outside the historical audit must have both variants.
    manifest_with_new_publication["snapshots"].pop()
    with pytest.raises(AssertionError, match="Quality of Record coverage"):
        _assert_performance_backfill_coverage(
            manifest_with_new_publication, audit, config_path=config_path
        )


def test_historical_backfill_cannot_omit_a_slot(
    production_site_data: tuple[Path, dict[str, object]],
) -> None:
    _, manifest = production_site_data
    audit = json.loads(
        (ROOT / "data/processed/quality_of_record_backfill/manifest.json").read_text()
    )
    audit["publications"].pop()
    audit["publication_count"] -= 1
    audit["eligible_publication_count"] -= 1
    with pytest.raises(AssertionError, match="frozen publication slots"):
        _assert_performance_backfill_coverage(manifest, audit)


def test_missing_quality_of_record_coverage_fails_validation(
    production_site_data: tuple[Path, dict[str, object]],
) -> None:
    _, manifest = production_site_data
    audit = json.loads(
        (ROOT / "data/processed/quality_of_record_backfill/manifest.json").read_text()
    )
    missing_slot = next(
        entry["publication_slot"]
        for entry in manifest["snapshots"]
        if entry.get("performance_variant") == "quality_of_record"
    )
    manifest_without_record = {
        **manifest,
        "snapshots": [
            entry
            for entry in manifest["snapshots"]
            if not (
                entry.get("performance_variant") == "quality_of_record"
                and entry["publication_slot"] == missing_slot
            )
        ],
    }

    with pytest.raises(AssertionError, match="Quality of Record coverage"):
        _assert_performance_backfill_coverage(manifest_without_record, audit)


@pytest.mark.parametrize("failure", ["missing", "inconsistent"])
def test_historical_backfill_artifact_must_match_audit(
    production_site_data: tuple[Path, dict[str, object]],
    failure: str,
) -> None:
    _, manifest = production_site_data
    audit = json.loads(
        (ROOT / "data/processed/quality_of_record_backfill/manifest.json").read_text()
    )
    historical_slot = audit["publications"][0]["publication_slot"]
    if failure == "missing":
        audit = {
            **audit,
            "publications": [
                {
                    **publication,
                    "variants": {
                        variant: artifact
                        for variant, artifact in publication["variants"].items()
                        if variant != "quality_of_record"
                    },
                }
                if publication["publication_slot"] == historical_slot
                else publication
                for publication in audit["publications"]
            ],
        }
    else:
        audit = {
            **audit,
            "publications": [
                {
                    **publication,
                    "variants": {
                        **publication["variants"],
                        "quality_of_record": {
                            **publication["variants"]["quality_of_record"],
                            "snapshot_id": "inconsistent-historical-artifact",
                        },
                    },
                }
                if publication["publication_slot"] == historical_slot
                else publication
                for publication in audit["publications"]
            ],
        }

    with pytest.raises(AssertionError, match="historical .*quality_of_record artifact"):
        _assert_performance_backfill_coverage(manifest, audit)


def test_publication_export_matches_all_retained_artifacts(
    production_site_data: tuple[Path, dict[str, object]],
) -> None:
    data, manifest = production_site_data
    export = data.with_name(f"{data.name}-api")
    inventory = json.loads((export / "publications.json").read_bytes())
    entries = inventory["publications"]
    assert inventory["default_season"] == manifest["seasons"][0]
    assert inventory["default_publication_slot"] == manifest["default_publication_slot"]
    assert {
        (entry["ranking_family"], entry["ranking_variant"]) for entry in entries
    } == {
        ("predictive", "context"),
        ("predictive", "history"),
        *(
            (family, variant)
            for family in ("performance", "priorless")
            for variant in (
                "quality_of_play",
                "quality_of_record",
                "quality_of_results",
            )
        ),
    }
    assert [entry["snapshot_id"] for entry in entries] == [
        item["snapshot_id"] for item in manifest["snapshots"]
    ]

    expected_files = {"publications.json"}
    by_id = {entry["snapshot_id"]: entry for entry in entries}
    saw_missing_prediction = False
    saw_prediction = False
    saw_final = False
    for entry, source in zip(entries, manifest["snapshots"], strict=True):
        for field in (
            "season",
            "ranking_family",
            "publication_slot",
            "publication_status",
            "display_label",
            "comparison_snapshot_id",
            "comparison_display_label",
        ):
            assert entry.get(field) == source.get(field)
        cutoff = source["effective_cutoff"]
        if cutoff is None:
            assert entry["effective_cutoff"] is None
        else:
            assert datetime.fromisoformat(
                entry["effective_cutoff"]
            ) == datetime.fromisoformat(cutoff)

        path = entry["rankings_path"]
        expected_files.add(path)
        rankings = json.loads((export / path).read_bytes())
        published = json.loads(
            (data / source["data_path"].removeprefix("data/")).read_bytes()
        )
        assert rankings["snapshot_id"] == source["snapshot_id"]
        assert len(rankings["rankings"]) == source["rank_count"]
        for row, raw in zip(rankings["rankings"], published["rankings"], strict=True):
            for field in (
                "team_id",
                "team_name",
                "conference",
                "record",
                "display_rank",
                "rated",
                "expected_rank",
                "median_rank",
                "interval_50",
                "interval_80",
                "interval_95",
                "top5_probability",
                "top10_probability",
                "top25_probability",
                "previous_official_rank",
                "rank_change",
                "rank_change_status",
            ):
                assert row[field] == raw.get(field)
            assert "pmf" not in row

        if entry["ranking_family"] != "predictive":
            partner = by_id[entry["predictive_snapshot_id"]]
            assert (partner["ranking_family"], partner["ranking_variant"]) == (
                "predictive",
                "context",
            )
            assert partner["publication_slot"] == entry["publication_slot"]
            assert "prediction_weeks" not in entry
            continue

        assert entry["predictive_snapshot_id"] == entry["snapshot_id"]
        weekly = json.loads(
            (data / source["week_games_path"].removeprefix("data/")).read_bytes()
        )
        assert set(entry["prediction_weeks"]) == {
            week["key"] for week in weekly["weeks"]
        }
        for week in weekly["weeks"]:
            path = entry["prediction_weeks"][week["key"]]
            expected_files.add(path)
            table = json.loads((export / path).read_bytes())
            assert table["week"] == week["key"]
            assert table["snapshot_id"] == entry["snapshot_id"]
            for game, raw in zip(table["games"], week["games"], strict=True):
                for field in (
                    "game_id",
                    "week",
                    "date_display_mode",
                    "neutral_site",
                    "state",
                    "score",
                ):
                    assert game[field] == raw[field]
                for side in ("home_team", "away_team"):
                    assert game[side] == {
                        k: raw[side][k] for k in ("team_id", "team_name")
                    }
                if raw["date"] is None:
                    assert game["date"] is None
                else:
                    assert datetime.fromisoformat(
                        game["date"]
                    ) == datetime.fromisoformat(raw["date"])
                raw_prediction = weekly["future_predictions"].get(
                    raw["future_prediction_id"]
                )
                if raw_prediction is None:
                    assert game["prediction"] is None
                    saw_missing_prediction |= game["state"] == "future"
                else:
                    saw_prediction = True
                    for field in (
                        "expected_home_margin",
                        "median_home_margin",
                        "home_win_probability",
                        "away_win_probability",
                        "tie_probability",
                        "margin_interval_50",
                        "margin_interval_80",
                        "margin_interval_95",
                    ):
                        assert game["prediction"][field] == raw_prediction[field]
                    assert "display_distribution" not in game["prediction"]
                saw_final |= game["score"] is not None
    assert saw_prediction and saw_missing_prediction and saw_final
    assert {
        path.relative_to(export).as_posix() for path in export.rglob("*.json")
    } == expected_files
    assert manifest["publication_export"]["resource_count"] == len(expected_files)
