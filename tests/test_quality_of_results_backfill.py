from __future__ import annotations

import csv
import gzip
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from test_performance_variants import _publish
from test_quality_of_record import _context_snapshot

from gippyrank import quality_of_results_backfill, quality_of_results_snapshot
from gippyrank.performance_snapshot import PerformanceSnapshotValidationError, _pmfs
from gippyrank.posterior.snapshots import Snapshot, sha256
from gippyrank.quality_of_results import QUALITY_OF_RESULTS_V1
from gippyrank.quality_of_results_backfill import (
    ResultsBackfillError,
    backfill_quality_of_results,
)
from gippyrank.quality_of_results_snapshot import (
    build_quality_of_results_snapshot,
    validate_quality_of_results_against_context,
)
from gippyrank.research.issue_265_real_seasons import parity, validate_pmfs
from gippyrank.site_data import PublishedSnapshot, _retained_publications


def test_retention_inventory_includes_pinned_and_new_interims() -> None:
    items = [
        PublishedSnapshot(Path(str(i)), str(i), str(i), status, i, pinned)
        for i, (status, pinned) in enumerate(
            [
                ("temporary", False),
                ("temporary", True),
                ("official", False),
                ("temporary", False),
            ]
        )
    ]
    retained, retired = _retained_publications(
        items, {item.source: {"season": 2026} for item in items}
    )
    assert [item.publication_slot for item in retained] == ["1", "2", "3"]
    assert [item.publication_slot for item in retired] == ["0"]


def _build_v1(
    context: Snapshot, root: Path, monkeypatch: pytest.MonkeyPatch
) -> Snapshot:
    with monkeypatch.context() as versions:
        versions.setattr(
            quality_of_results_snapshot,
            "CURRENT_QUALITY_OF_RESULTS",
            QUALITY_OF_RESULTS_V1,
        )
        versions.setattr(
            quality_of_results_snapshot,
            "QUALITY_OF_RESULTS_DIRECTORY",
            "quality_of_results",
        )
        return build_quality_of_results_snapshot(context, root=root)


def test_backfill_replaces_registered_v1_and_is_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = _context_snapshot(tmp_path)
    legacy = _build_v1(context, tmp_path, monkeypatch)
    validate_quality_of_results_against_context(context, legacy, root=tmp_path)
    with pytest.raises(
        PerformanceSnapshotValidationError,
        match="Publication requires quality_of_results_v2",
    ):
        validate_quality_of_results_against_context(
            context, legacy, root=tmp_path, require_current=True
        )
    _publish(tmp_path, [context, legacy])
    config = tmp_path / "site/publish_config.json"
    old_config = json.loads(config.read_text())
    original = {
        p: p.read_bytes()
        for snapshot in (context, legacy)
        for p in snapshot.directory.iterdir()
        if p.is_file()
    }
    first = backfill_quality_of_results(root=tmp_path)
    assert first["run_generated_count"] == 1
    assert first["publications"][0]["margin_weight"] == 0.25
    assert first["publications"][0]["model"] == "quality_of_results_v2"
    old_config["snapshots"][1]["source"] += "_v2"
    assert json.loads(config.read_text()) == old_config
    manifest = tmp_path / "data/processed/quality_of_results_backfill/manifest.json"
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    second = backfill_quality_of_results(root=tmp_path)
    assert second["run_generated_count"] == 0
    assert second["run_reused_count"] == 1
    assert all(p.read_bytes() == value for p, value in {**before, **original}.items())
    assert len(json.loads(config.read_text())["snapshots"]) == 2
    assert json.loads(manifest.read_text())["status"] == "complete"


def test_unregistered_existing_result_is_reused_and_invalid_fails(
    tmp_path: Path,
) -> None:
    context = _context_snapshot(tmp_path)
    result = build_quality_of_results_snapshot(context, root=tmp_path)
    before = {p: p.read_bytes() for p in result.directory.iterdir()}
    _publish(tmp_path, [context])
    report = backfill_quality_of_results(root=tmp_path)
    assert report["run_reused_count"] == 1
    assert all(p.read_bytes() == contents for p, contents in before.items())
    config = tmp_path / "site/publish_config.json"
    config_before = config.read_bytes()
    (result.directory / "rankings.csv").write_text("corrupt")
    with pytest.raises(ResultsBackfillError, match="2026-one"):
        backfill_quality_of_results(root=tmp_path)
    assert config.read_bytes() == config_before


def test_missing_context_evidence_blocks_registration(tmp_path: Path) -> None:
    context = _context_snapshot(tmp_path)
    _publish(tmp_path, [context])
    config = tmp_path / "site/publish_config.json"
    original = config.read_bytes()
    (context.directory / "included_games.csv").unlink()
    with pytest.raises(ResultsBackfillError, match="2026-one"):
        backfill_quality_of_results(root=tmp_path)
    assert config.read_bytes() == original
    manifest = json.loads(
        (
            tmp_path / "data/processed/quality_of_results_backfill/manifest.json"
        ).read_text()
    )
    assert manifest["blocked_publication_count"] == 1


@pytest.mark.parametrize("edit_during", ["inference", "copy"])
def test_backfill_preserves_concurrent_publication_config_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edit_during: str
) -> None:
    context = _context_snapshot(tmp_path)
    legacy = _build_v1(context, tmp_path, monkeypatch)
    _publish(tmp_path, [context, legacy])
    config_path = tmp_path / "site/publish_config.json"
    edited = json.loads(config_path.read_bytes())
    edited["publication_slots"][0]["pinned"] = True

    def build_and_edit(*args, **kwargs):
        result = build_quality_of_results_snapshot(*args, **kwargs)
        config_path.write_text(json.dumps(edited), encoding="utf-8")
        return result

    copytree = shutil.copytree

    def copy_and_edit(*args, **kwargs):
        result = copytree(*args, **kwargs)
        config_path.write_text(json.dumps(edited), encoding="utf-8")
        return result

    with monkeypatch.context() as concurrent:
        if edit_during == "inference":
            concurrent.setattr(
                quality_of_results_backfill,
                "build_quality_of_results_snapshot",
                build_and_edit,
            )
        else:
            concurrent.setattr(shutil, "copytree", copy_and_edit)
        with pytest.raises(ResultsBackfillError, match="configuration changed"):
            backfill_quality_of_results(root=tmp_path)
    assert json.loads(config_path.read_bytes()) == edited
    assert not (
        tmp_path / "data/processed/quality_of_results_backfill/manifest.json"
    ).exists()

    retry = backfill_quality_of_results(root=tmp_path)
    assert retry["run_generated_count"] == (1 if edit_during == "inference" else 0)
    updated = json.loads(config_path.read_bytes())
    assert updated["publication_slots"] == edited["publication_slots"]
    assert updated["snapshots"][-1]["source"].endswith("/quality_of_results_v2")


def test_published_results_match_frozen_issue_242_references() -> None:
    root = Path(__file__).resolve().parents[1]
    research = root / "data/research/issue_242_quality_of_results"
    frozen = json.loads((research / "manifest.json").read_text())
    references = {
        item["publication_slot"]: item for item in frozen["posterior_pmf_artifacts"]
    }
    ranking_path = research / "rankings.csv"
    assert sha256(ranking_path) == frozen["output_sha256"]["rankings.csv"]
    with ranking_path.open(newline="") as handle:
        rankings = [
            row for row in csv.DictReader(handle) if row["margin_weight"] == "0.25"
        ]
    for source in frozen["snapshots"]:
        slot = source["publication_slot"]
        context = root / source["context_source"]
        directory = context.parents[1] / "performance/quality_of_results_v2"
        metadata = json.loads((directory / "metadata.json").read_text())
        diagnostics = json.loads((directory / "diagnostics.json").read_text())
        assert metadata["source_context_snapshot_id"] == source["context_snapshot_id"]
        assert (
            metadata["source_context_metadata_sha256"]
            == source["context_metadata_sha256"]
        )
        for field in (
            "included_game_count",
            "included_game_rows_sha256",
            "included_game_ids_sha256",
            "historical_likelihood_sha256",
            "prior_artifact_sha256",
            "posterior_inference_configuration",
        ):
            assert metadata[field] == source[field], (slot, field)
        actual = _pmfs(directory / "posterior_pmfs.csv")
        path = research / references[slot]["path"]
        assert sha256(path) == references[slot]["sha256"]
        with gzip.open(path, "rt", newline="") as handle:
            rows = [
                row for row in csv.DictReader(handle) if row["margin_weight"] == "0.25"
            ]
        reference = _pmfs_from_research_rows(rows)
        validate_pmfs(reference, {team: len(pmf) for team, pmf in actual.items()})
        counts = {
            row["team_id"]: int(row["eligible_games"])
            for row in rankings
            if row["publication_slot"] == slot
        }
        assert counts == {
            team: diagnostics["eligible_game_counts"][team] for team in actual
        }
        result = parity(actual, reference, counts)
        assert result["passed"], (slot, result)


def _pmfs_from_research_rows(rows: list[dict[str, str]]) -> dict[str, np.ndarray]:
    cells: dict[str, dict[int, float]] = {}
    for row in rows:
        cells.setdefault(row["team_id"], {})[int(row["rank"])] = float(
            row["probability"]
        )
    return {
        team: np.array([ranks[rank] for rank in range(1, len(ranks) + 1)])
        for team, ranks in cells.items()
    }


@pytest.mark.parametrize("migrating", [False, True])
def test_blocked_slot_does_not_register_other_staged_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, migrating: bool
) -> None:
    context = _context_snapshot(tmp_path)
    blocked_path = tmp_path / "blocked-context"
    shutil.copytree(context.directory, blocked_path)
    metadata = {**context.metadata, "snapshot_id": "2026-blocked-context"}
    (blocked_path / "metadata.json").write_text(json.dumps(metadata))
    (blocked_path / "included_games.csv").unlink()
    blocked = Snapshot(metadata["snapshot_id"], blocked_path, metadata)
    snapshots = [context, blocked]
    if migrating:
        snapshots.append(_build_v1(context, tmp_path, monkeypatch))
    _publish(tmp_path, snapshots)
    config_path = tmp_path / "site/publish_config.json"
    config = json.loads(config_path.read_text())
    config["publication_slots"][0]["status"] = "official"
    config["publication_slots"].append({"id": "2026-two", "status": "official"})
    config["snapshots"][1]["publication_slot"] = "2026-two"
    config_path.write_text(json.dumps(config))
    original = config_path.read_bytes()
    with pytest.raises(ResultsBackfillError, match="2026-two"):
        backfill_quality_of_results(root=tmp_path)
    assert config_path.read_bytes() == original
    assert not list(tmp_path.glob("**/quality_of_results_v2/metadata.json"))
    if migrating:
        with pytest.raises(ResultsBackfillError, match="2026-two"):
            backfill_quality_of_results(root=tmp_path, allow_blocked=True)
        assert config_path.read_bytes() == original
        return
    report = backfill_quality_of_results(root=tmp_path, allow_blocked=True)
    assert report["status"] == "blocked"
    assert report["publication_count"] == report["blocked_publication_count"] == 1
    assert len(json.loads(config_path.read_text())["snapshots"]) == 3


def test_published_results_follow_audit_and_official_chronology() -> None:
    root = Path(__file__).resolve().parents[1]
    audit = json.loads(
        (root / "data/processed/quality_of_results_backfill/manifest.json").read_text()
    )
    manifest = json.loads((root / "site/data/manifest.json").read_text())
    audited_ids = {entry["snapshot_id"] for entry in audit["publications"]}
    results = [
        entry
        for entry in manifest["snapshots"]
        if entry.get("performance_variant") == "quality_of_results"
        and entry["snapshot_id"] in audited_ids
    ]
    assert all(
        entry["model"] == "quality_of_results_v2"
        and entry["model_version"] == "2.0"
        and entry["margin_weight"] == 0.25
        for entry in manifest["snapshots"]
        if entry.get("performance_variant") == "quality_of_results"
    )
    assert [entry["snapshot_id"] for entry in results] == [
        entry["snapshot_id"] for entry in audit["publications"]
    ]
    previous: dict[int, str] = {}
    for entry, record in zip(results, audit["publications"], strict=True):
        assert entry["publication_slot"] == record["publication_slot"]
        assert entry["publication_status"] == record["publication_status"]
        assert entry["margin_weight"] == 0.25
        assert entry["comparison_snapshot_id"] == previous.get(entry["season"])
        assert (root / "site" / entry["data_path"]).is_file()
        if entry["publication_status"] == "official":
            previous[entry["season"]] = entry["snapshot_id"]
    assert not {"2026-09-06", "2026-09-07"} & {
        entry["publication_slot"] for entry in manifest["snapshots"]
    }
