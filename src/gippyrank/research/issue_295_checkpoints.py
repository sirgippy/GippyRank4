"""Load matched ranking inputs from the #192 panel and a published 2026 slot."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from gippyrank.artifact_hashes import included_game_rows_sha256
from gippyrank.performance_snapshot import (
    _pmfs,
    strip_context_prior,
    validate_context_source,
    validate_performance_against_context,
)
from gippyrank.performance_v1 import evidence_counts, uniform_pmf
from gippyrank.posterior.engine import Game, LikelihoodV1, Team
from gippyrank.posterior.snapshots import (
    Snapshot,
    _game_from_included_row,
    _load_frozen_evidence,
    _read_included_game_rows,
    _source_inference_configuration,
    load_pinned_likelihood,
    load_teams,
)
from gippyrank.quality_of_record_snapshot import _load_source_likelihood
from gippyrank.research.issue_201_prebowl_forecast import (
    RESULT_AVAILABILITY_LAG,
    SEASONS,
    sha256_file,
    sha256_json,
)
from gippyrank.research.issue_295_neutral import checked_hash, read_json, read_jsonl

FROZEN_SOURCES = Path("config/issue_295_frozen_sources.json")
RANKING_CHECKPOINTS = tuple(range(1, 8))
LIKELIHOOD_PATH = Path("data/processed/posterior/historical_likelihood_v1.json")

# The canonical row fields in the #192 checkpoint digest.
FROZEN_GAME_FIELDS = (
    "id",
    "season",
    "startDate",
    "homeId",
    "homeTeam",
    "homeClassification",
    "homePoints",
    "awayId",
    "awayTeam",
    "awayClassification",
    "awayPoints",
    "neutralSite",
)


@dataclass(frozen=True)
class Checkpoint:
    season: int
    name: str
    cutoff: str
    teams: list[Team]
    games: list[Game]
    conferences: dict[str, str]
    reference_pmfs: dict[str, dict[str, np.ndarray]]
    likelihood: LikelihoodV1
    configuration: dict[str, Any]
    provenance: dict[str, Any]

    @property
    def key(self) -> dict[str, Any]:
        return {"season": self.season, "checkpoint": self.name, "cutoff": self.cutoff}


def conference_labels(rows: list[dict[str, Any]]) -> dict[str, str]:
    """Use modal recorded affiliation over the season, with lexical tie breaking."""
    by_team = defaultdict(Counter)
    for row in rows:
        for side in ("home", "away"):
            label = str(row.get(f"{side}Conference") or "").strip()
            if label:
                by_team[str(row[f"{side}Id"])][label] += 1
    return {
        team_id: min(labels, key=lambda label: (-labels[label], label))
        for team_id, labels in by_team.items()
    }


def historical_games(
    checkpoint: dict[str, Any], raw_games: dict[str, dict[str, Any]]
) -> list[Game]:
    ids = checkpoint["included_game_ids"]
    if (
        len(ids) != checkpoint["included_game_count"]
        or len(set(ids)) != len(ids)
        or sha256_json(ids) != checkpoint["included_game_ids_sha256"]
    ):
        raise ValueError("frozen #192 game IDs are inconsistent")
    rows = [
        {field: str(raw_games[game_id].get(field, "")) for field in FROZEN_GAME_FIELDS}
        for game_id in ids
    ]
    if sha256_json(rows) != checkpoint["included_game_rows_sha256"]:
        raise ValueError(
            "reconstructed rows differ from the frozen #192 evidence digest"
        )
    boundary = datetime.fromisoformat(checkpoint["cutoff"]) - RESULT_AVAILABILITY_LAG
    if any(
        datetime.fromisoformat(row["startDate"]) > boundary
        or row["season"] != str(checkpoint["season"])
        for row in rows
    ):
        raise ValueError("historical game evidence crosses the frozen cutoff")
    return [_game_from_included_row(row) for row in rows]


def quality_of_play(
    teams: list[Team], context: dict[str, np.ndarray], games: list[Game]
) -> dict[str, np.ndarray]:
    counts = evidence_counts(teams, games)
    return {
        team.team_id: (
            strip_context_prior(context[team.team_id], team.prior)
            if counts[team.team_id]
            else uniform_pmf(len(team.prior))
        )
        for team in teams
        if team.subdivision == "fbs"
    }


def load_historical(
    root: Path, game_root: Path
) -> tuple[list[Checkpoint], dict[str, Any]]:
    source = root / "data/processed/context_incremental_information"
    manifest_path = source / "manifest.json"
    manifest = read_json(manifest_path)
    if manifest["study"] != "issue-192-context-incremental-information":
        raise ValueError("wrong #192 ranking source")
    records = {
        name: checked_hash(source / name, manifest["output_sha256"][name])
        for name in ("inference_panel.jsonl.gz", "evidence.json")
    }
    likelihood_path = root / LIKELIHOOD_PATH
    likelihood = load_pinned_likelihood(likelihood_path)
    likelihood_hash = sha256_file(likelihood_path)
    panel = defaultdict(list)
    for row in read_jsonl(source / "inference_panel.jsonl.gz"):
        panel[row["season"], row["checkpoint"]].append(row)
    anchors = read_json(source / "evidence.json")
    expected = {(season, step) for season in SEASONS for step in RANKING_CHECKPOINTS}
    if set(panel) != expected or len(anchors["checkpoints"]) != len(expected):
        raise ValueError("incomplete #192 checkpoint population")

    cells = []
    raw_hashes = {}
    for season in SEASONS:
        raw_games = {}
        for name in (f"{season}.json", f"{season}-fcs.json"):
            path = game_root / name
            raw_hashes[name] = checked_hash(
                path, manifest["source_sha256"][f"raw_games/{name}"]
            )
            for game in read_json(path):
                previous = raw_games.setdefault(str(game["id"]), game)
                if previous != game:
                    raise ValueError(
                        f"historical raw inputs conflict on game {game['id']}"
                    )
        labels = conference_labels(list(raw_games.values()))
        for checkpoint in (
            row for row in anchors["checkpoints"] if row["season"] == season
        ):
            step = checkpoint["checkpoint"]
            rows = panel.pop((season, step))
            games = historical_games(checkpoint, raw_games)
            teams = [
                Team(
                    row["team_id"],
                    row["team_name"],
                    row["subdivision"],
                    row["context_prior_pmf"],
                )
                for row in rows
            ]
            by_id = {team.team_id: team for team in teams}
            counts = evidence_counts(teams, games)
            fcs = {team.team_id for team in teams if team.subdivision == "fcs"}
            if (
                len(teams) != len(by_id)
                or len(teams) != checkpoint["total_inference_team_count"]
                or fcs != set(checkpoint["fcs_fallback_ids"])
                or any(
                    len(by_id[team_id].prior) != checkpoint["fcs_rank_support"]
                    for team_id in fcs
                )
                or any(
                    (
                        row["rank_count"],
                        row["games_played"],
                        row["cutoff"],
                        len(row["history_prior_pmf"]),
                    )
                    != (
                        len(by_id[row["team_id"]].prior),
                        counts[row["team_id"]],
                        checkpoint["cutoff"],
                        len(by_id[row["team_id"]].prior),
                    )
                    for row in rows
                )
                or checkpoint["likelihood_sha256"] != likelihood_hash
                or checkpoint["inference"] != anchors["inference_settings"]
                or not checkpoint["converged"]
            ):
                raise ValueError(
                    f"historical population or model parity failed in {season}/{step}"
                )
            refs = {
                arm: {
                    row["team_id"]: np.array(
                        row[f"{arm.lower()}_posterior_pmf"], dtype=float
                    )
                    for row in rows
                }
                for arm in ("Context", "History")
            }
            refs["Quality of Play"] = quality_of_play(teams, refs["Context"], games)
            provenance = {
                "evidence_ids_sha256": checkpoint["included_game_ids_sha256"],
                "evidence_rows_sha256": checkpoint["included_game_rows_sha256"],
                "source": "#192",
                "likelihood_sha256": likelihood_hash,
                "reference_inference": {
                    arm: {
                        "converged": True,
                        "iterations": checkpoint[f"{arm.lower()}_iterations"],
                        "max_message_delta": checkpoint[
                            f"{arm.lower()}_max_message_delta"
                        ],
                    }
                    for arm in ("History", "Context")
                },
            }
            cells.append(
                Checkpoint(
                    season,
                    str(step),
                    checkpoint["cutoff"],
                    teams,
                    games,
                    labels,
                    refs,
                    likelihood,
                    checkpoint["inference"],
                    provenance,
                )
            )
    return cells, {
        "issue192_manifest_sha256": sha256_file(manifest_path),
        "issue192_outputs": records,
        "raw_game_files": raw_hashes,
        "likelihood_sha256": likelihood_hash,
        "inference": anchors["inference_settings"],
    }


def load_current(root: Path, slot: str | None) -> tuple[Checkpoint, dict[str, Any]]:
    manifest_path = root / "site/data/manifest.json"
    config_path = root / "site/publish_config.json"
    season = 2026
    published = [
        row
        for row in read_json(manifest_path)["snapshots"]
        if row["season"] == season
        and row["snapshot_type"] == "weekly"
        and row["publication_status"] == "official"
        and row["valid"]
    ]
    if slot is None:
        slot = max(
            (row for row in published if row.get("prior_family") == "context"),
            key=lambda row: datetime.fromisoformat(row["effective_cutoff"]),
        )["publication_slot"]
    publication_ids = {
        row["snapshot_id"] for row in published if row["publication_slot"] == slot
    }
    sources = {
        ("predictive", "context"): "Context",
        ("predictive", "history"): "History",
        ("performance",): "Quality of Play",
    }
    snapshots = {}
    for row in read_json(config_path)["snapshots"]:
        if row.get("publication_slot") != slot:
            continue
        path = root / row["source"]
        for suffix, arm in sources.items():
            if path.parts[-len(suffix) :] != suffix:
                continue
            metadata = read_json(path / "metadata.json")
            snapshot_id = metadata["snapshot_id"]
            if snapshot_id not in publication_ids:
                continue
            if arm in snapshots:
                raise ValueError(f"{slot}: multiple official {arm} snapshots")
            snapshots[arm] = Snapshot(snapshot_id, path, metadata)
    if snapshots.keys() != set(sources.values()):
        raise ValueError(f"{slot}: incomplete official publication triplet")

    cell, provenance = _load_publication(
        root, slot, snapshots, [manifest_path, config_path]
    )
    return cell, {**provenance, "resolution": "official_slot"}


def load_frozen_current(root: Path) -> tuple[Checkpoint, dict[str, Any]]:
    """Replay the original study inputs even if their publication slot is repaired."""
    lock_path = root / FROZEN_SOURCES
    lock = read_json(lock_path)
    snapshots = {}
    for arm in ("Context", "History", "Quality of Play"):
        pin = lock["snapshots"][arm]
        path = root / pin["directory"]
        metadata = read_json(path / "metadata.json")
        if metadata["snapshot_id"] != pin["snapshot_id"]:
            raise ValueError(f"{arm}: frozen snapshot ID differs from {FROZEN_SOURCES}")
        snapshots[arm] = Snapshot(pin["snapshot_id"], path, metadata)

    cell, provenance = _load_publication(
        root, lock["publication_slot"], snapshots, [root / LIKELIHOOD_PATH]
    )
    expected = lock["input_sha256"]
    actual = provenance["input_sha256"]
    for name in sorted(actual.keys() | expected.keys()):
        if name not in actual or actual[name] != expected.get(name):
            raise ValueError(f"frozen input hash mismatch: {name}")
    return cell, {
        **provenance,
        "resolution": "frozen_sources",
        "source_lock": {
            "path": FROZEN_SOURCES.as_posix(),
            "sha256": sha256_file(lock_path),
        },
    }


def _load_publication(
    root: Path, slot: str, snapshots: dict[str, Snapshot], resolution_inputs: list[Path]
) -> tuple[Checkpoint, dict[str, Any]]:
    season = 2026
    context = snapshots["Context"]
    history = snapshots["History"]
    quality = snapshots["Quality of Play"]
    context_path = context.directory
    validate_context_source(context, root)
    validate_performance_against_context(context, quality)
    meta = context.metadata
    parity_fields = (
        "effective_cutoff",
        "historical_likelihood_sha256",
        "fcs_population_size",
        "fcs_fallback_team_ids",
    )
    if history.metadata["valid"] is not True or any(
        meta[field] != history.metadata[field] for field in parity_fields
    ):
        raise ValueError("official History and Context metadata do not match")

    teams, team_rows, context_prior = load_teams(
        root, season, "context", meta["prior_model_version"]
    )
    history_teams, _, history_prior = load_teams(
        root, season, "history", history.metadata["prior_model_version"]
    )
    checked_hash(history_prior, history.metadata["prior_artifact_sha256"])
    support = {team.team_id: len(team.prior) for team in teams}
    if support != {team.team_id: len(team.prior) for team in history_teams}:
        raise ValueError("official 2026 prior populations or rank supports differ")
    _, games, rows, _, _, _, _, _, _, config = _load_frozen_evidence(
        source=context_path,
        season=season,
        snapshot_type="weekly",
        teams=teams,
        team_rows=team_rows,
    )
    if config != _source_inference_configuration(history.directory, history.metadata):
        raise ValueError("official History and Context inference settings do not match")
    digest = included_game_rows_sha256(rows)
    if (
        digest != meta["included_game_rows_sha256"]
        or digest != history.metadata.get("included_game_rows_sha256", digest)
        or any(
            _read_included_game_rows(path / "included_games.csv") != rows
            for path in (history.directory, quality.directory)
        )
    ):
        raise ValueError("official 2026 matchup rows differ across arms")

    refs = {
        arm: _pmfs(snapshot.directory / "posterior_pmfs.csv")
        for arm, snapshot in snapshots.items()
    }
    stripped = quality_of_play(teams, refs["Context"], games)
    rated = {team_id for game in games for team_id in (game.home_id, game.away_id)}
    if any(
        not np.allclose(
            stripped[team_id], refs["Quality of Play"][team_id], rtol=0, atol=1e-12
        )
        for team_id in stripped.keys() & rated
    ):
        raise ValueError(
            "official Quality of Play PMFs disagree with matched Context prior stripping"
        )

    config = dict(config)
    if config.pop("implementation") != "deterministic_damped_loopy_sum_product":
        raise ValueError("unsupported official inference implementation")
    labels = conference_labels(rows)
    labels.update(
        {
            team_id: row["conference"]
            for team_id, row in team_rows.items()
            if row.get("conference")
        }
    )
    provenance = {
        "source": "official 2026 publication",
        "publication_slot": slot,
        "snapshot_ids": [
            snapshot.snapshot_id for snapshot in (context, history, quality)
        ],
        "evidence_ids_sha256": sha256_json([game.game_id for game in games]),
        "evidence_rows_sha256": digest,
        "likelihood_sha256": meta["historical_likelihood_sha256"],
        "reference_inference": {
            arm: {
                key: diagnostic[key]
                for key in ("converged", "iterations", "max_message_delta")
            }
            for arm in ("History", "Context")
            for diagnostic in (
                read_json(snapshots[arm].directory / "diagnostics.json"),
            )
        },
    }
    paths = [*resolution_inputs, context_prior, history_prior]
    for snapshot in snapshots.values():
        paths.extend(
            snapshot.directory / filename
            for filename in (
                "metadata.json",
                "included_games.csv",
                "posterior_pmfs.csv",
                "diagnostics.json",
            )
        )
    paths.append(context_path / "rankings.csv")
    return Checkpoint(
        season,
        "official",
        meta["effective_cutoff"],
        teams,
        games,
        labels,
        refs,
        _load_source_likelihood(meta, root),
        config,
        provenance,
    ), {
        **provenance,
        "inference": config,
        "input_sha256": {
            path.relative_to(root).as_posix(): sha256_file(path) for path in paths
        },
    }
