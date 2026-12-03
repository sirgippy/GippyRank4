"""Write compact ranking tables and weekly predictions from validated artifacts."""

from __future__ import annotations

import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from gippyrank.publication_artifacts import load_publication_artifacts

INVENTORY_FILE = "publications.json"

_METADATA_FIELDS = {
    "season",
    "snapshot_id",
    "snapshot_type",
    "publication_slot",
    "publication_status",
    "display_label",
    "ranking_family",
    "prior_policy",
    "methodology_version",
    "effective_cutoff",
    "model",
    "model_version",
    "model_versions",
    "method",
    "evidence_mode",
    "margin_weight",
    "included_game_count",
    "rank_count",
    "comparison_snapshot_id",
    "comparison_display_label",
}
_RANKING_FIELDS = {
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
}
_GAME_FIELDS = {
    "game_id",
    "week",
    "date",
    "date_display_mode",
    "neutral_site",
    "state",
    "score",
}
_TEAM_FIELDS = {"team_id", "team_name"}
_PREDICTION_FIELDS = {
    "expected_home_margin",
    "median_home_margin",
    "home_win_probability",
    "away_win_probability",
    "tie_probability",
    "margin_interval_50",
    "margin_interval_80",
    "margin_interval_95",
}


def _segment(value: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9._~+-]+", value) or value in {".", ".."}:
        raise ValueError(f"Unsafe publication export path segment: {value!r}")
    return value


def ranking_path(snapshot_id: str) -> str:
    return f"rankings/{_segment(snapshot_id)}.json"


def prediction_path(snapshot_id: str, week: str) -> str:
    return f"predictions/{_segment(snapshot_id)}/{_segment(week)}.json"


def _write_json(output: Path, relative: str, value: dict[str, Any]) -> None:
    path = output / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _write_publications(output: Path, data_dir: Path) -> dict[str, Any]:
    manifest, publications = load_publication_artifacts(data_dir)
    inventory = []
    for publication in publications:
        meta = publication.metadata
        snapshot_id = meta.snapshot_id
        entry = meta.model_dump(
            mode="json", include=_METADATA_FIELDS, exclude_none=True
        )
        entry.setdefault("effective_cutoff", None)
        entry["model_versions"].pop("season_simulation", None)
        entry["ranking_variant"] = (
            meta.prior_family or meta.ranking_variant or meta.performance_variant
        )
        entry["rankings_path"] = ranking_path(snapshot_id)
        _write_json(
            output,
            entry["rankings_path"],
            {
                "snapshot_id": snapshot_id,
                "rankings": [
                    row.model_dump(mode="json", include=_RANKING_FIELDS)
                    for row in publication.rankings
                ],
            },
        )
        if meta.ranking_family == "predictive":
            entry["predictive_snapshot_id"] = snapshot_id
            entry["prediction_weeks"] = {}
            entry["default_week"] = meta.default_week
            for week, games in publication.weeks:
                path = prediction_path(snapshot_id, week.key)
                entry["prediction_weeks"][week.key] = path
                _write_json(
                    output,
                    path,
                    {
                        "snapshot_id": snapshot_id,
                        "week": week.key,
                        "label": week.label,
                        "games": [
                            {
                                **game.model_dump(mode="json", include=_GAME_FIELDS),
                                "home_team": game.home_team.model_dump(
                                    include=_TEAM_FIELDS
                                ),
                                "away_team": game.away_team.model_dump(
                                    include=_TEAM_FIELDS
                                ),
                                "prediction": game.prediction.model_dump(
                                    mode="json", include=_PREDICTION_FIELDS
                                )
                                if game.prediction is not None
                                else None,
                            }
                            for game in games
                        ],
                    },
                )
        else:
            entry["predictive_snapshot_id"] = meta.source_context_snapshot_id
        inventory.append(entry)
    return {
        "default_season": max(entry["season"] for entry in inventory),
        "default_publication_slot": manifest.get("default_publication_slot"),
        "publications": inventory,
    }


def validate_publication_export_destination(output_directory: Path) -> None:
    """Require a directory or an unused path for the generated export."""
    if output_directory.is_symlink():
        raise ValueError("Publication export directory must not be a symlink")
    if output_directory.exists() and not output_directory.is_dir():
        raise ValueError(
            f"Publication export destination must be a directory: {output_directory}"
        )


def build_publication_export(
    *, data_dir: Path, output_directory: Path
) -> dict[str, Any]:
    """Replace the generated export only after validating and writing every resource."""
    validate_publication_export_destination(output_directory)
    source = data_dir.resolve()
    output = output_directory.resolve()
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Publication export must be separate from its input data")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".publication-export-", dir=output.parent) as temp:
        new = Path(temp) / "new"
        old = Path(temp) / "old"
        inventory = _write_publications(new, source)
        _write_json(new, INVENTORY_FILE, inventory)
        files = [path for path in new.rglob("*.json") if path.is_file()]
        summary = {
            "publications_path": f"api/{INVENTORY_FILE}",
            "publication_count": len(inventory["publications"]),
            "resource_count": len(files),
            "resource_bytes": sum(path.stat().st_size for path in files),
        }
        validate_publication_export_destination(output)
        if output.is_dir():
            output.rename(old)
        try:
            new.rename(output)
        except OSError:
            if old.exists():
                old.rename(output)
            raise
    return summary
