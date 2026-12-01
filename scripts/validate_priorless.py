"""Compare retained Priorless and Performance rankings and reproduce #295 parity."""

import argparse
import json
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

from gippyrank.performance_snapshot import _as_snapshot, _pmfs, _read_json
from gippyrank.posterior.snapshots import _read_included_game_rows, sha256
from gippyrank.priorless_snapshot import (
    build_priorless_snapshots,
    priorless_directory,
    validate_priorless_against_context,
)
from gippyrank.ranking_variants import performance_variant
from gippyrank.research.issue_265_real_seasons import parity
from gippyrank.research.issue_295_checkpoints import load_frozen_current
from gippyrank.research.issue_295_network import expected_rank
from gippyrank.research.issue_295_neutral import OUTPUT, read_jsonl
from gippyrank.research.issue_295_rankings import compare_rankings, pmf_population
from gippyrank.site_data import (
    _retained_publications,
    build_fbs_conference_map,
    load_publish_config,
)

ROOT = Path(__file__).resolve().parents[1]


def frozen_parity() -> dict:
    checkpoint, provenance = load_frozen_current(ROOT)
    frozen = _read_json(ROOT / "config/issue_295_frozen_sources.json")
    context = _as_snapshot(ROOT / frozen["snapshots"]["Context"]["directory"])
    path = (
        priorless_directory(context, ROOT / "data/processed/snapshots")
        / "quality_of_play"
    )
    validate_priorless_against_context(context, path, root=ROOT)
    output = _as_snapshot(path)
    research_path = ROOT / OUTPUT / "ranking_pmfs.jsonl.gz"
    reference = {
        row["team_id"]: np.asarray(row["pmf"])
        for row in read_jsonl(research_path)
        if all(row[key] == value for key, value in checkpoint.key.items())
    }
    actual = _pmfs(path / "posterior_pmfs.csv")
    if reference.keys() != actual.keys():
        raise ValueError("#295 full-network population mismatch")
    max_error = max(
        float(np.max(np.abs(pmf - reference[team]))) for team, pmf in actual.items()
    )
    counts = _read_json(path / "diagnostics.json")["eligible_game_counts"]
    fbs = {team.team_id for team in checkpoint.teams if team.subdivision == "fbs"}
    match = parity(
        {team: actual[team] for team in sorted(fbs)},
        {team: reference[team] for team in sorted(fbs)},
        counts,
    )
    match["numerical_tie_count"] = len(match.pop("numerical_ties"))
    config = output.metadata["posterior_inference_configuration"]
    evidence_matches = (
        output.metadata["included_game_ids"]
        == [game.game_id for game in checkpoint.games]
        and output.metadata["included_game_rows_sha256"]
        == provenance["evidence_rows_sha256"]
        and output.metadata["effective_cutoff"] == checkpoint.cutoff
        and output.metadata["historical_likelihood_sha256"]
        == provenance["likelihood_sha256"]
    )
    settings_match = {
        key: config[key] for key in checkpoint.configuration
    } == checkpoint.configuration
    if not (
        match["passed"]
        and max_error <= match["pmf_tolerance"]
        and evidence_matches
        and settings_match
    ):
        raise ValueError("#295 Priorless Quality of Play parity failed")
    return {
        "snapshot_id": output.snapshot_id,
        "research_pmfs_sha256": sha256(research_path),
        "full_network_team_count": len(actual),
        "full_network_max_absolute_pmf_difference": max_error,
        "included_game_count": len(checkpoint.games),
        "evidence_matches": evidence_matches,
        "inference_settings_match": settings_match,
        "fbs_parity": match,
    }


def validate_performance_matches(publication: dict, performance: dict) -> None:
    slot = publication["publication_slot"]
    for variant, detail in publication["variants"].items():
        path = ROOT / detail["source"]
        anchored = performance[slot, variant]
        priorless_pmfs = _pmfs(path / "posterior_pmfs.csv")
        anchored_pmfs = _pmfs(anchored / "posterior_pmfs.csv")
        fbs = {
            row["team_id"] for row in json.loads((path / "rankings.json").read_text())
        }
        anchored_fbs = {
            row["team_id"]
            for row in json.loads((anchored / "rankings.json").read_text())
            if row["subdivision"] == "fbs"
        }
        if fbs != anchored_fbs or any(
            anchored_pmfs[team].shape != priorless_pmfs[team].shape for team in fbs
        ):
            raise ValueError(
                f"{slot}/{variant}: Performance FBS population/support differs"
            )
        if _read_included_game_rows(
            path / "included_games.csv"
        ) != _read_included_game_rows(anchored / "included_games.csv"):
            raise ValueError(f"{slot}/{variant}: Performance evidence differs")


def describe(publications: list[dict], staged: dict) -> list[dict]:
    conference_map = build_fbs_conference_map(
        ROOT / "data/processed/cfbd/games.csv", seasons={2026}
    )
    comparisons = []
    for publication in publications:
        slot = publication["publication_slot"]
        variants = {}
        for variant, detail in publication["variants"].items():
            path = ROOT / detail["source"]
            anchored = staged[slot, variant]
            priorless_pmfs = _pmfs(path / "posterior_pmfs.csv")
            anchored_pmfs = _pmfs(anchored / "posterior_pmfs.csv")
            rows = json.loads((path / "rankings.json").read_text())
            rated = [row["team_id"] for row in rows if row["rated"]]
            fbs = {row["team_id"] for row in rows}
            conferences = defaultdict(list)
            for row in rows:
                if row["rated"]:
                    conferences[conference_map[2026, row["team_id"]]].append(
                        row["team_id"]
                    )
            variants[variant] = {
                "rated_fbs_comparison": compare_rankings(
                    priorless_pmfs, anchored_pmfs, rated
                ),
                "rated_fbs_population": {
                    arm: pmf_population([pmfs[team] for team in rated])
                    for arm, pmfs in (
                        ("priorless", priorless_pmfs),
                        ("performance", anchored_pmfs),
                    )
                },
                "priorless_fcs_population": pmf_population(
                    [pmf for team, pmf in priorless_pmfs.items() if team not in fbs]
                ),
                "rated_fbs_conferences": {
                    name: {
                        "teams": len(teams),
                        "priorless_expected_rank": float(
                            np.mean(
                                [expected_rank(priorless_pmfs[team]) for team in teams]
                            )
                        ),
                        "performance_expected_rank": float(
                            np.mean(
                                [expected_rank(anchored_pmfs[team]) for team in teams]
                            )
                        ),
                    }
                    for name, teams in sorted(conferences.items())
                },
                "priorless_inference": detail["convergence"],
            }
        comparisons.append(
            {
                "publication_slot": slot,
                "effective_cutoff": publication["effective_cutoff"],
                "variants": variants,
            }
        )
    return comparisons


def replay_parity(reference: Path, actual: Path) -> dict:
    retained = _pmfs(reference / "posterior_pmfs.csv")
    replayed = _pmfs(actual / "posterior_pmfs.csv")
    if retained.keys() != replayed.keys() or any(
        pmf.shape != replayed[team].shape for team, pmf in retained.items()
    ):
        raise ValueError(f"{actual.name}: replay population or support differs")
    max_error = max(
        float(np.max(np.abs(pmf - replayed[team]))) for team, pmf in retained.items()
    )
    counts = _read_json(reference / "diagnostics.json")["eligible_game_counts"]
    rows = json.loads((reference / "rankings.json").read_text(encoding="utf-8"))
    fbs = [row["team_id"] for row in rows]
    match = parity(
        {team: replayed[team] for team in fbs},
        {team: retained[team] for team in fbs},
        counts,
    )
    if not match["passed"] or max_error > match["pmf_tolerance"]:
        raise ValueError(
            f"{actual.name}: replay PMFs or ranking order differ beyond tolerance"
        )
    return {
        "full_network_max_absolute_pmf_difference": max_error,
        "pmf_tolerance": match["pmf_tolerance"],
        "fbs_max_expected_rank_difference": match["max_expected_rank_difference"],
        "expected_rank_tolerance": match["expected_rank_tolerance"],
        "fbs_numerical_tie_count": len(match["numerical_ties"]),
    }


def replay_publication(publication: dict) -> dict:
    variants = publication["variants"]
    example = _as_snapshot(ROOT / next(iter(variants.values()))["source"])
    context = ROOT / example.metadata["source_context_path"]
    generation = datetime.fromisoformat(example.metadata["generation_timestamp"])
    with tempfile.TemporaryDirectory(prefix="gippyrank-priorless-replay-") as temp:
        results = build_priorless_snapshots(
            context, root=ROOT, output_root=Path(temp), generation_timestamp=generation
        )
        replay = {}
        for result in results:
            variant = result.metadata["ranking_variant"]
            reference = ROOT / variants[variant]["source"]
            validate_priorless_against_context(context, reference, root=ROOT)
            retained_hash = sha256(reference / "metadata.json")
            if retained_hash != variants[variant]["metadata_sha256"]:
                raise ValueError(
                    f"{result.snapshot_id}: retained metadata hash differs from inventory"
                )
            replay[variant] = {
                "retained_metadata_sha256": retained_hash,
                "replayed_metadata_sha256": sha256(result.directory / "metadata.json"),
                **replay_parity(reference, result.directory),
            }
    return {
        "publication_slot": publication["publication_slot"],
        "variants": replay,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay-workers",
        type=int,
        default=0,
        help="independently recompute every retained snapshot using this many processes",
    )
    args = parser.parse_args()
    if args.replay_workers < 0:
        parser.error("--replay-workers must be nonnegative")
    audit = ROOT / "data/processed/priorless_backfill"
    report = _read_json(audit / "manifest.json")
    selected, _ = load_publish_config(ROOT / "site/publish_config.json", ROOT)
    metadata = {
        item.source: _read_json(item.source / "metadata.json") for item in selected
    }
    selected, _ = _retained_publications(selected, metadata)
    matched = {
        (item.publication_slot, variant): item.source
        for item in selected
        if (variant := performance_variant(metadata[item.source])) is not None
    }
    valid = [
        entry
        for entry in report["publications"]
        if entry["validation_status"] == "valid"
    ]
    checkpoints = [valid[0], valid[len(valid) // 2], valid[-1]]
    for publication in valid:
        validate_performance_matches(publication, matched)
    results = {
        "performance_evidence_and_fbs_support_parity_slots": [
            entry["publication_slot"] for entry in valid
        ],
        "frozen_issue_295_parity": frozen_parity(),
        "representative_checkpoints": describe(checkpoints, matched),
    }
    if args.replay_workers:
        with ProcessPoolExecutor(max_workers=args.replay_workers) as pool:
            results["deterministic_replay"] = list(pool.map(replay_publication, valid))
    else:
        previous = audit / "validation.json"
        if previous.exists():
            replay = _read_json(previous).get("deterministic_replay", [])
            expected = {
                entry["publication_slot"]: {
                    variant: detail["metadata_sha256"]
                    for variant, detail in entry["variants"].items()
                }
                for entry in valid
            }
            if {
                entry["publication_slot"]: {
                    variant: detail["retained_metadata_sha256"]
                    for variant, detail in entry.get("variants", {}).items()
                }
                for entry in replay
            } == expected:
                results["deterministic_replay"] = replay
    (audit / "validation.json").write_text(
        json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(json.dumps(results["frozen_issue_295_parity"], indent=2))
