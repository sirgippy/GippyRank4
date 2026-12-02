"""Compare retained Priorless and Performance rankings and reproduce #295 parity."""

import argparse
import json
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from gippyrank.performance_snapshot import (
    _as_snapshot,
    _pmfs,
    _read_json,
    validate_performance_against_context,
)
from gippyrank.posterior.parity import parity
from gippyrank.posterior.snapshots import Snapshot, _read_included_game_rows, sha256
from gippyrank.priorless import PRIORLESS_EVIDENCE_MODES
from gippyrank.priorless_backfill import PRIORLESS_BACKFILL_SEASON
from gippyrank.priorless_snapshot import (
    PRIORLESS_ARTIFACTS,
    priorless_directory,
    replay_priorless_snapshot,
    validate_priorless_against_context,
    validate_priorless_replay,
)
from gippyrank.ranking_variants import performance_variant, ranking_variant
from gippyrank.research.issue_295_checkpoints import load_frozen_current
from gippyrank.research.issue_295_network import expected_rank
from gippyrank.research.issue_295_neutral import OUTPUT, read_jsonl
from gippyrank.research.issue_295_rankings import compare_rankings, pmf_population
from gippyrank.site_data import (
    PublishedSnapshot,
    _parse_publish_config,
    _retained_publications,
    build_fbs_conference_map,
)
from gippyrank.snapshot_artifacts import artifact_hashes, validate_pmfs, write_json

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
    research_digest = sha256(research_path)
    research_manifest = _read_json(research_path.with_name("manifest.json"))
    if research_digest != research_manifest["outputs"][research_path.name]["sha256"]:
        raise ValueError("#295 research PMF artifact hash differs from manifest")
    reference = {
        row["team_id"]: np.asarray(row["pmf"])
        for row in read_jsonl(research_path)
        if all(row[key] == value for key, value in checkpoint.key.items())
    }
    actual = _pmfs(path / "posterior_pmfs.csv")
    validate_pmfs(reference, checkpoint.teams, "#295 reference")
    validate_pmfs(actual, checkpoint.teams, "#295 retained Priorless")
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
        "research_pmfs_sha256": research_digest,
        "full_network_team_count": len(actual),
        "full_network_max_absolute_pmf_difference": max_error,
        "included_game_count": len(checkpoint.games),
        "evidence_matches": evidence_matches,
        "inference_settings_match": settings_match,
        "fbs_parity": match,
    }


def validate_performance_matches(
    publication: dict, performance: dict[tuple[str, str], Path], context: Snapshot
) -> None:
    slot = publication["publication_slot"]
    for variant, detail in publication["variants"].items():
        path = ROOT / detail["source"]
        anchored = performance.get((slot, variant))
        if anchored is None:
            raise ValueError(f"{slot}/{variant}: missing Performance counterpart")
        try:
            validate_performance_against_context(context, _as_snapshot(anchored))
        except ValueError as error:
            raise ValueError(f"{slot}/{variant}: {error}") from error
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


def authenticate_retained_snapshot(root: Path, variant: str, detail: dict) -> str:
    directory = root / detail["source"]
    metadata_path = directory / "metadata.json"
    digest = sha256(metadata_path)
    if digest != detail["metadata_sha256"]:
        raise ValueError(f"{directory}: retained metadata hash differs from inventory")
    metadata = _read_json(metadata_path)
    if (
        metadata["ranking_family"] != "priorless"
        or metadata["ranking_variant"] != variant
        or any(
            metadata[key] != detail[key]
            for key in (
                "snapshot_id",
                "posterior_pmfs_sha256",
                "included_game_rows_sha256",
            )
        )
        or metadata["artifact_sha256"] != detail["artifact_sha256"]
        or artifact_hashes(directory, PRIORLESS_ARTIFACTS) != detail["artifact_sha256"]
    ):
        raise ValueError(f"{directory}: retained artifact inventory mismatch")
    return digest


def retain_replay_assurances(
    root: Path, publications: list[dict], previous: list[dict]
) -> tuple[list[dict], list[str]]:
    """Reuse a replay result only when its present files match the audited inventory."""
    previous_by_slot = {
        entry["publication_slot"]: entry["variants"] for entry in previous
    }
    kept = []
    blockers = []
    for publication in publications:
        slot = publication["publication_slot"]
        variants = {}
        for variant, detail in publication["variants"].items():
            try:
                digest = authenticate_retained_snapshot(root, variant, detail)
            except (OSError, ValueError, KeyError, TypeError) as error:
                blockers.append(f"{slot}/{variant}: {error}")
                continue
            saved = previous_by_slot.get(slot, {}).get(variant)
            if saved is not None and saved.get("retained_metadata_sha256") == digest:
                variants[variant] = saved
        if variants:
            kept.append({"publication_slot": slot, "variants": variants})
    return kept, blockers


def replay_publication(publication: dict) -> tuple[dict, list[str]]:
    slot = publication["publication_slot"]
    replay = {}
    blockers = []
    with tempfile.TemporaryDirectory(prefix="gippyrank-priorless-replay-") as temp:
        for variant, detail in publication["variants"].items():
            try:
                retained_hash = authenticate_retained_snapshot(ROOT, variant, detail)
                reference = ROOT / detail["source"]
                result = replay_priorless_snapshot(reference, Path(temp) / variant)
                replay[variant] = {
                    "retained_metadata_sha256": retained_hash,
                    "replayed_metadata_sha256": sha256(
                        result.directory / "metadata.json"
                    ),
                    **validate_priorless_replay(reference, result.directory),
                }
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                RuntimeError,
                ArithmeticError,
            ) as error:
                blockers.append(f"{slot}/{variant}: {error}")
    return {"publication_slot": slot, "variants": replay}, blockers


def main() -> None:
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
    slot_counts = Counter(entry["publication_slot"] for entry in report["publications"])
    duplicate_slots = {slot for slot, count in slot_counts.items() if count > 1}
    valid = [
        entry
        for entry in report["publications"]
        if entry["validation_status"] == "valid"
        and entry["publication_slot"] not in duplicate_slots
    ]
    previous = audit / "validation.json"
    saved = _read_json(previous) if previous.exists() else {}
    replay = saved.get("deterministic_replay", [])
    kept, blockers = retain_replay_assurances(ROOT, valid, replay)
    if kept != replay:
        # Persist invalidation before other checks can fail on the same damage.
        saved["deterministic_replay"] = kept
        write_json(previous, saved, sort_keys=True)
    reconstruction_blockers = list(report["blockers"])
    reconstruction_blockers.extend(
        f"{slot}: duplicate publication in reconstruction inventory"
        for slot in sorted(duplicate_slots)
    )
    for entry in report["publications"]:
        slot = entry["publication_slot"]
        if entry["validation_status"] != "valid":
            reason = entry.get("error", "reconstruction did not validate")
            reconstruction_blockers.append(f"{slot}: {reason}")
        elif entry["variants"].keys() != PRIORLESS_EVIDENCE_MODES.keys():
            reconstruction_blockers.append(
                f"{slot}: reconstruction inventory must contain all three Priorless variants"
            )
    if report["status"] != "complete" and not reconstruction_blockers:
        reconstruction_blockers.append("Reconstruction did not complete")
    if not report["publications"]:
        reconstruction_blockers.append("Reconstruction inventory has no publications")
    selected, _ = _parse_publish_config(
        _read_json(ROOT / "site/publish_config.json"),
        ROOT,
        check_source_directories=False,
    )
    metadata = {}
    for source in dict.fromkeys(item.source for item in selected):
        try:
            value = _read_json(source / "metadata.json")
            if type(value.get("season")) is not int:
                raise ValueError("season must be an integer")
        except (OSError, ValueError) as error:
            blockers.append(
                f"{source}: cannot read configured snapshot metadata: {error}"
            )
        else:
            metadata[source] = value
    selected = [item for item in selected if item.source in metadata]
    selected, _ = _retained_publications(selected, metadata)
    contexts: dict[str, list[PublishedSnapshot]] = defaultdict(list)
    registered = defaultdict(list)
    for item in selected:
        source = metadata[item.source]
        if (
            source["season"] == PRIORLESS_BACKFILL_SEASON
            and source.get("ranking_family") == "predictive"
            and source.get("prior_family") == "context"
            and source.get("snapshot_type") != "preseason"
        ):
            contexts[item.publication_slot].append(item)
        elif source.get("ranking_family") == "priorless":
            registered[item.publication_slot, ranking_variant(source)].append(
                item.source
            )
    missing_slots = contexts.keys() - slot_counts.keys()
    unexpected_slots = slot_counts.keys() - contexts.keys()
    invalid_contexts = set()
    invalid_pairings = set()
    for entry in valid:
        slot = entry["publication_slot"]
        if slot not in contexts:
            continue
        try:
            if len(contexts[slot]) != 1:
                raise ValueError("expected exactly one retained Predictive Context")
            (configured,) = contexts[slot]
            for field in ("publication_status", "publication_order"):
                if entry.get(field) != getattr(configured, field):
                    reconstruction_blockers.append(
                        f"{slot}: configured {field} differs from reconstruction inventory"
                    )
            context = configured.source
            if (
                metadata[context]["snapshot_id"] != entry["source_context_snapshot_id"]
                or sha256(context / "metadata.json")
                != entry["source_context_metadata_sha256"]
            ):
                raise ValueError(
                    "configured Context identity or metadata hash differs from reconstruction inventory"
                )
            if metadata[context]["effective_cutoff"] != entry["effective_cutoff"]:
                raise ValueError(
                    "configured Context effective cutoff differs from reconstruction inventory"
                )
        except (OSError, ValueError, KeyError) as error:
            invalid_contexts.add(slot)
            blockers.append(f"{slot}: {error}")
            continue
        for variant, detail in entry["variants"].items():
            try:
                output = ROOT / detail["source"]
                if registered[slot, variant] != [output]:
                    raise ValueError(
                        "reconstruction source must match exactly one retained publish configuration entry"
                    )
                validate_priorless_against_context(context, output, root=ROOT)
            except (OSError, ValueError, KeyError, TypeError) as error:
                invalid_pairings.add((slot, variant))
                blockers.append(f"{slot}/{variant}: {error}")
    eligible_replay = []
    for entry in kept:
        slot = entry["publication_slot"]
        if slot not in contexts or slot in invalid_contexts:
            continue
        variants = {
            variant: result
            for variant, result in entry["variants"].items()
            if (slot, variant) not in invalid_pairings
        }
        if variants:
            eligible_replay.append({"publication_slot": slot, "variants": variants})
    if eligible_replay != kept:
        saved["deterministic_replay"] = eligible_replay
        write_json(previous, saved, sort_keys=True)
    coverage_blockers = [
        f"{slot}: retained Context publication missing from reconstruction inventory"
        for slot in sorted(missing_slots)
    ] + [
        f"{slot}: reconstruction inventory has no eligible retained Context publication"
        for slot in sorted(unexpected_slots)
    ]
    if reconstruction_blockers or blockers or coverage_blockers:
        raise ValueError(
            "Replay inventory verification failed:\n"
            + "\n".join(
                dict.fromkeys([*reconstruction_blockers, *blockers, *coverage_blockers])
            )
        )
    matched = {}
    for item in selected:
        if item.publication_slot not in contexts:
            continue
        variant = performance_variant(metadata[item.source])
        if variant is not None:
            key = (item.publication_slot, variant)
            if key in matched:
                raise ValueError(
                    f"{key[0]}/{variant}: duplicate Performance counterpart"
                )
            matched[key] = item.source
    valid.sort(key=lambda entry: entry["publication_order"])
    checkpoints = [valid[0], valid[len(valid) // 2], valid[-1]]
    for publication in valid:
        (configured,) = contexts[publication["publication_slot"]]
        validate_performance_matches(
            publication, matched, _as_snapshot(configured.source)
        )
    results = {
        "performance_evidence_and_fbs_support_parity_slots": [
            entry["publication_slot"] for entry in valid
        ],
        "frozen_issue_295_parity": frozen_parity(),
        "representative_checkpoints": describe(checkpoints, matched),
    }
    replay_blockers = []
    if args.replay_workers:
        if "deterministic_replay" in saved:
            # An interrupted replay must not leave the superseded assurances in place.
            del saved["deterministic_replay"]
            write_json(previous, saved, sort_keys=True)
        results["deterministic_replay"] = []
        with ProcessPoolExecutor(max_workers=args.replay_workers) as pool:
            for result, errors in pool.map(replay_publication, valid):
                if result["variants"]:
                    results["deterministic_replay"].append(result)
                replay_blockers.extend(errors)
    elif eligible_replay:
        results["deterministic_replay"] = eligible_replay
    write_json(previous, results, sort_keys=True)
    if replay_blockers:
        raise ValueError(
            "Fresh replay validation failed:\n" + "\n".join(replay_blockers)
        )
    print(json.dumps(results["frozen_issue_295_parity"], indent=2))


if __name__ == "__main__":
    main()
