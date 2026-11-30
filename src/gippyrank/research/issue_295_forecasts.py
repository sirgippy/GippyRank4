"""Score the neutral posterior on the retained #200/#201 forecasting contract."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

from gippyrank.performance_v1 import evidence_counts, uniform_pmf
from gippyrank.posterior.engine import Team
from gippyrank.research import issue_201_prebowl_forecast as benchmark
from gippyrank.research.issue_246_error_persistence import load_issue201_inputs
from gippyrank.research.issue_295_network import INDEPENDENT
from gippyrank.research.issue_295_neutral import (
    checked_hash,
    diagnostics,
    infer_neutral,
    pmf_records,
    read_json,
    write_json,
    write_jsonl,
)

ARMS = ("Neutral", "History_existing", "Context_existing")
METRICS = (
    "crps",
    "margin_nll",
    "median_absolute_error",
    "home_win_brier",
    *(f"coverage_{level}" for level in (50, 80, 95)),
    *(f"width_{level}" for level in (50, 80, 95)),
)


def validate_forecast_evidence(
    included: list[dict[str, Any]],
    excluded: list[dict[str, Any]],
    retained: dict[str, Any],
    future_ids: set[str],
) -> dict[str, Any]:
    actual = benchmark._evidence_hashes(included, excluded)
    if any(actual[field] != retained[field] for field in actual):
        raise ValueError("replayed evidence differs from the frozen #201 evidence")
    if future_ids.intersection(actual["included_game_ids"]):
        raise ValueError("a forecast target is in the evidence")
    return actual


def forecast_teams(
    prior_rows: dict[str, dict[str, dict[str, Any]]],
    fcs_names: dict[str, str],
    fcs_support: int,
) -> list[Team]:
    history = prior_rows["History_existing"]
    context = prior_rows["Context_existing"]
    if history.keys() != context.keys() or any(
        history[team_id]["population"] != row["population"]
        for team_id, row in context.items()
    ):
        raise ValueError("forecast arms have different FBS populations or supports")
    return [
        Team(team_id, str(row["team_name"]), "fbs", uniform_pmf(int(row["population"])))
        for team_id, row in sorted(context.items(), key=lambda item: int(item[0]))
    ] + [
        Team(team_id, name, "fcs", uniform_pmf(fcs_support))
        for team_id, name in sorted(fcs_names.items(), key=lambda item: int(item[0]))
    ]


def compact_scores(row: dict[str, Any]) -> dict[str, float]:
    return {
        **{key: float(row[key]) for key in METRICS if not key.startswith("width_")},
        **{
            f"width_{level}": (
                float(row[f"margin_interval_{level}_high"])
                - float(row[f"margin_interval_{level}_low"])
            )
            for level in (50, 80, 95)
        },
    }


def affiliation_matchup(metadata: dict[str, Any]) -> str:
    if metadata["forecast_population"] != benchmark.PRIMARY_POPULATION:
        return "cross_subdivision"
    home = metadata["home_conference"].strip().casefold()
    away = metadata["away_conference"].strip().casefold()
    if not home or not away:
        return "unknown"
    if home in INDEPENDENT or away in INDEPENDENT:
        return "independent"
    return "within" if home == away else "cross"


def score_season(
    job: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    plan = job["plan"]
    season = int(plan["season"])
    outcomes = job["outcomes"]
    scoreable, _ = benchmark._scoreable_game_rows(plan, outcomes)
    baseline = job["baseline"]
    if any(baseline[arm].keys() != scoreable.keys() for arm in ARMS[1:]):
        raise ValueError(f"{season}: forecast target population differs from #201")

    targets = defaultdict(list)
    for metadata, outcome in scoreable.values():
        targets[metadata["assigned_cutoff"]].append((metadata, outcome))
    teams = forecast_teams(
        job["priors"], benchmark._fcs_names(outcomes), job["fcs_support"]
    )
    likelihood = job["likelihood"]
    config = job["configuration"]
    scores = []
    checkpoints = []

    def run_cutoffs() -> Iterable[dict[str, Any]]:
        for week, cutoff in enumerate(plan["cutoffs_utc"], 1):
            cutoff_date = datetime.fromisoformat(cutoff)
            print(
                f"Forecast {season}, cutoff {week}/{len(plan['cutoffs_utc'])}",
                flush=True,
            )
            games_to_score = targets[cutoff]
            included, excluded = benchmark.filter_evidence_rows(
                outcomes, cutoff_date, "existing"
            )
            reference = job["evidence"][season, cutoff, "existing"]
            hashes = validate_forecast_evidence(
                included,
                excluded,
                reference,
                {metadata["game_id"] for metadata, _ in games_to_score},
            )
            if (len(teams), sum(team.subdivision == "fcs" for team in teams)) != (
                reference["posterior_team_count"],
                reference["fcs_fallback_team_count"],
            ):
                raise ValueError(
                    f"{season}/{cutoff}: replay population differs from #201"
                )
            games = [benchmark.game_from_outcome(row) for row in included]
            result = infer_neutral(teams, games, likelihood, config)
            report = diagnostics(result, teams)
            if not report["converged"]:
                raise RuntimeError(
                    f"{season}/{cutoff}: forecast BP did not converge: {report}"
                )
            if report["invalid_team_ids"]:
                raise ValueError(f"{season}/{cutoff}: invalid PMFs: {report}")
            if result.raw_game_factor_count != len(games):
                raise ValueError(
                    "forecast game factors do not cover the matched evidence"
                )
            checkpoints.append(
                {
                    "season": season,
                    "cutoff_utc": cutoff,
                    "week": week,
                    "evidence_games": len(games),
                    "evidence_ids_sha256": hashes["included_game_ids_sha256"],
                    "evidence_rows_sha256": hashes["included_game_rows_sha256"],
                    "reference_inference": reference["replay_diagnostics"],
                    **report,
                }
            )
            posterior = {
                team.team_id: replace(team, prior=result.pmfs[team.team_id])
                for team in teams
            }
            counts = evidence_counts(teams, games)
            for metadata, outcome in games_to_score:
                if datetime.fromisoformat(metadata["kickoff_utc"]) <= cutoff_date:
                    raise ValueError("forecast kickoff must be after its cutoff")
                game_id = metadata["game_id"]
                home_id, away_id = metadata["home_id"], metadata["away_id"]
                scored = benchmark._prediction_row(
                    metadata=metadata,
                    outcome=outcome,
                    arm="Neutral",
                    policy="existing",
                    family="Neutral",  # type: ignore[arg-type]
                    posterior_teams=posterior,
                    likelihood=likelihood,
                    evidence=hashes,
                    stage="rolling",
                    cutoff=cutoff,
                )
                references = {arm: baseline[arm][game_id] for arm in ARMS[1:]}
                if any(
                    (
                        row["cutoff_utc"],
                        row["kickoff_utc"],
                        row["home_id"],
                        row["away_id"],
                        row["evidence_ids_sha256"],
                        row["evidence_rows_sha256"],
                        int(row["actual_home_margin"]),
                        row["forecast_population"],
                    )
                    != (
                        cutoff,
                        metadata["kickoff_utc"],
                        home_id,
                        away_id,
                        hashes["included_game_ids_sha256"],
                        hashes["included_game_rows_sha256"],
                        scored["actual_home_margin"],
                        metadata["forecast_population"],
                    )
                    for row in references.values()
                ):
                    raise ValueError(
                        f"{game_id}: retained forecast and neutral replay differ"
                    )
                scores.append(
                    {
                        "season": season,
                        "cutoff_utc": cutoff,
                        "week": week,
                        "game_id": game_id,
                        "population": metadata["forecast_population"],
                        "phase": metadata["phase"],
                        "matchup": "within"
                        if metadata["conference_game"]
                        else "nonconference",
                        "affiliation": affiliation_matchup(metadata),
                        "home_id": home_id,
                        "away_id": away_id,
                        "home_prior_games": counts[home_id],
                        "away_prior_games": counts[away_id],
                        "actual_home_margin": scored["actual_home_margin"],
                        "neutral_crps_error": scored["crps_numerical_error_estimate"],
                        "scores": {
                            arm: compact_scores(row)
                            for arm, row in {"Neutral": scored, **references}.items()
                        },
                    }
                )
            yield from pmf_records(
                {"season": season, "cutoff_utc": cutoff}, teams, games, result
            )

    write_jsonl(job["pmf_path"], run_cutoffs())
    return scores, checkpoints


def summarize(scores: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups = defaultdict(list)
    for row in scores:
        week = row["week"]
        stage = "01–05" if week <= 5 else "06–10" if week <= 10 else "11+"
        games = min(row["home_prior_games"], row["away_prior_games"])
        game_bin = (
            "0–2"
            if games <= 2
            else "3–5"
            if games <= 5
            else "6–8"
            if games <= 8
            else "9+"
        )
        strata = (
            ("all", "all"),
            ("progress", stage),
            ("games_played", game_bin),
            ("matchup", row["matchup"]),
            ("phase", row["phase"]),
            ("progress_matchup", f"{stage}/{row['matchup']}"),
            ("affiliation", row["affiliation"]),
            ("progress_affiliation", f"{stage}/{row['affiliation']}"),
        )
        for season in ("pooled", str(row["season"])):
            for dimension, label in strata:
                groups[row["population"], season, dimension, label].append(
                    row["scores"]
                )

    return [
        {
            "population": population,
            "season": season,
            "dimension": dimension,
            "group": label,
            "games": len(rows),
            "scores": {
                arm: {
                    metric: mean(row[arm][metric] for row in rows) for metric in METRICS
                }
                for arm in ARMS
            },
        }
        for (population, season, dimension, label), rows in sorted(groups.items())
    ]


def run_forecasts(
    root: Path, game_root: Path, output: Path, staging: Path, workers: int
) -> dict[str, Any]:
    retained = root / "data/research/issue_201_prebowl_forecast"
    bundle_root = root / "data/research/matched_history_context_issue_200"
    benchmark_inputs = load_issue201_inputs(retained)
    manifest = benchmark_inputs["manifest"]
    if manifest["status"] != "complete":
        raise ValueError("#201 forecast benchmark is incomplete")
    bundle_path = bundle_root / "pipeline_bundle.json"
    bundle_manifest = bundle_root / "manifest.json"
    fitted_path = bundle_root / "fitted_models.json"
    bundle, priors, fit = benchmark._load_issue200_inputs(
        bundle_path=bundle_path,
        manifest_path=bundle_manifest,
        fitted_models_path=fitted_path,
    )
    if fit != manifest["issue200_provenance"]:
        raise ValueError(
            "#200 fit provenance differs from the retained #201 forecast run"
        )
    if bundle["likelihoods"]["existing"]["training_seasons"] != "2003-2021":
        raise ValueError(
            "forecast likelihood training window must stop before evaluation"
        )

    plan_path = retained / "schedule_plan.json"
    plan_manifest = retained / "schedule_plan.manifest.json"
    plan = read_json(plan_path)
    meta = manifest["input_artifacts"]["schedule_plan"]
    checked_hash(plan_path, meta["sha256"])
    checked_hash(plan_manifest, meta["manifest_sha256"])
    outcomes, raw = benchmark.verify_score_blind_plan(
        plan,
        plan_path,
        plan_manifest,
        game_root,
        protocol_sha256=manifest["protocol_sha256"],
        target_snapshot_manifest_path=bundle_root / "target_snapshot_manifest.csv",
        schedule_windows_path=root
        / "data/research/massey_prebowl_issue_198/schedule_windows.csv",
    )
    if raw != manifest["input_artifacts"]["raw_game_files"]:
        raise ValueError("historical results differ from the frozen #201 raw inputs")

    baseline = {season: {arm: {} for arm in ARMS[1:]} for season in benchmark.SEASONS}
    for row in benchmark_inputs["rolling_scores"]:
        arm = row["model_arm"]
        if arm in ARMS[1:]:
            arm_rows = baseline[int(row["season"])][arm]
            if row["game_id"] in arm_rows:
                raise ValueError(f"duplicate #201 forecast target {row['game_id']}")
            arm_rows[row["game_id"]] = row

    likelihood = benchmark._load_arm_likelihood(bundle, "existing")
    configuration = bundle["inference_configuration"]
    jobs = [
        {
            "plan": season_plan,
            "outcomes": outcomes[season],
            "baseline": baseline[season],
            "priors": priors[str(season)],
            "fcs_support": bundle["fcs_population_by_season"][str(season)],
            "likelihood": likelihood,
            "configuration": configuration,
            "evidence": {
                key: row
                for key, row in benchmark_inputs["evidence_records"].items()
                if key[0] == season
                and key[2] == "existing"
                and key[1] != "preseason_no_evidence"
            },
            "pmf_path": staging / f"forecast-{season}.jsonl.gz",
        }
        for season_plan in plan["seasons"]
        for season in (int(season_plan["season"]),)
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(score_season, jobs))
    scores = [row for season_scores, _ in results for row in season_scores]
    with (output / "forecast_pmfs.jsonl.gz").open("wb") as handle:
        for job in jobs:
            handle.write(job["pmf_path"].read_bytes())
    write_jsonl(output / "forecast_scores.jsonl.gz", scores)
    write_json(output / "forecast_summary.json", summarize(scores))
    write_json(
        output / "forecast_checkpoints.json",
        [row for _, rows in results for row in rows],
    )
    return {
        "issue201_inputs": benchmark_inputs["input_hashes"],
        "issue200_fit": fit,
        "raw_game_files": raw,
        "schedule_plan": meta,
        "inference": configuration,
        "likelihood": bundle["likelihoods"]["existing"],
        "scored_games": len(scores),
        "baseline_arms": [
            row for row in manifest["model_arms"] if row["model_arm"] in ARMS[1:]
        ],
    }
