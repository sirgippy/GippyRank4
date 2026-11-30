"""Compare the neutral posterior with matched Predictive and Quality of Play PMFs."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from gippyrank.performance_v1 import performance_pmf_summaries, pmf_tv_distance
from gippyrank.research.issue_295_checkpoints import (
    Checkpoint,
    load_historical,
)
from gippyrank.research.issue_295_network import (
    SENSITIVITY_CHECKPOINTS,
    SENSITIVITY_SEASONS,
    describe_network,
    distribution,
    expected_rank,
    select_conference,
    sensitivity,
)
from gippyrank.research.issue_295_neutral import (
    diagnostics,
    infer_neutral,
    pmf_records,
    write_json,
    write_jsonl,
)


def pmf_population(pmfs: list[np.ndarray]) -> dict[str, Any] | None:
    if not pmfs:
        return None
    averaged = np.mean(pmfs, axis=0)
    support = len(averaged)
    positions = np.arange(1, support + 1)
    means = [expected_rank(pmf) for pmf in pmfs]
    deviations = [
        float(np.sqrt(np.dot(pmf, (positions - rank) ** 2)))
        for pmf, rank in zip(pmfs, means, strict=True)
    ]
    widths = []
    for pmf in pmfs:
        summary = performance_pmf_summaries(pmf)
        widths.append(summary["interval_80_high"] - summary["interval_80_low"])
    band = (support + 9) // 10
    return {
        "teams": len(pmfs),
        "rank_support": support,
        "expected_rank": distribution(means),
        "posterior_rank_sd": distribution(deviations),
        "interval_80_width": distribution(widths),
        "aggregate_marginal": averaged.tolist(),
        "aggregate_tv_from_uniform": float(np.abs(averaged - 1 / support).sum() / 2),
        "top_boundary_mass": float(averaged[:band].sum()),
        "bottom_boundary_mass": float(averaged[-band:].sum()),
        "uniform_boundary_mass": band / support,
    }


def compare_rankings(
    neutral: dict[str, np.ndarray], reference: dict[str, np.ndarray], rated: list[str]
) -> dict[str, Any] | None:
    if not rated:
        return None
    left = [expected_rank(neutral[team_id]) for team_id in rated]
    right = [expected_rank(reference[team_id]) for team_id in rated]
    correlation = (
        float(spearmanr(left, right).statistic)
        if len(set(left)) > 1 and len(set(right)) > 1
        else None
    )
    size = min(25, len(rated))
    top_neutral = {
        team_id for _, team_id in sorted(zip(left, rated, strict=True))[:size]
    }
    top_reference = {
        team_id for _, team_id in sorted(zip(right, rated, strict=True))[:size]
    }
    return {
        "teams": len(rated),
        "expected_rank_absolute_difference": distribution(
            [abs(x - y) for x, y in zip(left, right, strict=True)]
        ),
        "pmf_tv": distribution(
            [pmf_tv_distance(neutral[team_id], reference[team_id]) for team_id in rated]
        ),
        "spearman": correlation,
        "top25_overlap": len(top_neutral & top_reference),
        "top_k": size,
    }


def describe_checkpoint(
    cell: Checkpoint, conference: str | None
) -> tuple[
    dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None
]:
    print(f"Ranking {cell.season}, checkpoint {cell.name}", flush=True)
    network = describe_network(cell.teams, cell.games, cell.conferences)
    result = infer_neutral(cell.teams, cell.games, cell.likelihood, cell.configuration)
    status = diagnostics(result, cell.teams)
    if not status["converged"]:
        raise RuntimeError(f"{cell.key}: ranking BP did not converge: {status}")
    if status["invalid_team_ids"]:
        raise ValueError(f"{cell.key}: invalid PMFs: {status}")
    if (result.raw_game_factor_count, result.unique_pair_factor_count) != (
        len(cell.games),
        network.summary["unique_pairs"],
    ):
        raise ValueError(f"{cell.key}: evidence parity failed in the neutral BP solve")

    arms = {"Neutral": result.pmfs, **cell.reference_pmfs}
    rated_fbs = [
        team.team_id
        for team in cell.teams
        if team.subdivision == "fbs" and network.counts[team.team_id]
    ]
    populations = {}
    for arm, pmfs in arms.items():
        support = {
            team.team_id: len(team.prior)
            for team in cell.teams
            if arm != "Quality of Play" or team.subdivision == "fbs"
        }
        if support != {team_id: len(pmf) for team_id, pmf in pmfs.items()}:
            raise ValueError(
                f"{cell.key}/{arm}: reference population or support differs"
            )
        populations[arm] = {
            division: {
                "all": pmf_population(
                    [
                        pmfs[team.team_id]
                        for team in cell.teams
                        if team.subdivision == division
                    ]
                ),
                "rated": pmf_population(
                    [
                        pmfs[team.team_id]
                        for team in cell.teams
                        if team.subdivision == division and network.counts[team.team_id]
                    ]
                ),
            }
            for division in (("fbs",) if arm == "Quality of Play" else ("fbs", "fcs"))
        }
    means = {
        arm: {team_id: expected_rank(pmf) for team_id, pmf in pmfs.items()}
        for arm, pmfs in arms.items()
    }
    team_rows = []
    conference_members = defaultdict(list)
    for team in cell.teams:
        team_id = team.team_id
        if team_id not in rated_fbs:
            continue
        opponents = sorted(network.opponents[team_id])
        fbs_opponents = [
            opponent for opponent in opponents if opponent in arms["Quality of Play"]
        ]
        row = {
            **cell.key,
            "team_id": team_id,
            "team_name": team.name,
            "conference": cell.conferences.get(team_id, ""),
            "games": network.counts[team_id],
            "unique_opponents": len(opponents),
            "unique_fbs_interconference_opponents": len(
                network.fbs_interconference_opponents[team_id]
            ),
            "component": network.components[team_id],
            "context_prior_expected_rank": expected_rank(team.prior),
            "pmfs": {
                arm: performance_pmf_summaries(pmfs[team_id])
                for arm, pmfs in arms.items()
            },
            "tv_from_neutral": {
                arm: pmf_tv_distance(result.pmfs[team_id], pmfs[team_id])
                for arm, pmfs in cell.reference_pmfs.items()
            },
            "mean_fbs_opponent_rank": {
                arm: mean(ranks[opponent] for opponent in fbs_opponents)
                for arm, ranks in means.items()
            }
            if fbs_opponents
            else None,
        }
        team_rows.append(row)
        conference_members[row["conference"]].append(row)
    conference_rows = [
        {
            "conference": name,
            "rated_fbs_teams": len(members),
            "mean_fbs_interconference_opponents": mean(
                row["unique_fbs_interconference_opponents"] for row in members
            ),
            "fbs_component_coverage": dict(
                sorted(
                    (component, sum(row["component"] == component for row in members))
                    for component in {row["component"] for row in members}
                )
            ),
            "arms": {
                arm: {
                    "expected_rank": distribution(
                        [row["pmfs"][arm]["expected_rank"] for row in members]
                    ),
                    "mean_interval_80_width": mean(
                        row["pmfs"][arm]["interval_80_high"]
                        - row["pmfs"][arm]["interval_80_low"]
                        for row in members
                    ),
                }
                for arm in arms
            },
        }
        for name, members in sorted(conference_members.items())
    ]
    summary = {
        **cell.key,
        **cell.provenance,
        "neutral_inference": status,
        "network": network.summary,
        "conference_edges": network.conference_edges,
        "conferences": conference_rows,
        "ranking_populations": populations,
        "comparisons_fbs_rated": {
            arm: compare_rankings(result.pmfs, pmfs, rated_fbs)
            for arm, pmfs in cell.reference_pmfs.items()
        },
    }
    pmfs = list(pmf_records(cell.key, cell.teams, cell.games, result))
    response = sensitivity(cell, conference, result.pmfs) if conference else None
    return summary, team_rows, pmfs, response


def summarize_season(
    job: tuple[list[Checkpoint], dict[tuple[int, str], str]],
) -> list[
    tuple[
        dict[str, Any],
        list[dict[str, Any]],
        list[dict[str, Any]],
        dict[str, Any] | None,
    ]
]:
    cells, selections = job
    return [
        describe_checkpoint(cell, selections.get((cell.season, cell.name)))
        for cell in cells
    ]


def run_rankings(
    root: Path,
    game_root: Path,
    output: Path,
    publication: tuple[Checkpoint, dict[str, Any]],
    workers: int,
) -> dict[str, Any]:
    cells, historical = load_historical(root, game_root)
    current, official = publication
    grouped = defaultdict(list)
    for cell in [*cells, current]:
        grouped[cell.season].append(cell)
    selected = {
        cell.season: select_conference(cell)
        for cell in cells
        if cell.season in SENSITIVITY_SEASONS
        and cell.name == SENSITIVITY_CHECKPOINTS[0]
    }
    selections = {
        (season, step): conference
        for season, conference in selected.items()
        for step in SENSITIVITY_CHECKPOINTS
    }

    with ProcessPoolExecutor(max_workers=workers) as pool:
        grouped_results = list(
            pool.map(
                summarize_season,
                [(season_cells, selections) for season_cells in grouped.values()],
            )
        )
    results = [item for season_results in grouped_results for item in season_results]
    write_json(
        output / "ranking_checkpoints.json", [summary for summary, _, _, _ in results]
    )
    write_jsonl(
        output / "ranking_teams.jsonl.gz",
        (row for _, rows, _, _ in results for row in rows),
    )
    write_jsonl(
        output / "ranking_pmfs.jsonl.gz",
        (row for _, _, pmfs, _ in results for row in pmfs),
    )
    write_json(
        output / "schedule_sensitivity.json",
        [response for _, _, _, response in results if response],
    )
    return {
        "historical": historical,
        "official": official,
        "sensitivity_conferences": selected,
    }
