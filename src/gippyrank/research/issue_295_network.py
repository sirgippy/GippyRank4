"""Schedule connectivity and a prespecified interconference evidence deletion."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import mean
from typing import Any

import numpy as np

from gippyrank.performance_v1 import evidence_counts, pmf_tv_distance
from gippyrank.posterior.engine import Game, Team, infer_posterior
from gippyrank.research.issue_295_checkpoints import Checkpoint
from gippyrank.research.issue_295_neutral import diagnostics, infer_neutral

SENSITIVITY_SEASONS = (2023, 2025)
SENSITIVITY_CHECKPOINTS = ("4", "7")
INDEPENDENT = {"independent", "independents", "fbs independents", "fcs independents"}


def conference_pair(game: Game, conferences: dict[str, str]) -> tuple[str, str] | None:
    home = conferences.get(game.home_id)
    away = conferences.get(game.away_id)
    if home and away:
        return (home, away) if home <= away else (away, home)
    return None


def game_connection(game: Game, conferences: dict[str, str]) -> str:
    if game.home_subdivision != game.away_subdivision:
        return "cross_subdivision"
    pair = conference_pair(game, conferences)
    if pair is None:
        return "unknown_conference"
    if any(label.casefold() in INDEPENDENT for label in pair):
        return "independent"
    if pair[0] == pair[1]:
        return "within_conference"
    return "cross_conference"


@dataclass
class Network:
    summary: dict[str, Any]
    counts: dict[str, int]
    opponents: dict[str, set[str]]
    fbs_interconference_opponents: dict[str, set[str]]
    components: dict[str, int]
    conference_edges: list[dict[str, Any]]


def distribution(values: Sequence[float]) -> dict[str, float] | None:
    if not len(values):
        return None
    quantiles = np.quantile(values, [0, 0.1, 0.5, 0.9, 1])
    return {
        **dict(
            zip(
                ("min", "p10", "median", "p90", "max"),
                map(float, quantiles),
                strict=True,
            )
        ),
        "mean": float(np.mean(values)),
        "sd": float(np.std(values)),
    }


def describe_network(
    teams: list[Team], games: list[Game], conferences: dict[str, str]
) -> Network:
    opponents = {team.team_id: set() for team in teams}
    interconference = {team.team_id: set() for team in teams}
    subdivision = {team.team_id: team.subdivision for team in teams}
    counts = evidence_counts(teams, games)
    game_counts = Counter()
    unique_pairs: dict[str, set[tuple[str, str]]] = defaultdict(set)
    edges = Counter()
    edge_pairs: dict[tuple[str, str, str], set[tuple[str, str]]] = defaultdict(set)
    for game in games:
        home, away = game.home_id, game.away_id
        opponents[home].add(away)
        opponents[away].add(home)
        connection = game_connection(game, conferences)
        game_counts[connection] += 1
        pair = (home, away) if home <= away else (away, home)
        unique_pairs[connection].add(pair)
        if (
            game.home_subdivision == game.away_subdivision == "fbs"
            and connection == "cross_conference"
        ):
            interconference[home].add(away)
            interconference[away].add(home)
        labels = conference_pair(game, conferences)
        if labels is not None:
            pairing = "-".join(sorted((game.home_subdivision, game.away_subdivision)))
            key = (pairing, *labels)
            edges[key] += 1
            edge_pairs[key].add(pair)

    unseen = set(opponents)
    components = []
    while unseen:
        first = min(unseen)
        unseen.remove(first)
        members = {first}
        pending = [first]
        while pending:
            neighbor_ids = unseen.intersection(opponents[pending.pop()])
            unseen.difference_update(neighbor_ids)
            members.update(neighbor_ids)
            pending.extend(neighbor_ids)
        components.append(members)
    components.sort(key=lambda members: (-len(members), min(members)))

    sizes = [
        {
            "size": len(members),
            "fbs": sum(subdivision[team_id] == "fbs" for team_id in members),
        }
        for members in components
    ]
    for size in sizes:
        size["fcs"] = size["size"] - size["fbs"]
    summary = {
        "games": len(games),
        "unique_pairs": sum(map(len, unique_pairs.values())),
        "games_by_connection": dict(game_counts),
        "unique_pairs_by_connection": {
            key: len(pairs) for key, pairs in unique_pairs.items()
        },
        "components": len(components),
        "component_sizes": sizes,
        "largest_component": sizes[0],
        "isolates": sum(count == 0 for count in counts.values()),
        "team_schedule": {
            division: {
                "games": distribution(
                    [
                        counts[team_id]
                        for team_id in subdivision
                        if subdivision[team_id] == division
                    ]
                ),
                "unique_opponents": distribution(
                    [
                        len(opponents[team_id])
                        for team_id in subdivision
                        if subdivision[team_id] == division
                    ]
                ),
            }
            for division in ("fbs", "fcs")
        },
    }
    return Network(
        summary,
        counts,
        opponents,
        interconference,
        {team_id: index for index, group in enumerate(components) for team_id in group},
        [
            {
                "pairing": key[0],
                "conference_a": key[1],
                "conference_b": key[2],
                "games": count,
                "unique_pairs": len(edge_pairs[key]),
            }
            for key, count in sorted(edges.items())
        ],
    )


def is_interconference_fbs(game: Game, conferences: dict[str, str]) -> bool:
    return (
        game.home_subdivision == game.away_subdivision == "fbs"
        and game_connection(game, conferences) == "cross_conference"
    )


def select_conference(cell: Checkpoint) -> str:
    counts = evidence_counts(cell.teams, cell.games)
    members = Counter(
        cell.conferences[team.team_id]
        for team in cell.teams
        if team.subdivision == "fbs"
        and counts[team.team_id]
        and team.team_id in cell.conferences
    )
    links: Counter[str] = Counter()
    for game in cell.games:
        if is_interconference_fbs(game, cell.conferences):
            links.update(set(conference_pair(game, cell.conferences) or ()))
    return min(
        (
            name
            for name, n in members.items()
            if n >= 6 and links[name] and name.lower() not in INDEPENDENT
        ),
        key=lambda name: (links[name] / members[name], name),
    )


def expected_rank(pmf: np.ndarray) -> float:
    return float(np.dot(np.arange(1, len(pmf) + 1), pmf))


def sensitivity(
    cell: Checkpoint, conference: str, baseline: dict[str, np.ndarray]
) -> dict[str, Any]:
    removed = {
        game.game_id
        for game in cell.games
        if is_interconference_fbs(game, cell.conferences)
        and conference in (conference_pair(game, cell.conferences) or ())
    }
    if not removed:
        raise ValueError(f"{cell.key}: no selected interconference games")
    kept = [game for game in cell.games if game.game_id not in removed]
    before = describe_network(cell.teams, cell.games, cell.conferences)
    after = describe_network(cell.teams, kept, cell.conferences)
    members = [
        team.team_id
        for team in cell.teams
        if team.subdivision == "fbs"
        and cell.conferences.get(team.team_id) == conference
        and before.counts[team.team_id]
    ]
    other_fbs = [
        team.team_id
        for team in cell.teams
        if team.subdivision == "fbs"
        and team.team_id not in members
        and before.counts[team.team_id]
    ]
    neutral = infer_neutral(cell.teams, kept, cell.likelihood, cell.configuration)
    context = infer_posterior(cell.teams, kept, cell.likelihood, **cell.configuration)
    arms = {}
    for arm, original, rerun in (
        ("Neutral", baseline, neutral),
        ("Context", cell.reference_pmfs["Context"], context),
    ):
        status = diagnostics(rerun, cell.teams)
        if not status["converged"]:
            raise RuntimeError(
                f"{cell.key}/{arm}: sensitivity BP did not converge: {status}"
            )
        if status["invalid_team_ids"]:
            raise ValueError(f"{cell.key}/{arm}: invalid sensitivity PMFs")
        rows = {
            team_id: {
                "rank_shift": expected_rank(rerun.pmfs[team_id])
                - expected_rank(original[team_id]),
                "tv": pmf_tv_distance(original[team_id], rerun.pmfs[team_id]),
            }
            for team_id in members + other_fbs
        }
        arms[arm] = {
            **status,
            "conference_baseline_mean_rank": mean(
                expected_rank(original[team_id]) for team_id in members
            ),
            "conference_withheld_mean_rank": mean(
                expected_rank(rerun.pmfs[team_id]) for team_id in members
            ),
            "conference_rank_shift": distribution(
                [rows[team_id]["rank_shift"] for team_id in members]
            ),
            "conference_mean_absolute_rank_shift": mean(
                abs(rows[team_id]["rank_shift"]) for team_id in members
            ),
            "conference_mean_tv": mean(rows[team_id]["tv"] for team_id in members),
            "other_fbs_mean_absolute_rank_shift": mean(
                abs(rows[team_id]["rank_shift"]) for team_id in other_fbs
            ),
            "team_changes": rows,
        }
    return {
        **cell.key,
        "conference": conference,
        "conference_teams": members,
        "removed_game_ids": sorted(removed, key=int),
        "largest_component_before": before.summary["largest_component"],
        "largest_component_after": after.summary["largest_component"],
        "components_before": before.summary["components"],
        "components_after": after.summary["components"],
        "conference_teams_unrated_after": [
            team_id for team_id in members if not after.counts[team_id]
        ],
        "arms": arms,
    }
