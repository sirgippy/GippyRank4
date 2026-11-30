from dataclasses import replace

import numpy as np
import pytest

from gippyrank.posterior.engine import Game, LikelihoodV1, Team
from gippyrank.priorless import PRIORLESS_EVIDENCE_MODES, infer_priorless

CONFIG = {"max_iterations": 500, "tolerance": 1e-9, "damping": 0.35}

TEAMS = [
    Team("a", "A", "fbs", np.array([0.7, 0.2, 0.1])),
    Team("b", "B", "fbs", np.array([0.8, 0.1, 0.1])),
    Team("c", "C", "fbs", np.array([0.2, 0.3, 0.5])),
    Team("d", "D", "fcs", np.array([0.3, 0.7])),
    Team("e", "E", "fcs", np.array([0.9, 0.1])),
]
GAMES = [
    Game("1", "a", "b", "fbs", "fbs", 20, 10),
    Game("2", "b", "a", "fbs", "fbs", 7, 12, neutral_site=True),
    Game("3", "d", "b", "fcs", "fbs", 10, 20),
]
BETA = np.zeros(34)
BETA[1:3] = [-30, 30]
LIKELIHOOD = LikelihoodV1(BETA, scale=7.0, degrees_of_freedom=15.0)


@pytest.mark.parametrize("variant", PRIORLESS_EVIDENCE_MODES)
def test_priorless_isolates_preseason_information_across_both_subdivisions(variant):
    original = infer_priorless(TEAMS, GAMES, LIKELIHOOD, variant, **CONFIG)
    changed_teams = [replace(team, prior=team.prior[::-1]) for team in TEAMS]
    changed = infer_priorless(changed_teams, GAMES, LIKELIHOOD, variant, **CONFIG)
    assert original.converged and changed.converged
    assert original.iterations == changed.iterations
    assert original.raw_game_factor_count == 3
    assert original.unique_pair_factor_count == 2
    for team in TEAMS:
        pmf = original.pmfs[team.team_id]
        np.testing.assert_array_equal(pmf, changed.pmfs[team.team_id])
        assert pmf.shape == team.prior.shape
        assert np.isfinite(pmf).all() and (pmf >= 0).all()
        assert pmf.sum() == pytest.approx(1)
    np.testing.assert_allclose(original.pmfs["c"], np.full(3, 1 / 3))
    np.testing.assert_array_equal(original.pmfs["e"], [0.5, 0.5])


def test_priorless_record_ignores_margin_while_play_and_results_use_it():
    larger_win = [replace(GAMES[0], home_points=57), *GAMES[1:]]
    for variant in PRIORLESS_EVIDENCE_MODES:
        original = infer_priorless(TEAMS, GAMES, LIKELIHOOD, variant, **CONFIG)
        changed = infer_priorless(TEAMS, larger_win, LIKELIHOOD, variant, **CONFIG)
        same = np.allclose(original.pmfs["a"], changed.pmfs["a"], rtol=0, atol=1e-12)
        assert same == (variant == "quality_of_record")


def test_snapshot_validation_allows_only_numerical_summary_roundoff(monkeypatch):
    from pathlib import Path

    from gippyrank import priorless_snapshot
    from gippyrank.performance_snapshot import _as_snapshot

    root = Path(__file__).resolve().parents[1]
    directory = next(
        root.glob("data/processed/snapshots/2026/*09-08*/priorless/quality_of_play")
    )
    snapshot = _as_snapshot(directory)
    context = root / snapshot.metadata["source_context_path"]
    summarize = priorless_snapshot._rankings
    adjustment = 2e-13

    def rounded_rankings(source, pmfs):
        rows = summarize(source, pmfs)
        rows[0]["expected_rank"] += adjustment
        return rows

    monkeypatch.setattr(priorless_snapshot, "_rankings", rounded_rankings)
    priorless_snapshot.validate_priorless_against_context(context, snapshot, root=root)

    adjustment = 1e-7
    with pytest.raises(ValueError, match="Ranking summaries"):
        priorless_snapshot.validate_priorless_against_context(
            context, snapshot, root=root
        )


def test_snapshot_validation_preserves_published_order_of_numerical_ties(monkeypatch):
    from pathlib import Path

    from gippyrank import priorless_snapshot
    from gippyrank.performance_snapshot import _as_snapshot
    from gippyrank.quality_of_results_snapshot import _ranking_order

    root = Path(__file__).resolve().parents[1]
    directory = next(
        root.glob("data/processed/snapshots/2026/*09-08*/priorless/quality_of_record")
    )
    snapshot = _as_snapshot(directory)
    context = root / snapshot.metadata["source_context_path"]
    summarize = priorless_snapshot._rankings

    def tied_rankings(source, pmfs):
        rows = summarize(source, pmfs)
        tied_ids = {"2628", "239", "97"}
        mean = min(row["expected_rank"] for row in rows if row["team_id"] in tied_ids)
        for row in rows:
            if row["team_id"] in tied_ids:
                row["expected_rank"] = mean
        rows.sort(key=_ranking_order)
        for index, row in enumerate(rows, 1):
            row["display_rank"] = index if row["rated"] else "NR"
        return rows

    monkeypatch.setattr(priorless_snapshot, "_rankings", tied_rankings)
    priorless_snapshot.validate_priorless_against_context(context, snapshot, root=root)
