"""Contract coverage for the issue #295 research ablation."""

from dataclasses import replace

import numpy as np
import pytest

from gippyrank.posterior.engine import Game, LikelihoodV1, Team, infer_posterior
from gippyrank.posterior.snapshots import load_pinned_likelihood
from gippyrank.research import issue_295_neutral as neutral
from gippyrank.research.issue_201_prebowl_forecast import _evidence_hashes, sha256_json
from gippyrank.research.issue_295_checkpoints import LIKELIHOOD_PATH, historical_games
from gippyrank.research.issue_295_forecasts import (
    affiliation_matchup,
    validate_forecast_evidence,
)

CONFIGURATION = {"max_iterations": 500, "tolerance": 1e-9, "damping": 0.35}


def test_global_prior_replacement_preserves_support_and_evidence(monkeypatch):
    teams = [
        Team("1", "FBS team", "fbs", [0.9, 0.1]),
        Team("2", "FCS team", "fcs", [0.2, 0.2, 0.6]),
        Team("3", "Idle FCS team", "fcs", [0.1, 0.8, 0.1]),
    ]
    games = [
        Game("10", "1", "2", "fbs", "fcs", 21, 10),
        Game("11", "2", "1", "fcs", "fbs", 27, 24, neutral_site=True),
    ]
    likelihood = LikelihoodV1(np.zeros(34), 12, 15)
    original = [team.prior.copy() for team in teams]
    sentinel = object()

    def capture(supplied_teams, supplied_games, supplied_likelihood, **settings):
        assert supplied_games == games
        assert all(
            left is right for left, right in zip(supplied_games, games, strict=True)
        )
        assert supplied_likelihood is likelihood
        assert settings == CONFIGURATION
        for supplied, source in zip(supplied_teams, teams, strict=True):
            assert (supplied.team_id, supplied.name, supplied.subdivision) == (
                source.team_id,
                source.name,
                source.subdivision,
            )
            np.testing.assert_allclose(
                supplied.prior, np.full(len(source.prior), 1 / len(source.prior))
            )
        return sentinel

    monkeypatch.setattr(neutral, "infer_posterior", capture)
    assert neutral.infer_neutral(teams, games, likelihood, CONFIGURATION) is sentinel
    for team, prior in zip(teams, original, strict=True):
        np.testing.assert_array_equal(team.prior, prior)


def test_informative_fbs_and_fcs_inputs_cannot_affect_messages_or_unrated_pmfs():
    teams = [
        Team("1", "FBS team", "fbs", [1, 0]),
        Team("2", "FCS team", "fcs", [1, 0, 0]),
        Team("3", "Other FBS team", "fbs", [0, 1]),
        Team("4", "Idle FCS team", "fcs", [0.1, 0.8, 0.1]),
    ]
    games = [
        Game("10", "1", "2", "fbs", "fcs", 21, 10),
        Game("11", "2", "3", "fcs", "fbs", 7, 24),
    ]
    likelihood = load_pinned_likelihood(LIKELIHOOD_PATH)
    changed = [replace(team, prior=np.roll(team.prior, 1)) for team in teams]
    original = neutral.infer_neutral(teams, games, likelihood, CONFIGURATION)
    informative = infer_posterior(changed, games, likelihood, **CONFIGURATION)
    alternative = neutral.infer_neutral(changed, games, likelihood, CONFIGURATION)
    assert not np.allclose(original.pmfs["2"], informative.pmfs["2"])

    assert original.converged
    assert original.bp_state is not alternative.bp_state
    for team in teams:
        np.testing.assert_array_equal(
            original.pmfs[team.team_id], alternative.pmfs[team.team_id]
        )
    for key, values in original.bp_state.messages.items():
        np.testing.assert_array_equal(values, alternative.bp_state.messages[key])
    idle = next(
        row
        for row in neutral.pmf_records({}, teams, games, original)
        if row["team_id"] == "4"
    )
    assert idle["rated"] is False
    np.testing.assert_allclose(idle["pmf"], np.full(3, 1 / 3))


def test_forecast_evidence_parity_checks_rows_and_disjoint_targets():
    included = [{"game_id": "1", "game_row_sha256": "original"}]
    excluded = [{"game_id": "3"}]
    reference = _evidence_hashes(included, excluded)
    assert validate_forecast_evidence(included, excluded, reference, {"2"}) == reference
    with pytest.raises(ValueError, match="frozen #201 evidence"):
        validate_forecast_evidence(
            [{"game_id": "1", "game_row_sha256": "altered"}],
            excluded,
            reference,
            {"2"},
        )
    with pytest.raises(ValueError, match="forecast target"):
        validate_forecast_evidence(included, excluded, reference, {"1"})


def test_historical_evidence_matches_frozen_scores_venue_and_cutoff():
    row = {
        "id": 10,
        "season": 2024,
        "startDate": "2024-09-01T00:00:00+00:00",
        "homeId": 1,
        "homeTeam": "FCS school",
        "homeClassification": "fcs",
        "homePoints": 17,
        "awayId": 2,
        "awayTeam": "FBS school",
        "awayClassification": "fbs",
        "awayPoints": 29,
        "neutralSite": True,
    }
    checkpoint = {
        "season": 2024,
        "cutoff": "2024-09-03T00:00:00+00:00",
        "included_game_count": 1,
        "included_game_ids": ["10"],
        "included_game_ids_sha256": sha256_json(["10"]),
        "included_game_rows_sha256": sha256_json(
            [{key: str(value) for key, value in row.items()}]
        ),
    }
    assert historical_games(checkpoint, {"10": row}) == [
        Game("10", "1", "2", "fcs", "fbs", 17, 29, neutral_site=True)
    ]
    with pytest.raises(ValueError, match="frozen #192 evidence digest"):
        historical_games(checkpoint, {"10": {**row, "homePoints": 27}})
    with pytest.raises(ValueError, match="crosses the frozen cutoff"):
        historical_games(
            {**checkpoint, "cutoff": "2024-09-02T23:59:59+00:00"}, {"10": row}
        )


def test_forecast_affiliations_follow_conference_membership():
    same = {
        "forecast_population": "fbs_fbs",
        "home_conference": "Big 12",
        "away_conference": "Big 12",
        "conference_game": False,
    }
    assert affiliation_matchup(same) == "within"
    assert affiliation_matchup({**same, "away_conference": "SEC"}) == "cross"
    assert (
        affiliation_matchup({**same, "away_conference": "FBS Independents"})
        == "independent"
    )
