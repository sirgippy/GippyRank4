"""Contract coverage for the issue #295 research ablation."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from gippyrank.posterior.engine import Game, LikelihoodV1, Team, infer_posterior
from gippyrank.posterior.snapshots import load_pinned_likelihood
from gippyrank.research import issue_295_neutral as neutral
from gippyrank.research.issue_201_prebowl_forecast import _evidence_hashes, sha256_json
from gippyrank.research.issue_295_checkpoints import (
    LIKELIHOOD_PATH,
    Checkpoint,
    historical_games,
    load_current,
)
from gippyrank.research.issue_295_forecasts import (
    affiliation_matchup,
    score_season,
    validate_forecast_evidence,
)
from gippyrank.research.issue_295_network import (
    game_connection,
    is_interconference_fbs,
    sensitivity,
)
from gippyrank.research.issue_295_rankings import describe_checkpoint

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


@pytest.mark.parametrize("home_conference", ["SEC", "FBS Independents"])
def test_independent_games_are_excluded_from_interconference_evidence(home_conference):
    game = Game("1", "1", "2", "fbs", "fbs", 21, 10)
    conferences = {"1": home_conference, "2": "FBS Independents"}
    assert game_connection(game, conferences) == "independent"
    assert not is_interconference_fbs(game, conferences)
    assert is_interconference_fbs(game, {"1": "SEC", "2": "ACC"})


def test_replay_official_publication_with_repaired_snapshot_ids():
    root = Path(__file__).resolve().parents[1]
    checkpoint, provenance = load_current(root, "2026-09-08")
    assert provenance["publication_slot"] == "2026-09-08"
    assert len(checkpoint.games) == 171
    prefix = "2026-weekly-2026-09-08T11-43-00.275833Z"
    assert provenance["snapshot_ids"] == [
        f"{prefix}-context-v1.4-issue-238",
        f"{prefix}-history-issue-238",
        f"{prefix}-context-v1.4-issue-238-performance",
    ]


@pytest.mark.parametrize(
    ("slot", "game_count"), [("2026-09-13", 291), ("2026-09-20", 410)]
)
def test_replay_official_publication_with_legacy_history_metadata(slot, game_count):
    root = Path(__file__).resolve().parents[1]
    checkpoint, provenance = load_current(root, slot)
    assert len(checkpoint.games) == game_count
    assert provenance["publication_slot"] == slot


def test_forecast_replay_rejects_unconverged_normalized_pmfs(tmp_path):
    cutoff = "2024-09-08T00:00:00+00:00"
    outcomes = [
        {
            "game_id": str(index),
            "game_row_sha256": str(index),
            "kickoff_utc": "2024-09-01T00:00:00+00:00",
            "completed": True,
            "season_type": "regular",
            "home_id": str(index),
            "away_id": str((index + 1) % 3),
            "home_subdivision": "fbs",
            "away_subdivision": "fbs",
            "home_points": 34,
            "away_points": 10,
            "neutral_site": False,
        }
        for index in range(3)
    ]
    priors = {
        str(index): {"population": 4, "team_name": f"Team {index}"}
        for index in range(3)
    }
    job = {
        "plan": {"season": 2024, "cutoffs_utc": [cutoff], "games": []},
        "outcomes": outcomes,
        "baseline": {"History_existing": {}, "Context_existing": {}},
        "priors": {"History_existing": priors, "Context_existing": priors},
        "fcs_support": 1,
        "likelihood": load_pinned_likelihood(LIKELIHOOD_PATH),
        "configuration": {**CONFIGURATION, "max_iterations": 1},
        "evidence": {
            (2024, cutoff, "existing"): {
                **_evidence_hashes(outcomes, []),
                "posterior_team_count": 3,
                "fcs_fallback_team_count": 0,
            }
        },
        "pmf_path": tmp_path / "pmfs.jsonl.gz",
    }
    with pytest.raises(
        RuntimeError, match=r"forecast BP did not converge.*'invalid_team_ids': \[\]"
    ):
        score_season(job)


@pytest.mark.parametrize("explicit_output", [False, True])
def test_alternate_slot_cannot_overwrite_committed_report_artifacts(
    tmp_path, explicit_output
):
    root = Path(__file__).resolve().parents[1]
    output = root / neutral.OUTPUT
    result = subprocess.run(
        [
            sys.executable,
            str(root / "scripts/run_issue_295_global_neutral.py"),
            "--game-root",
            str(tmp_path),
            "--publication-slot",
            "2026-09-08",
            *(
                ["--output", str(output / ".." / output.name)]
                if explicit_output
                else []
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert (
        "alternate publication slots require a separate --output directory"
        in result.stderr
    )


@pytest.fixture
def unconverged_checkpoint():
    teams = [Team(str(index), f"Team {index}", "fbs", [0.25] * 4) for index in range(3)]
    games = [
        Game(str(index), str(index), str((index + 1) % 3), "fbs", "fbs", 34, 10)
        for index in range(3)
    ]
    pmfs = {team.team_id: team.prior for team in teams}
    return Checkpoint(
        season=2023,
        name="4",
        cutoff="2023-10-21T23:59:59+00:00",
        teams=teams,
        games=games,
        conferences={"0": "ACC", "1": "SEC", "2": "SEC"},
        reference_pmfs={"Context": pmfs, "History": pmfs, "Quality of Play": pmfs},
        likelihood=load_pinned_likelihood(LIKELIHOOD_PATH),
        configuration={**CONFIGURATION, "max_iterations": 1},
        provenance={},
    )


def test_ranking_rejects_unconverged_normalized_pmfs(unconverged_checkpoint):
    with pytest.raises(
        RuntimeError, match=r"ranking BP did not converge.*'invalid_team_ids': \[\]"
    ):
        describe_checkpoint(unconverged_checkpoint, None)


def test_sensitivity_rejects_unconverged_normalized_pmfs(unconverged_checkpoint):
    with pytest.raises(
        RuntimeError,
        match=r"Neutral: sensitivity BP did not converge.*'invalid_team_ids': \[\]",
    ):
        sensitivity(
            unconverged_checkpoint,
            "ACC",
            unconverged_checkpoint.reference_pmfs["Context"],
        )
