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


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        ("changed artifact", "PMF artifact hash differs from manifest"),
        ("non-finite FCS PMF", "must be finite and nonempty"),
        ("truncated FCS PMF", "rank support mismatch"),
    ],
)
def test_frozen_parity_rejects_invalid_research_pmfs(
    tmp_path, monkeypatch, damage, reason
):
    import gzip
    import json
    import runpy
    from pathlib import Path

    from gippyrank.posterior.snapshots import sha256
    from gippyrank.research.issue_295_checkpoints import load_frozen_current
    from gippyrank.research.issue_295_neutral import read_jsonl

    root = Path(__file__).resolve().parents[1]
    validate = runpy.run_path(str(root / "scripts/validate_priorless.py"))
    original = root / validate["OUTPUT"] / "ranking_pmfs.jsonl.gz"
    research_path = tmp_path / original.name
    manifest = json.loads(original.with_name("manifest.json").read_bytes())
    monkeypatch.setitem(validate["frozen_parity"].__globals__, "OUTPUT", tmp_path)

    if damage == "changed artifact":
        research_path.write_bytes(original.read_bytes() + b"\n")
    else:
        checkpoint, _ = load_frozen_current(root)
        rows = [
            row
            for row in read_jsonl(original)
            if all(row[key] == value for key, value in checkpoint.key.items())
        ]
        fcs_ids = {
            team.team_id for team in checkpoint.teams if team.subdivision == "fcs"
        }
        fcs = next(row for row in rows if row["team_id"] in fcs_ids)
        fcs["pmf"] = (
            [float("nan")] * len(fcs["pmf"])
            if damage == "non-finite FCS PMF"
            else [1.0]
        )
        with gzip.open(research_path, "wt", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
        manifest["outputs"][research_path.name]["sha256"] = sha256(research_path)
    research_path.with_name("manifest.json").write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match=reason):
        validate["frozen_parity"]()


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
    from gippyrank.snapshot_artifacts import ranking_order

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
        rows.sort(key=ranking_order)
        for index, row in enumerate(rows, 1):
            row["display_rank"] = index if row["rated"] else "NR"
        return rows

    monkeypatch.setattr(priorless_snapshot, "_rankings", tied_rankings)
    priorless_snapshot.validate_priorless_against_context(context, snapshot, root=root)
