"""Shared inference and artifact utilities for the global preseason ablation."""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from gippyrank.performance_v1 import uniform_pmf
from gippyrank.posterior.engine import (
    Game,
    LikelihoodV1,
    PosteriorResult,
    Team,
    infer_posterior,
)
from gippyrank.research.issue_201_prebowl_forecast import canonical_json, sha256_file

OUTPUT = Path("data/research/issue_295_global_neutral")


def infer_neutral(
    teams: Sequence[Team],
    games: Sequence[Game],
    likelihood: LikelihoodV1,
    configuration: dict[str, Any],
) -> PosteriorResult:
    """Start a fresh BP solve with uniform PMFs over every team's own support."""
    neutral = [replace(team, prior=uniform_pmf(len(team.prior))) for team in teams]
    return infer_posterior(neutral, list(games), likelihood, **configuration)


def diagnostics(result: PosteriorResult, teams: Sequence[Team]) -> dict[str, Any]:
    if set(result.pmfs) != {team.team_id for team in teams}:
        raise ValueError("posterior population differs from the input population")
    invalid = []
    for team in teams:
        pmf = result.pmfs[team.team_id]
        if (
            pmf.shape != team.prior.shape
            or not np.isfinite(pmf).all()
            or (pmf < 0).any()
            or not np.isclose(pmf.sum(), 1, rtol=0, atol=1e-8)
        ):
            invalid.append(team.team_id)
    return {
        "converged": result.converged,
        "iterations": result.iterations,
        "max_message_delta": result.max_message_delta,
        "invalid_team_ids": invalid,
        "raw_game_factors": result.raw_game_factor_count,
        "unique_pair_factors": result.unique_pair_factor_count,
        "warnings": list(result.warnings),
    }


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        yield from map(json.loads, handle)


def write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with (
        path.open("wb") as raw,
        gzip.GzipFile(
            filename="", mode="wb", fileobj=raw, compresslevel=6, mtime=0
        ) as out,
    ):
        for row in rows:
            out.write((canonical_json(row) + "\n").encode("utf-8"))


def checked_hash(path: Path, expected: str) -> str:
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"frozen input has changed: {path}")
    return actual


def pmf_records(
    key: dict[str, Any],
    teams: Sequence[Team],
    games: Sequence[Game],
    result: PosteriorResult,
) -> Iterable[dict[str, Any]]:
    rated = {team_id for game in games for team_id in (game.home_id, game.away_id)}
    for team in teams:
        pmf = result.pmfs[team.team_id]
        if team.team_id not in rated and not np.allclose(
            pmf, uniform_pmf(len(team.prior)), atol=1e-15, rtol=0
        ):
            raise ValueError(
                f"unrated neutral team {team.team_id} lost its uniform PMF"
            )
        yield {
            **key,
            "team_id": team.team_id,
            "subdivision": team.subdivision,
            "rated": team.team_id in rated,
            "pmf": pmf.tolist(),
        }
