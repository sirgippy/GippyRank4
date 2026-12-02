"""Current-season ranking inference with uniform priors across the network."""

from collections.abc import Sequence
from dataclasses import replace
from functools import partial
from typing import Final

from gippyrank.performance_v1 import uniform_pmf
from gippyrank.posterior.engine import (
    Game,
    LikelihoodV1,
    PosteriorResult,
    Team,
    infer_posterior,
)
from gippyrank.quality_of_record import binary_game_factor
from gippyrank.quality_of_results import (
    QUALITY_OF_RESULTS_EVIDENCE_MODE,
    QUALITY_OF_RESULTS_MARGIN_WEIGHT,
)
from gippyrank.research.quality_of_results import blended_game_factor

PRIORLESS_VERSION: Final = "1.0"
PRIORLESS_POLICY: Final = "globally_uniform"
PRIORLESS_METHOD: Final = "uniform_prior_inference"
PRIORLESS_EVIDENCE_MODES: Final = {
    "quality_of_play": "margin",
    "quality_of_record": "win_loss",
    "quality_of_results": QUALITY_OF_RESULTS_EVIDENCE_MODE,
}


def uniform_population(teams: Sequence[Team]) -> list[Team]:
    """Keep team identities and subdivision supports and replace every prior."""
    return [replace(team, prior=uniform_pmf(len(team.prior))) for team in teams]


def infer_priorless(
    teams: Sequence[Team],
    games: Sequence[Game],
    likelihood: LikelihoodV1,
    variant: str,
    *,
    max_iterations: int,
    tolerance: float,
    damping: float,
) -> PosteriorResult:
    """Run fresh belief propagation and return the complete network marginals."""
    neutral = uniform_population(teams)
    configuration = {
        "max_iterations": max_iterations,
        "tolerance": tolerance,
        "damping": damping,
    }
    if variant == "quality_of_play":
        return infer_posterior(neutral, list(games), likelihood, **configuration)
    if variant == "quality_of_record":
        factor = partial(binary_game_factor, likelihood=likelihood)
        margin_weight = None
    elif variant == "quality_of_results":
        margin_weight = QUALITY_OF_RESULTS_MARGIN_WEIGHT
        factor = partial(
            blended_game_factor, likelihood=likelihood, margin_weight=margin_weight
        )
    else:
        raise ValueError(f"Unsupported Priorless variant: {variant}")

    return infer_posterior(
        neutral,
        list(games),
        likelihood,
        factor_builder=factor,
        factor_cache_key=(
            "priorless",
            variant,
            likelihood.beta.tobytes(),
            margin_weight,
        ),
        **configuration,
    )
