"""Quality of Results methodology identities and the production inference default."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from gippyrank.posterior.engine import Game, LikelihoodV1, Team
from gippyrank.research.quality_of_results import (
    QualityOfResultsInference,
)
from gippyrank.research.quality_of_results import (
    infer_quality_of_results as _infer,
)

QUALITY_OF_RESULTS_VARIANT: Final = "quality_of_results"
QUALITY_OF_RESULTS_EVIDENCE_MODE: Final = "outcome_and_tempered_margin"


@dataclass(frozen=True)
class QualityOfResultsMethodology:
    model: str
    version: str
    margin_weight: float
    snapshot_suffix: str


QUALITY_OF_RESULTS_V1: Final = QualityOfResultsMethodology(
    "quality_of_results_v1", "1.0", 0.40, "-performance-quality-of-results"
)
CURRENT_QUALITY_OF_RESULTS: Final = QualityOfResultsMethodology(
    "quality_of_results_v2", "2.0", 0.25, "-performance-quality-of-results-v2"
)
QUALITY_OF_RESULTS_METHODOLOGIES: Final = {
    item.model: item for item in (QUALITY_OF_RESULTS_V1, CURRENT_QUALITY_OF_RESULTS)
}
QUALITY_OF_RESULTS_DIRECTORY: Final = CURRENT_QUALITY_OF_RESULTS.model
QUALITY_OF_RESULTS_MARGIN_WEIGHT: Final = CURRENT_QUALITY_OF_RESULTS.margin_weight
QUALITY_OF_RESULTS_MODEL: Final = CURRENT_QUALITY_OF_RESULTS.model
QUALITY_OF_RESULTS_VERSION: Final = CURRENT_QUALITY_OF_RESULTS.version


def infer_quality_of_results(
    teams: list[Team] | tuple[Team, ...],
    games: list[Game] | tuple[Game, ...],
    likelihood: LikelihoodV1,
    *,
    margin_weight: float = QUALITY_OF_RESULTS_MARGIN_WEIGHT,
    max_iterations: int = 500,
    tolerance: float = 1e-9,
    damping: float = 0.35,
) -> QualityOfResultsInference:
    """Run the network at the production default or an explicit research weight."""
    return _infer(
        teams,
        games,
        likelihood,
        margin_weight,
        max_iterations=max_iterations,
        tolerance=tolerance,
        damping=damping,
    )
