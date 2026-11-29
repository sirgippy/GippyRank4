"""Central production identifiers used by the public methodology page.

These values describe the contracts that the publication pipeline exposes.  A
small, JSON-ready projection is generated into ``site/data`` so the static
site can display the same identifiers without importing model code in the
browser.

The current production identifiers and the identifiers accepted from retained
historical artifacts are intentionally separate.  A new production version
must not make an older, valid publication impossible to rebuild.
"""

from __future__ import annotations

from typing import Final

METHODOLOGY_SCHEMA_VERSION: Final = "1.0"

SITE_SCHEMA_VERSION: Final = "1.0"
SNAPSHOT_SCHEMA_VERSION: Final = "1.0"
TEAM_SEASON_SCHEMA_VERSION: Final = "1.0"
WEEKLY_GAME_SCHEMA_VERSION: Final = "1.0"
PREDICTION_SCHEMA_VERSION: Final = "1.0"
PERFORMANCE_SCHEMA_VERSION: Final = "1.0"
SEASON_SIMULATION_SCHEMA_VERSION: Final = "1.0"

# Context 1.4 is the active production specification. Earlier Context
# publications remain valid historical inputs through SUPPORTED_* below.
CONTEXT_PRIOR_VERSION: Final = "1.4"
# Compatibility alias for research scripts and serialized validation reports
# produced before activation.  New artifacts must use CONTEXT_PRIOR_VERSION.
CONTEXT_PRIOR_CANDIDATE_VERSION: Final = "1.3"
HISTORY_PRIOR_VERSION: Final = "1.1"
HISTORICAL_LIKELIHOOD_VERSION: Final = "V1"
# Immutable bytes of the V1 likelihood used by retained hindsight backfills.
HISTORICAL_LIKELIHOOD_SHA256: Final = (
    "89eff21a304939a62beed6fd58dd642e0e4dbba698d7bdaa9aaca9f09f2de153"
)
RETROSPECTIVE_GAME_EXPECTATIONS_VERSION: Final = "2.0"
RETROSPECTIVE_CONDITIONING: Final = "selected_snapshot_full_posterior_including_game"
POSTERIOR_VERSION: Final = "V1"
PERFORMANCE_VERSION: Final = "1.0"
SEASON_SIMULATION_VERSION: Final = "hierarchical_latent_state_v1"

PRODUCTION_MODEL_VERSIONS: Final[dict[str, str]] = {
    "context_prior": CONTEXT_PRIOR_VERSION,
    "history_prior": HISTORY_PRIOR_VERSION,
    "historical_likelihood": HISTORICAL_LIKELIHOOD_VERSION,
    "posterior": POSTERIOR_VERSION,
    "performance": PERFORMANCE_VERSION,
    "season_simulation": SEASON_SIMULATION_VERSION,
}

PRODUCTION_SCHEMA_VERSIONS: Final[dict[str, str]] = {
    "site": SITE_SCHEMA_VERSION,
    "snapshot": SNAPSHOT_SCHEMA_VERSION,
    "team_season": TEAM_SEASON_SCHEMA_VERSION,
    "weekly_game": WEEKLY_GAME_SCHEMA_VERSION,
    "prediction": PREDICTION_SCHEMA_VERSION,
    "performance": PERFORMANCE_SCHEMA_VERSION,
    "season_simulation": SEASON_SIMULATION_SCHEMA_VERSION,
}

# Keep superseded identifiers in these sets when a production contract is
# advanced.  The exporter uses these sets for source-artifact validation; the
# PRODUCTION_* mappings above remain the current values shown on the site.
SUPPORTED_ARTIFACT_MODEL_VERSIONS: Final[dict[str, frozenset[str]]] = {
    "context_prior": frozenset({"1.2", "1.3", CONTEXT_PRIOR_VERSION}),
    "history_prior": frozenset({HISTORY_PRIOR_VERSION}),
    "historical_likelihood": frozenset({HISTORICAL_LIKELIHOOD_VERSION}),
    "posterior": frozenset({POSTERIOR_VERSION}),
    "performance": frozenset({PERFORMANCE_VERSION}),
    "season_simulation": frozenset({SEASON_SIMULATION_VERSION}),
}

SUPPORTED_ARTIFACT_SCHEMA_VERSIONS: Final[dict[str, frozenset[str]]] = {
    "site": frozenset({SITE_SCHEMA_VERSION}),
    "snapshot": frozenset({SNAPSHOT_SCHEMA_VERSION}),
    "team_season": frozenset({TEAM_SEASON_SCHEMA_VERSION}),
    "weekly_game": frozenset({WEEKLY_GAME_SCHEMA_VERSION}),
    "prediction": frozenset({PREDICTION_SCHEMA_VERSION}),
    "performance": frozenset({PERFORMANCE_SCHEMA_VERSION}),
    "season_simulation": frozenset({SEASON_SIMULATION_SCHEMA_VERSION}),
}


def production_methodology_metadata() -> dict[str, object]:
    """Return the stable metadata projection consumed by the static site."""
    from gippyrank.quality_of_results import (
        CURRENT_QUALITY_OF_RESULTS,
        QUALITY_OF_RESULTS_VARIANT,
    )

    return {
        "schema_version": METHODOLOGY_SCHEMA_VERSION,
        "model_versions": dict(PRODUCTION_MODEL_VERSIONS),
        "schema_versions": dict(PRODUCTION_SCHEMA_VERSIONS),
        "feature_status": {"season_simulation": "shipped"},
        "model_corrections": {
            "context_prior": "issue_172_repaired_db_transfer_coverage"
        },
        QUALITY_OF_RESULTS_VARIANT: {
            "model": CURRENT_QUALITY_OF_RESULTS.model,
            "model_version": CURRENT_QUALITY_OF_RESULTS.version,
            "margin_weight": CURRENT_QUALITY_OF_RESULTS.margin_weight,
        },
    }
