"""Numerical parity checks for rank distributions and rated ordering."""

import numpy as np


def mean_rank(p: np.ndarray) -> float:
    return float(p @ np.arange(1, len(p) + 1))


def parity(
    actual: dict[str, np.ndarray],
    reference: dict[str, np.ndarray],
    counts: dict[str, int],
) -> dict:
    """Check complete PMFs, means and ordering; enumerate numerical ties."""
    if actual.keys() != reference.keys():
        raise ValueError("parity population mismatch")
    cell = max(float(np.max(np.abs(actual[t] - reference[t]))) for t in actual)
    mean_errors = {
        t: abs(mean_rank(actual[t]) - mean_rank(reference[t])) for t in actual
    }
    tolerance = len(next(iter(actual.values()))) * 1e-8
    rated = sorted(t for t in actual if counts[t])
    ties, inversions = [], []
    for i, a in enumerate(rated):
        for b in rated[i + 1 :]:
            da = mean_rank(actual[a]) - mean_rank(actual[b])
            dr = mean_rank(reference[a]) - mean_rank(reference[b])
            if min(abs(da), abs(dr)) <= tolerance:
                ties.append(
                    {"first": a, "second": b, "actual_gap": da, "reference_gap": dr}
                )
            elif da * dr < 0:
                inversions.append([a, b])
    return {
        "passed": cell <= 1e-8
        and max(mean_errors.values()) <= tolerance
        and not inversions,
        "max_absolute_pmf_difference": cell,
        "max_expected_rank_difference": max(mean_errors.values()),
        "pmf_tolerance": 1e-8,
        "expected_rank_tolerance": tolerance,
        "numerical_ties": ties,
        "non_tied_order_inversions": inversions,
        "team_count": len(actual),
    }


def validate_pmfs(pmfs: dict[str, np.ndarray], support: dict[str, int]) -> None:
    if pmfs.keys() != support.keys():
        raise ValueError("PMF population mismatch")
    for team_id, p in pmfs.items():
        if (
            p.shape != (support[team_id],)
            or not np.isfinite(p).all()
            or np.any(p < 0)
            or abs(float(p.sum()) - 1) > 1e-9
        ):
            raise ValueError(f"invalid PMF: {team_id}")
