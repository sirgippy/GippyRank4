# Quality of Results production snapshots

Quality of Results V2 evaluates opponent-adjusted season accomplishments with
full win/loss evidence and tempered conditional scoring-margin evidence:

`L(m | θ) = P(sign(m) | θ) × p(m | sign(m), θ)^0.25`.

λ is an exponent on the conditional margin likelihood. The win/loss likelihood
enters in full. Quality of Play uses scoring margins, and Quality of Record
uses wins and losses alone. Quality of Results emphasizes wins and losses while
retaining evidence from the score in the opponent-aware model.

## Methodology history

V1 used λ = 0.40. V2 lowers it to **λ = 0.25** after practical use in poll ballots
showed that V1 gave demonstrated playing ability more emphasis than intended.
This is a normative choice about crediting season accomplishments, informed by
the earlier research at λ = 0.25. V2 retains the same likelihood construction,
Historical Likelihood V1, Context priors, game network and prior stripping.

## Supported interface

`gippyrank.quality_of_results` centrally defines the fixed margin weight,
`quality_of_results_v2` model, `2.0` model version, `quality_of_results` variant,
and `outcome_and_tempered_margin` evidence mode. Production snapshots always use
the fixed value. For research or diagnostics, the underlying
`infer_quality_of_results` function accepts an explicit `margin_weight` and uses
the same inference implementation.

The snapshot interface is:

```python
from pathlib import Path
from gippyrank.quality_of_results_snapshot import (
    build_quality_of_results_snapshot,
    validate_quality_of_results_against_context,
)

root = Path("/path/to/GippyRank4").resolve()
context = root / "data/processed/snapshots/2026/<context-id>/predictive/context"
snapshot = build_quality_of_results_snapshot(context, root=root)
validate_quality_of_results_against_context(context, snapshot.directory, root=root)
```

Both functions accept a `Snapshot` or directory for their snapshot arguments.
The validator requires the frozen repository root and performs no inference.
It validates V1 and V2 snapshots against their declared methodology. Weekly and
site publication require V2.
The builder accepts `output_root` and a timezone-aware `generation_timestamp`;
the default timestamp is the actual UTC build time. It refuses to overwrite an
existing output directory. Use validation to consume a retained output or choose
a separate output root for a repeat build.

## Required frozen inputs

Provide a valid, converged Predictive Context snapshot with its metadata,
`included_games.csv`, `posterior_pmfs.csv`, `rankings.csv`, and `diagnostics.json`.
The corresponding versioned Context prior CSV must remain present under the
repository root. Historical Likelihood V1 must match the source hash; sources
with explicitly supplied parameters must retain their authenticated parameters.
The exact source BP configuration is reused. No games, priors, or external data
are fetched or refreshed.

Validation covers source identity and prior artifact hashes, full network
population and PMFs, included-game identity/hash and cutoff, FCS fallback handling,
likelihood provenance, supported inference settings, and source convergence.
Modern Context snapshots must retain all four semantic identity fields for game
rows, game IDs, prior PMFs and inference configuration. For legacy snapshots that
predate all four fields, these are derived from the retained artifacts and BP
diagnostics in memory, following the existing Quality of Record convention.
This compatibility path requires a declared `legacy_first_response` or
`legacy_unverified_availability` source contract. Legacy sources lack the newer
original row-level checksum; this derivation cannot
authenticate historical score changes against a checksum they never recorded.
Partially missing modern identities fail closed. Source artifacts are never
rewritten. Previously supported Quality of Play/Record artifacts are unaffected.

## Standalone commands

Use `uv` with the repository's `.python-version` pin. For example, from the root:

```bash
uv run python scripts/build_quality_of_results_snapshot.py \
  --context data/processed/snapshots/2026/2026-weekly-2026-10-25T12-59-22.246522Z-context-v1.4/predictive/context \
  --output-root /tmp/quality-of-results
```

The output directory is:

`<output-root>/<season>/<logical-context-id>/performance/quality_of_results_v2/`

The default output root is `data/processed/snapshots`. The snapshot ID appends
`-performance-quality-of-results-v2` to the same logical Context base used by the
other Performance variants. Source paths and an explicit `--output-root` are
resolved relative to `--root` (the repository by default); absolute paths work.

Independently validate a saved result:

```bash
uv run python scripts/build_quality_of_results_snapshot.py \
  --context data/processed/snapshots/2026/2026-weekly-2026-10-25T12-59-22.246522Z-context-v1.4/predictive/context \
  --validate /tmp/quality-of-results/2026/2026-weekly-2026-10-25T12-59-22.246522Z-context-v1.4/performance/quality_of_results_v2
```

## Artifact contract

| Artifact | Contents |
| --- | --- |
| `metadata.json` | Model/schema IDs, fixed weight, evidence mode, cutoffs, generation time, frozen source identities/hashes, prior/likelihood provenance, BP configuration, population counts and artifact hashes |
| `included_games.csv` | Unmodified copy of the source game evidence |
| `posterior_pmfs.csv` | Complete prior-stripped FBS Performance distributions |
| `blended_context_posterior_pmfs.csv` | Complete FBS/FCS network posterior before stripping |
| `rankings.csv`, `rankings.json` | Expected-rank ordering and established Performance summaries, identities, records when present, rated status and evidence counts |
| `diagnostics.json` | Convergence, iteration count, terminal message delta, raw/grouped factor counts, every team's eligible-game count and runtime |

Rated teams sort by expected rank, then team name and canonical ID, following
existing production Performance conventions. Teams without eligible evidence
remain unrated with uniform PMFs. The source opponent network, venues, rematch
grouping and FBS/FCS supports are preserved. The output validator checks both
PMF sets, recomputes prior stripping and rankings, verifies the CSV/JSON
representations and evidence counts, and enforces convergence within the declared
configuration. Artifacts are written to a temporary sibling and moved to the
final directory only after validation succeeds.

## Retained publications and parity

Weekly publication generates Quality of Results alongside Quality of Play and
Quality of Record. The historical reconstruction uses each retained in-season
publication's frozen Context source. It includes Official publications and
Interims kept by the publication policy. The V2 migration reconstructed all 13
eligible slots, Official Weeks 2 through 14 of the 2026 season. The inventory
excluded 16 retired Interim slots and had zero blockers. The
[reconstruction manifest](../data/processed/quality_of_results_backfill/manifest.json)
records source identities, evidence hashes and validation results. To validate
the current inventory and regenerate the website and publication export, run this command.

```bash
uv run python scripts/backfill_quality_of_results.py
```

The V2 outputs exactly reproduced the frozen issue #242 FBS PMFs at λ = 0.25
for all eight comparable publications. The parity test verifies the reference
hashes, matching inputs, eligible counts, FBS PMFs, expected ranks and ordering.
It reads committed results and uses the established `1e-8` per-cell and
`rank_count × 1e-8` expected-rank gates.

```bash
uv run pytest -q tests/test_quality_of_results_backfill.py -k frozen_issue_242
```

The [V1 Week 9 parity report](../data/validation/quality_of_results_v1_parity.json)
records the original λ = 0.40 validation. To reproduce that check, pass the V1
snapshot and matching issue #269 checkpoint to
`scripts/check_quality_of_results_parity.py --snapshot ... --reference ...`.
