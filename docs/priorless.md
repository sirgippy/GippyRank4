# Priorless rankings

| Family | Preseason information in the ranking |
| --- | --- |
| Predictive | Updates informative preseason expectations with current-season evidence. |
| Performance | Uses informative Context priors to anchor the network and removes each focal team's direct prior factor. |
| Priorless | Derives team and opponent quality from current-season games. Every FBS and FCS team starts with equal probability for each rank on its existing subdivision support. |

Priorless uses Historical Likelihood V1 and the same game eligibility, site
effects, subdivision orientation, rematch grouping, and belief-propagation
settings as the corresponding Performance variant. It publishes the network's
marginal posteriors directly. Teams with zero eligible games retain a uniform
PMF and receive NR. Historical data still informs the likelihood parameters.

| Variant | Evidence |
| --- | --- |
| Quality of Play | Full scoring margin |
| Quality of Record | Binary win/loss likelihood |
| Quality of Results | Full win/loss likelihood multiplied by the conditional margin likelihood raised to the production V2 exponent of 0.25 |

Each Priorless snapshot contains `inference_inputs.json` and
`included_games.csv`. The input file freezes team identities, subdivisions,
rank supports, the cutoff and game evidence hashes, exact likelihood
parameters and their provenance, and the inference configuration.
`prior_pmfs_sha256` identifies the actual uniform PMFs used. These two files
are sufficient to run inference without the informative prior or posterior,
the likelihood source artifact, or a Context checkout. Publication checks the
frozen inputs against the paired Predictive Context snapshot. Game forecasts,
retrospective game expectations, and season simulations use that publication.

## Reconstruction

```bash
OPENBLAS_NUM_THREADS=1 uv run python scripts/backfill_priorless.py
OPENBLAS_NUM_THREADS=1 uv run python scripts/validate_priorless.py --replay-workers 4
uv run python scripts/build_site_data.py
```

The explicit reconstruction command follows the retained 2026 publication
order in the site configuration. It uses the original cutoffs and frozen
source snapshots, registers successful variants, and validates existing
artifacts on rerun. Missing registered variants are rebuilt from their frozen
inputs. The audit inventory records each slot, source, cutoff,
convergence diagnostics, and output hashes. The reconstruction covered 13
retained slots and 39 variant snapshots with zero blockers. It excluded 16
retired Interim slots. Each variant used the included games from its matched
Performance publication. All runs converged in 25–138 iterations using the
retained settings. The inventory records metadata hashes, and reconstruction
verifies the published artifact hashes. Fresh replay verifies the retained
metadata hash, records the replay hash, and checks full-network PMFs and FBS
expected ranks and ordering within the #295 parity tolerances. Cached replay
results are retained only after verifying the current metadata and artifact
hashes against the inventory and matching each variant to the publish
configuration. The audit also verifies each slot's status and publication
order, matches each configured Context snapshot ID and metadata hash to the
inventory, and checks each Performance counterpart against that Context. A failed
fresh replay clears the assurance for that variant until a successful replay
restores it. The parity tolerances accommodate rounding differences between
BLAS backends.
[Reconstruction inventory](../data/processed/priorless_backfill/manifest.json)

## Validation results

Production Quality of Play reproduced the frozen November 29 #295 result.
The parity check verifies the research PMF file against the #295 manifest
before comparing the distributions.
All 266 FBS and FCS PMFs matched exactly across 1,550 eligible games. The
138 FBS expected ranks and ordering also matched exactly, as did the eligible
evidence and inference configuration. Isolation tests substitute different
preseason PMFs for both subdivisions and verify identical outputs for all
three variants. [Validation results](../data/processed/priorless_backfill/validation.json)

Comparisons use rated FBS teams at the first, middle, and last reconstructed
checkpoints. Paired values show Priorless / Performance. A larger expected-rank
SD indicates more spread between teams. Interval widths indicate uncertainty
within each team's PMF. Boundary mass averages each team's probability in
ranks 1–14 and 125–138. A uniform PMF puts 10.14% in each band.

| Checkpoint | Variant | Mean absolute rank gap | Spearman | Top 25 overlap | Expected-rank SD | Mean 80% width | Top / bottom boundary mass, Priorless vs Performance | BP iterations |
| --- | --- | ---: | ---: | ---: | --- | --- | --- | ---: |
| Sep. 8 | Play | 4.87 | 0.953 | 21 | 24.1 / 24.5 | 86.8 / 85.0 | 12.1% / 10.2% vs 12.8% / 9.2% | 28 |
| Sep. 8 | Record | 3.73 | 0.963 | 18 | 15.5 / 15.6 | 99.0 / 98.7 | 10.0% / 9.8% vs 10.5% / 9.3% | 25 |
| Sep. 8 | Results | 3.98 | 0.952 | 19 | 17.3 / 17.2 | 96.7 / 96.1 | 10.4% / 9.5% vs 10.8% / 8.8% | 26 |
| Oct. 18 | Play | 3.26 | 0.996 | 23 | 35.6 / 36.8 | 43.6 / 42.0 | 13.6% / 7.3% vs 16.4% / 7.2% | 78 |
| Oct. 18 | Record | 6.12 | 0.982 | 23 | 30.6 / 33.2 | 61.2 / 58.5 | 9.4% / 9.0% vs 13.9% / 8.7% | 48 |
| Oct. 18 | Results | 5.22 | 0.987 | 25 | 31.9 / 34.1 | 55.9 / 53.4 | 10.4% / 7.8% vs 14.6% / 7.7% | 55 |
| Nov. 29 | Play | 3.90 | 0.995 | 24 | 36.4 / 38.4 | 32.4 / 30.9 | 12.2% / 6.1% vs 15.9% / 6.8% | 138 |
| Nov. 29 | Record | 8.07 | 0.971 | 21 | 32.0 / 35.8 | 46.7 / 43.7 | 7.8% / 7.7% vs 14.3% / 8.3% | 85 |
| Nov. 29 | Results | 6.66 | 0.982 | 24 | 33.0 / 36.3 | 42.1 / 39.5 | 8.8% / 6.8% vs 14.7% / 7.6% | 98 |

Quality of Record had the largest late-season compression, the widest
intervals, and the largest expected-rank gap from its Performance
counterpart. Quality of Results fell between Record and Play on those three
measures. On November 29, the Big Ten's mean expected rank was 7.9 places
higher numerically in Priorless Play, 16.7 in Record, and 13.7 in Results.
For the SEC the corresponding shifts were 5.4, 14.2, and 11.0 places. The
validation data includes full aggregate rank distributions and conference
means, including FCS aggregate distributions.

The #295 scoring-margin experiment found that the absence of preseason
information increased FBS margin forecast CRPS by 2.11 points in weeks 1–5
relative to Predictive Context. The difference narrowed to 0.08 points in
weeks 11 and later. Limited interconference evidence could still produce
substantial shifts in conference placement. These findings describe the
scoring-margin ablation. The 2026 results here compare rankings and their
uncertainty across evidence modes without repeating the forecast study.
[Issue #295 research report](../data/research/issue_295_global_neutral/report.md)
