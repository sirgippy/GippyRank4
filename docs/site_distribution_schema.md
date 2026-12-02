# Site distribution artifact contract

Site Schema V1 remains compatible for Ranking Uncertainty Visualization: each
published manifest entry additionally exposes a relative `distribution_path`.
The ranking snapshot JSON remains a compact table payload. The linked file is
loaded only when a visitor opens a team's uncertainty detail.

The manifest registry supports `predictive`, `performance`, and `priorless`. Predictive
entries carry `prior_family` (`context` or `history`); Performance entries do
not carry a prior family and instead expose `anchor_family: "context"`,
`model_version: "1.0"`, and `method: "prior_stripping"`.

Each Predictive manifest entry also carries the build-time resolved
`preseason_snapshot_id`, `preseason_display_label`, and
`preseason_distribution_path` for the official published preseason artifact
with the same season and `prior_family`. The preseason entry points to itself.
If an isolated publication configuration has no matching preseason artifact,
these fields are null and the browser omits the comparison; the exporter never
guesses a relationship from snapshot IDs, file order, or dates. Performance
entries do not receive preseason-reference fields.

Predictive entries additionally provide `preseason_team_seasons_path` and a
`season_trajectory_path`. The trajectory is specific to that selected
publication: it starts with the matching preseason point, contains official
weekly checkpoints only, and ends with the selected snapshot. An interim
selection is included as that endpoint, but historical interim publications
are omitted. A historical snapshot artifact cannot expose a later published
belief point. Each team checkpoint explicitly carries its expected rank,
central intervals, inclusive central-80% width, width change from the prior
meaningful checkpoint, and Top 5/10/25 probabilities so browser rendering
does not have to infer uncertainty movement from labels or file order.

Each `site/data/distributions/<snapshot-id>.json` artifact is deterministic,
compact JSON with this contract:

```json
{
  "schema_version": "1.0",
  "snapshot_id": "2026-preseason-context",
  "rank_count": 138,
  "teams": {
    "194": {
      "pmf": [0.01, 0.03],
      "summary": {
        "expected_rank": 7.4,
        "median_rank": 6,
        "modal_rank": 4,
        "interval_50": [3, 10],
        "interval_80": [1, 19],
        "interval_95": [1, 37],
        "interval_widths": {"50": 8, "80": 19, "95": 37},
        "rank_1_probability": 0.04,
        "top5_probability": 0.41,
        "top10_probability": 0.63,
        "top25_probability": 0.89
      }
    }
  }
}
```

`pmf[i]` is the probability of final/latent rank `i + 1`; rank 1 is always
the leftmost/best rank. Performance rows also preserve `rated` and
`eligible_games`. A zero-game Performance row has a uniform PMF, `rated: false`,
and `display_rank: "NR"`; it is ordered after rated teams and never enters Top
25. Intervals use the established discrete left-CDF
quantiles: 50% = 25th–75th percentiles, 80% = 10th–90th, and 95% =
2.5th–97.5th. Widths are inclusive counts of ranked positions.

The exporter reads `posterior_pmfs.csv` only. It requires one complete,
normalized PMF for every FBS team in the selected ranking summary and rejects
missing, duplicate, non-finite, out-of-range, non-contiguous, or inconsistent
data. It does not infer, alter, or renormalize posterior probabilities.

Future-game predictions are intentionally absent from the initial ranking
snapshot JSON.  They remain in the lazy team-season payload; the manifest
reports `future_prediction_count`, `future_prediction_bytes`, and aggregate
`payload_stats.lazy_future_prediction_bytes` so publication reviews can track
the incremental payload separately from the rankings-page payload. Issue-46
adds fixed-grid display data inside that same lazy payload; exact predictive
summaries remain the source of truth and are not reconstructed from bins.

The completed-game display adds 40 fixed-scale integer rank weights per
modeled FBS team-game. It represents the discrete rank support as unit-width
rank cells and divides the full rank axis into 40 equal-width intervals;
probability mass is split between display intervals according to cell overlap,
rather than assigning each rank wholly to one bucket. The future-game display
uses 40 CDF-derived integer
weights on the fixed `-40 ... +40` home-minus-away margin axis plus explicit
lower and upper tail weights. The shared axis metadata declares the scale
(`1000`) and the convention that weights are divided by that scale. For large
mixtures, the future CDF values are evaluations of the deterministic
256-component display approximation; small mixtures are evaluated directly.
All display weights are presentation-only; exact completed-game summaries,
percentiles, grades, and ranking outputs remain authoritative outside these
compressed arrays.
The manifest's `future_prediction_bytes` includes the display representation,
and `payload_stats.initial_rankings_page_bytes` remains the ranking snapshot
total, so the rankings page does not load these data.

## Performance variants

Performance manifest and snapshot entries expose `performance_variant` as
`quality_of_play` or `quality_of_record`, plus `evidence_mode` (`margin` or
`win_loss`). Legacy Performance entries default to Quality of Play. The family
remains `performance`; variant joins publication identity and official movement
comparison keys. Predictive entries continue using `prior_family`. Rank PMF and
summary schemas are identical for both variants. Existing Performance IDs and
URLs remain valid; browser links may add `variant=quality_of_record`.


Priorless entries expose `ranking_variant`, `evidence_mode`, and
`prior_policy: "globally_uniform"`. The variant identifies the corresponding
Quality of Play, Quality of Record, or Quality of Results evidence. Movement
compares Priorless publications within the same variant. The paired Predictive
Context snapshot supplies game forecasts and season simulation.


## Deployed browser data transport

Local exports use ordinary JSON and the file paths described above. In the
Pages deployment, `data/manifest.json` remains ordinary JSON at the same URL.
A manifest declaring `artifact_transport_version: "2.0"` can point to gzip
files ending in `.json.gz`. Consumers should read current artifact paths from
the manifest and from the linked artifacts, decompress gzip responses once,
and parse the resulting JSON. The decoded artifacts retain Site Schema V1.
When a Performance or Priorless team-season payload matches paired Context
apart from the snapshot ID, both entries link to the same payload. The
entry's `team_seasons_source_snapshot_id` gives the expected ID in that
payload. Use the entry's own snapshot ID for its rankings and distributions.
The former direct JSON artifact URLs are superseded by those manifest links.
The Python publication store accepts local and deployed encodings. For public
ranking and schedule consumers, see the [publication export guide](api.md).
