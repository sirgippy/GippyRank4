# GippyRank Static JSON API V1

GippyRank's public API is a static, read-only JSON interface hosted by the
same GitHub Pages deployment as the human-facing site. It is generated during
the reviewed site export from validated publication artifacts. Consumers do
not need repository access, a Python process, a database, model execution, or
a separately hosted service.

The API base path is:

```text
https://sirgippy.github.io/GippyRank4/api/v1/
```

The generated files are also available locally under `site/api/v1/` after:

```bash
uv run python scripts/build_site_data.py
```

## Discovery

Start with `index.json`, then read `publications.json`:

```bash
curl 'https://sirgippy.github.io/GippyRank4/api/v1/index.json'
curl 'https://sirgippy.github.io/GippyRank4/api/v1/publications.json'
```

`publications.json` contains a `publications` array and one entry per approved
snapshot. Each entry includes the season, exact snapshot ID, publication slot,
official or temporary status, display label, ranking family, predictive prior
when applicable, requested/effective cutoff, model metadata, and `links` to
the ranking, week, and season-outlook resources plus stable team/game path
templates. Links are relative to the API base path.

There is no implicit latest or fallback snapshot. Select the exact snapshot
and preserve the distinction between:

- Predictive Context: current predictive ranking using the Context prior.
- Predictive History: current predictive ranking using the History prior.
- Performance / Quality of Play: observed scoring-margin evidence, with
  `performance_variant: quality_of_play`.
- Performance / Quality of Record: observed wins and losses, with
  `performance_variant: quality_of_record` and `evidence_mode: win_loss`.
- Performance / Quality of Results: full win/loss evidence with the conditional
  scoring-margin likelihood raised to an exponent of `0.25`, with
  `performance_variant: quality_of_results`, `evidence_mode: outcome_and_tempered_margin`,
  `model: quality_of_results_v2`, `model_version: "2.0"`, and `margin_weight: 0.25`.

All three Performance variants are Context-anchored with the focal prior stripped.
An older Performance artifact without a variant means Quality of Play; its
snapshot ID and resources remain valid. Select the desired variant from the
inventory and use its exact snapshot ID in resource paths. Convenience selectors
with `family=performance` and no variant retain Quality of Play semantics.

Priorless entries use `ranking_family: priorless`, `ranking_variant` for the same
three evidence modes, and `prior_policy: globally_uniform`. The
`source_context_snapshot_id` identifies the frozen publication context and
the source of game forecasts and season simulations. Priorless rankings are
computed from current-season games starting with uniform team priors.

To discover available Performance Quality of Results publications:

```bash
curl -s https://sirgippy.github.io/GippyRank4/api/v1/publications.json | jq '.publications[] | select(.performance_variant == "quality_of_results") | {snapshot_id, model, model_version, margin_weight, links}'
```

All retained in-season Quality of Results publications use V2. During the
migration from V1, the publication slots kept their IDs and the reconstructed
snapshots received new IDs ending in `-performance-quality-of-results-v2`.
Use discovery to obtain the current snapshot ID for a slot.
Official and temporary publications are both explicit in the inventory.
Historical snapshots remain bounded by their effective cutoff; later scores,
game states, performance results, and predictions are not substituted into an
older publication.

## Resources

| Resource | Purpose |
| --- | --- |
| `index.json` | API version, schema, counts, and entry-point links |
| `publications.json` | Small publication inventory and resource links |
| `rankings/<snapshot-id>.json` | One published ranking table and metadata |
| `rankings/<snapshot-id>/weeks.json` | Week inventory and counts |
| `rankings/<snapshot-id>/weeks/<week>.json` | One canonical game-centric week |
| `rankings/<snapshot-id>/games/<game-id>.json` | One canonical game |
| `rankings/<snapshot-id>/teams/<team-id>.json` | One team ranking and rank PMF |
| `rankings/<snapshot-id>/teams/<team-id>/season.json` | One team's schedule and outlook |
| `rankings/<snapshot-id>/season-outlook.json` | Published regular-season outlooks |

Subordinate resources identify their source publication in `publication`.
Priorless inventory entries and team rankings link to the paired Predictive
Context week, game, team-season, and season-outlook resources. Follow those
links for schedules and projections, and use the Priorless ranking or team
ranking resource for Priorless ranks and uncertainty. Existing Predictive
and Performance resource URLs are unchanged. Team and game identifiers are
stable IDs. Each week includes every scheduled game, including games without
a supported prediction.

## Agent workflow: one week's expected margins

An automated consumer can retrieve one week's compact, canonical payload:

```bash
curl 'https://sirgippy.github.io/GippyRank4/api/v1/publications.json'
curl 'https://sirgippy.github.io/GippyRank4/api/v1/rankings/2026-weekly-2026-09-13T12-02-55.255941Z-context/weeks/3.json'
```

For a future game, `prediction.expected_home_margin` and
`prediction.median_home_margin` use the explicit, stable orientation **home
minus away**, in points. The payload also includes home/away win probabilities,
neutral-site state, kickoff, team IDs/names, intervals, and game state. A
future game without a supported prediction remains in `games` with
`prediction: null` and no invented margin.

Completed games expose scores and, where published, performance evidence.
That evidence describes the observed game and is not an intermediate team
quality or Elo-style rating.

## Snapshot and resource semantics

The ranking resource contains only ranking rows and normal public metadata; it
does not bundle rank PMFs, schedules, all games, or season simulations. Fetch a
team or game resource when that detail is needed. JSON files are deterministic
and are safe to cache as immutable publication artifacts.

The site exporter is the only publication step:

```text
reviewed publication artifacts
    -> scripts/build_site_data.py
    -> site/data and site/api/v1
    -> existing GitHub Pages deployment
```

The exporter performs no CFBD acquisition, model execution, live updates, or
runtime request handling. The human-facing site and static API are two views
over the same approved publication state.

Pages serves all pre-Priorless snapshot IDs at their original API URLs as
ordinary JSON. For new snapshot IDs, the inventory and ranking tables remain
ordinary JSON, as does the week inventory. Links to larger resources can end
in `.json.gz`. Download them as gzip files, decompress once, and parse the
result as JSON. The payload schema is V1 in either encoding. Use
`links.week` with the week inventory's `key` when that template is present.
Entries without the template use `rankings/<snapshot-id>/weeks/<week>.json`.
Read the other resource paths from `links`. A Priorless entry can link to
ordinary JSON for its paired older Context schedule and gzip for its own team
distributions.

Both formats export identical ranking values and retain publication and source
metadata. Local exports from `scripts/build_site_data.py` use ordinary JSON
throughout. CI checks the deployment archive against the Pages limit,
including capacity for another weekly publication sized like the latest.
