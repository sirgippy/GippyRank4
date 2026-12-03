# Publication export

The public Pages site serves three types of static JSON. Start at
[publications.json](https://sirgippy.github.io/GippyRank4/api/publications.json).
To regenerate the files locally, run `uv run python scripts/build_site_data.py`.
The output is written to `site/api/`.

| Path relative to `/api/` | Contents |
| --- | --- |
| `publications.json` | Retained publications, site defaults, and resource paths |
| `rankings/<snapshot-id>.json` | One complete published FBS ranking table |
| `predictions/<predictive-snapshot-id>/<week>.json` | One published schedule week with available predictions |

The comprehensive V1 API at `/api/v1/` has been retired. Team seasons,
distributions, retrospective game evaluations, and season outlooks remain
available through the website.

## Select a publication

Each inventory entry identifies the season, slot, display label,
effective cutoff, publication status, and model metadata for one snapshot.
The `ranking_family` and `ranking_variant` pair identifies the methodology.

| Family | Variants |
| --- | --- |
| `predictive` | `context`, `history` |
| `performance` | `quality_of_play`, `quality_of_record`, `quality_of_results` |
| `priorless` | `quality_of_play`, `quality_of_record`, `quality_of_results` |

For the website's current selection, start with `default_season` and
`default_publication_slot`. The website opens Predictive Context by default.
If the default slot is null or lacks the selected methodology, take the first
matching entry in inventory order for that season. To select an Official checkpoint,
filter for `publication_status == "official"`. The value `temporary` denotes
an Interim, which is retained until superseded by a later Official publication
unless pinned. Use `snapshot_id` for an exact historical selection.
A preseason publication can have a null `effective_cutoff`.

Ranking tables provide the published order, including unrated teams marked
`NR`, as well as the modeled win-loss record and any ties. The record covers
the games included by the publication. Expected and median rank and the
50%, 80%, and 95% intervals summarize the published posterior over rank
positions. Top-5, Top-10, and Top-25 probabilities are fractions in `[0, 1]`.
Movement is relative to the compatible Official checkpoint identified by
`comparison_snapshot_id` in the inventory. Positive `rank_change` means an
improvement. When no numeric movement applies, use `rank_change_status`.

## Read weekly predictions

Each Predictive entry has a `prediction_weeks` map from published week keys
to file paths. Performance and Priorless entries point to the corresponding
Context entry through `predictive_snapshot_id`. A week contains all games
published in that snapshot for that week. `date` gives the scheduled kickoff
when `date_display_mode` is `local_time`, a UTC calendar date anchor when
the mode is `utc_calendar`, or null when no date is available.

The game state, score, and prediction come from the selected publication.
A historical week preserves the information available at its original cutoff.
`score` is null when a final score was unavailable and `prediction` is null
when the publication has no supported forecast for that game. This also covers
games already completed in the selected snapshot. To retrieve their earlier
forecasts, select a publication from before the game.

Margin is **home points minus away points**, including at neutral sites.
The expected and median margin and the central 50%, 80%, and 95% intervals
are in points. The home, away, and tie probabilities are fractions in
`[0, 1]`. The continuous margin model assigns zero probability to an exact
tie, so the two win probabilities sum to one.

## Examples

The examples use `curl`, Python via `uv`, and `jq`. Inventory resource paths
are relative to the export base, including for GitHub Pages project sites.

```bash
base=https://sirgippy.github.io/GippyRank4/api
inventory=$(curl -fsS "$base/publications.json")

# Latest published Priorless Quality of Results for the default season.
latest=$(uv run python -c '
import json
import sys
from datetime import UTC, datetime

inventory = json.load(sys.stdin)
matches = (
    entry for entry in inventory["publications"]
    if entry["season"] == inventory["default_season"]
    and entry["ranking_family"] == "priorless"
    and entry["ranking_variant"] == "quality_of_results"
)

def cutoff(entry):
    value = entry["effective_cutoff"]
    return datetime.fromisoformat(value) if value else datetime.min.replace(tzinfo=UTC)

print(max(matches, key=cutoff)["rankings_path"])
' <<< "$inventory")
curl -fsS "$base/$latest"

# Compare the same team across methodologies for the current slot.
jq -r '
  .default_publication_slot as $configured | .default_season as $season
  | [.publications[] | select(.season == $season)] as $season_entries
  | [$season_entries[] | select(.ranking_family == "predictive"
      and .ranking_variant == "context")] as $context
  | (([$context[] | select(.publication_slot == $configured)][0] // $context[0])
      | .publication_slot) as $slot
  | $season_entries[] | select(.publication_slot == $slot)
  | [.ranking_family, .ranking_variant, .rankings_path] | @tsv
' <<< "$inventory" | while IFS=$'\t' read -r family variant path; do
  curl -fsS "$base/$path" | jq --arg family "$family" --arg variant "$variant" '
    .rankings[] | select(.team_id == "333")
    | {$family, $variant, team_name, display_rank, expected_rank}
  '
done

# Predictive History rankings and Week 3 predictions as published for Week 2.
historical=$(jq -c '
  .publications[] | select(.season == 2026 and .publication_slot == "2026-09-08"
    and .ranking_family == "predictive" and .ranking_variant == "history")
' <<< "$inventory")
curl -fsS "$base/$(jq -r '.rankings_path' <<< "$historical")"
curl -fsS "$base/$(jq -r '.prediction_weeks["3"]' <<< "$historical")"
```

See the [deployment measurements](publication_export_measurement.md) for the
retained inventory and archive sizes before and after the change.
