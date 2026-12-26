# Weekly game artifact contract

Issue 50 adds a lazy weekly artifact for every published ranking snapshot:

```text
data/week-games/<snapshot-id>.json
```

The manifest exposes its path, byte size, game count, and week count.  The
rankings page does not load this artifact; its size is reported under
`payload_stats.lazy_week_games_bytes`.

Each weekly artifact also contains a snapshot-local `team_rankings` lookup.
Rated FBS teams carry their selected publication `display_rank`; unrated FBS
teams carry `NR`, and unsupported/FCS teams are absent.  Games carry the
build-time `marquee` boolean and `marquee_reasons` list.  Marquee V1 is one
authoritative rule: two rated Top-40 teams qualify, or an upcoming game with
at least one rated Top-40 team and an absolute canonical expected home margin
strictly below 15 points.  Completed games never receive a fabricated
prediction.  The artifact records this contract in `marquee_rule`.

## Snapshot and week semantics

`week` is copied from the processed CFBD schedule. CFBD restarts numbering in
the postseason, so regular-season Week 1 keeps the key `1` and Postseason Week 1
uses `postseason-1` in the schedule URL and publication export. Postseason weeks
follow all regular-season weeks. Within each part of the season, numeric weeks
including Week 0 sort before named or missing weeks. Games in a week sort by
UTC kickoff timestamp, stable game ID, and team IDs. The browser preserves
that order when grouping cards by local calendar date. Kickoff labels and
grouping use the same browser-local timezone. Snapshot cutoff timestamps
remain explicitly UTC.

Kickoff certainty comes from CFBD's `startTimeTBD` flag. A confirmed kickoff
(`false`) is displayed and grouped using the browser-local timestamp, while a
TBD kickoff (`true`) remains date-only on its source UTC calendar day. Legacy
frozen schedules without the flag keep their established display policy for
reproducible historical artifacts.
The manifest's `default_week` selects the earliest available week for preseason
snapshots, the publication-labeled week when one is present, and otherwise the
latest week represented by the snapshot cutoff.  An explicit browser `week`
query parameter always takes precedence.

Single-game predictions cover scheduled regular-season and postseason games
involving an FBS team. Bowls and playoff games use the same posterior and
venue rules as regular-season games once both opponents are known and supported.
Postseason games stay outside the regular-season win totals and schedule
accounting in Season Simulation V1.

The selected snapshot controls game state:

- `completed`: the score is known at that snapshot; eligible games carry both
  canonical completed performance summaries.
- `future`: the unscored schedule's UTC calendar day is on or after the snapshot
  cutoff day and the game is absent from included evidence; an eligible
  game references one canonical future prediction.
- `unresolved`: the schedule did not provide durable completed evidence at the
  cutoff; no score, rating, or fabricated prediction is shown.
- `cancelled`: a cancellation or postponement is explicit and never receives a
  prediction.

Started-but-unincluded games remain redacted.  Games outside the Historical
Likelihood eligibility boundary remain visible as schedule context, but their
scores can be shown as `out_of_scope` when the game date is no later than the
cutoff and the schedule source is trustworthy. A current processed schedule
must match the snapshot's model-corpus hash; if the source is mutable, both
FBS/FCS responses must have been available by then. A frozen historical schedule is trusted as its
own selected artifact; its hash need not equal the model-corpus hash.
The later response time controls mutable-source availability. These results
are football facts, separate from `included_game_ids` model evidence, and
carry no rating or retrospective expectation. Otherwise they remain unresolved
and marked not modeled.

## Completed-game evidence checks

CFBD's `completed` flag is not sufficient on its own. The normalized schedule
retains both `status` and `gameStatus`; cancelled or postponed rows never enter
inference. Missing statuses remain supported for legacy records, while a
nonempty status value must be recognized for a completed game. Completed scores
must be non-negative integers, and tied final scores are excluded as suspicious
evidence. Snapshot metadata records each such exclusion in
`game_evidence_exclusions`, including nearby replacement game IDs when the
source makes that link identifiable. Weekly review reports list these
exclusions.

Distinct game IDs are not merged just because the teams match. Two plausible
completed records for the same teams and season type in the same CFBD week stop
the build for review. In different weeks, two records enter as separate results
when they are more than 30 days apart, are non-neutral games with reversed home
and away teams, or match a pair of independently verified contests. Otherwise
the build stops for review, including when `conferenceGame` differs between the
two records.

The Pac-12 confirmed four additional regular-season games on November 28, 2026.
The school schedules and game notes identify each earlier meeting and the added
fixture. [Pac-12 Flex Week announcement](https://pac-12.com/news/2026/11/22/matchups-for-pac-12-flex-week-and-football-championship-game-are-set.aspx)

| Matchup | First game (local date) | Flex Week game | Independent verification |
| --- | --- | --- | --- |
| Boise State at Colorado State | `401860911` (Nov. 7) | `401860926` (same host) | [Colorado State season results](https://csurams.com/sports/football/stats/2026) |
| Washington State and San Diego State | `401860909` (Oct. 31) | `401860929` (home and away reversed) | [Washington State schedule](https://wsucougars.com/sports/football/schedule/season/2026) |
| Utah State and Texas State | `401860906` (Oct. 24) | `401860928` (home and away reversed) | [Utah State game notes](https://utahstateaggies.com/news/2026/11/23/utah-state-football-concludes-regular-season-at-home-against-texas-state.aspx) |
| Oregon State at Fresno State | `401860924` (Oct. 31) | `401860927` (same host) | [Fresno State game notes](https://gobulldogs.com/news/2026/11/23/football-senior-night-set-for-saturday-dogs-host-oregon-state-for-second-time) |

CFBD also lists these conference championship rematches under its regular
season schedule. Each championship game had the same host as the first meeting.

| Championship | Matchup | First game (local date) | Championship game (local date) | Independent verification |
| --- | --- | --- | --- | --- |
| Pac-12 | San Diego State at Boise State | `401860925` (Nov. 21) | `401869542` (Dec. 4) | [Pac-12 season results](https://pac-12.com/stats.aspx?path=football&year=2026) |
| American | North Texas at UTSA | `401862827` (Nov. 14) | `401869532` (Dec. 5) | [UTSA championship preview](https://goutsa.com/news/2026/12/04/utsa-to-face-north-texas-in-llh-healthcare-american-football-championship) |
| SWAC | Alabama A&M at Prairie View A&M | `401868302` (Nov. 7) | `401872642` (Dec. 5) | [SWAC championship preview](https://swac.org/sports/2026/11/23/FB_1123263832.aspx) |
| Sun Belt | Louisiana Tech at Georgia Southern | `401869954` (Nov. 28) | `401869546` (Dec. 4) | [Sun Belt championship recap](https://sunbeltsports.org/news/2026/12/5/georgia-southern-topples-louisiana-tech-in-2026-sun-belt-football-championship-game.aspx) |

The verified-pair rule is scoped to the 2026 regular season, the two CFBD game
IDs, the unordered team IDs, and the UTC kickoff dates for both contests. Each
row must still pass the normal cutoff, completion, status, and score checks.
If CFBD changes an ID or kickoff date, the pair falls back to the ordinary
reconciliation rules. Additional close rematches that fail those rules require
independent verification before they can be recognized.

Current-season results are eligible only when the combined CFBD source was
retrieved by the publication cutoff, so a later response cannot supply an
earlier snapshot's score.

## Canonical game shape

Each scheduled game occurs once in `weeks[].games[]` and retains:

```json
{
  "game_id": "...",
  "week": 2,
  "date": "...",
  "home_team": {"team_id": "...", "team_name": "...", "subdivision": "fbs"},
  "away_team": {"team_id": "...", "team_name": "...", "subdivision": "fbs"},
  "neutral_site": false,
  "state": "future",
  "future_prediction_id": "..."
}
```

Non-neutral games use the source home/away orientation.  Neutral games use a
stable team-ID ordering and are explicitly labeled neutral.  Future margins
remain canonical `home minus away`; the browser does not calculate a second
orientation.  Performance summaries are copied from the existing team-season
rating objects with `display_pmf_ref` pointing to the weekly artifact's single
keyed display array.  The future prediction map is the existing canonical map,
including its source provenance and fixed-grid display distribution.

FBS team links carry season, snapshot ID, ranking family, prior family where
applicable, and the selected week.  FCS or unsupported opponents stay visible
as text with no invented team page or probabilities.

## Schedule route and browser presentation

The canonical public page is `schedule.html`.  The legacy `week.html` URL is a
small compatibility shell whose redirect script copies the original query string
and hash to `schedule.html` before replacing the browser location.  It
does not maintain a second schedule implementation, so links such as
`week.html?season=2026&snapshot=...&family=predictive&prior=context&week=2`
continue to open the same state on Schedule.

Schedule uses the same green completed-performance and gold future-margin
visual language as team pages.  Completed cards show both team assessments;
future cards show home/away win probability, expected margin, and the central
predictive ranges.  Details use semantic `<details>` controls, and every SVG
has an accessible text equivalent.  The desktop layout is a two-column card
grid; the mobile layout collapses to one column without horizontal scrolling.
