# Globally neutralized preseason inference protocol

Every team in the inference population receives a uniform prior on its original
subdivision support. The runner starts fresh Posterior V1 belief propagation
with ordinary margin factors. It uses the retained likelihood and settings for
each comparison. Informative priors enter only the comparison arms. Forecasts
use posterior-product margin mixtures.

The ranking panel uses the 28 frozen #192 checkpoints underlying #253, including
four no-evidence checkpoints. Its historical reference likelihood is the
production Historical Likelihood V1 artifact. Quality of Play is the production
prior-stripping transform of the matched Context posterior. The current-season
panel uses the Context, History, and Quality of Play snapshots originally
published in slot `2026-11-29T12-52-07.960360Z`. The
[frozen input record](../config/issue_295_frozen_sources.json) pins each
snapshot ID and directory, the files used from those directories, both prior
artifacts, and the Historical Likelihood V1 artifact. The committed replay
loads these sources directly and requires their recorded SHA-256 digests.
Exploratory replays in a separate output directory resolve the official
publication at execution time.
Only teams incident to eligible completed games enter descriptive ranking
comparisons. Rank diagnostics use the full subdivision supports. Boundary mass
uses the first and last ten percent of each support, rounded up.

For the schedule sensitivity, use 2023 and 2025 at checkpoints 4 and 7. At
checkpoint 4, among named FBS conferences with at least six rated teams and at
least one known FBS interconference game, pick the conference with the fewest
such games per rated member. Resolve ties by conference name. Remove all
eligible FBS interconference games involving that same conference at each of
the two checkpoints. Count only games between two distinct named FBS
conferences for selection and withholding. Retain games against independents
and FCS teams. Measure component coverage, conference mean ranks, team-level
rank shifts, and PMF total variation for the neutral arm and shifts for the
matched Context arm. Choose the conferences using schedule connectivity before
inspecting inferred ranks.

Rolling forecasts use the #201 score-blind weekly schedule, 48-hour evidence
lag, and the unmodified #200 existing-policy likelihood fitted through 2021.
These forecast comparisons use the #200 matched prior generation. The #192
ranking panel and official 2026 snapshot use their own frozen prior and
likelihood artifacts. Forecast results are grouped by season, elapsed cutoff
week (1–5, 6–10, 11+), minimum prior eligible games played across both teams
(0–2, 3–5, 6–8, 9+), and both conference affiliation and the schedule conference-game flag.
Matchups involving an independent have their own affiliation stratum.
FBS–FCS is a separate diagnostic. Lower CRPS is better. Supporting metrics use the #201 definitions.

The study is exploratory across four historical seasons and one current
snapshot. Team and game observations are interdependent. The episode-level
withholding analysis measures sensitivity to observed schedule evidence.
