# Globally neutralized preseason inference

**Research baseline only.** Current-season margins recover much of the late-season ordering and predictive accuracy of the anchored models. The neutral model gives a useful measure of what preseason information contributes. Its late-season rankings largely duplicate Quality of Play, and some conference comparisons remain sensitive to a small share of the schedule.

## Inference and the rank scale

All 29 ranking checkpoints and all 66 rolling forecast cutoffs converged at the existing tolerance of `1e-9`. The largest iteration counts were 169 and 170, respectively, against a limit of 500. Every neutral PMF was finite, nonnegative, and normalized. Teams without eligible games stayed uniform on their own FBS or FCS supports and had no descriptive rank.

Across the four historical seasons, average central 80% FBS rank intervals narrowed from 60–72 positions at checkpoint 2 to 40–43 at checkpoint 4 and about 32 at checkpoint 7. Late neutral expected ranks were 3–6% less dispersed than Quality of Play. The late historical FBS population means were within about two positions of the subdivision midpoint. The averaged neutral FBS marginals were 0.037–0.076 in total variation from uniform, with 7.5–7.8% of mass on the weakest decile-sized band versus 10.3–10.7% under uniformity. FCS distributions also narrowed, with average late 80% widths of 31–32 ranks. Their strong-end mass varied from about 5% to 11% across historical seasons.

| Ranking checkpoint | Neutral / Quality of Play FBS rank SD across teams | Neutral / Quality of Play mean 80% width | Mean absolute rank gap | Mean PMF TV | Spearman | Top 25 shared |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022, 7 | 33.2 / 34.2 | 31.7 / 31.0 | 2.55 | 0.083 | 0.995 | 24 |
| 2023, 7 | 34.6 / 36.2 | 31.7 / 30.8 | 3.48 | 0.114 | 0.994 | 24 |
| 2024, 7 | 35.1 / 37.1 | 31.7 / 30.7 | 3.68 | 0.122 | 0.994 | 23 |
| 2025, 7 | 36.8 / 38.7 | 31.6 / 30.3 | 3.49 | 0.119 | 0.995 | 23 |
| 2026, official | 36.4 / 38.4 | 32.4 / 30.8 | 3.90 | 0.130 | 0.995 | 24 |

The 2026 snapshot was `2026-weekly-2026-11-29T12-52-07.960360Z-context-v1.4`. Its neutral FBS population averaged rank 64.4 on a 138-team support, compared with 62.0 for Quality of Play and 61.5 for Context. Aggregate top- and bottom-band mass was 12.2% and 6.1%. The neutral posterior retained a broad quality scale with some compression and season-dependent displacement. Its proximity to other rankings gives limited evidence about absolute calibration. The model uses marginal rank coordinates and permits multiple teams to occupy the same quality-equivalent rank.

## Schedule identification

At checkpoint 2, the largest component covered 223–258 teams across the historical seasons. In 2023 it included 123 of 133 FBS teams. By checkpoint 4, all eligible FBS and FCS teams shared a component in all four seasons, with roughly seven completed games per FBS team. The official 2026 network covered 266 teams and used 1,550 games across 1,546 distinct opponent pairs, including 127 FBS–FCS games. The average FBS team had 11.9 unique opponents. Several FBS conferences averaged only two or three unique FBS opponents from other conferences, even late.

The predeclared schedule test removed the selected conference's games against other named FBS conferences and retained games against independents and FCS opponents. All four perturbed networks still had one component, and all perturbed solves converged. Positive shifts mean worse expected ranks.

| Season and checkpoint | Conference | Games withheld | Neutral conference mean rank shift | Context conference mean rank shift | Neutral mean PMF TV within conference |
| --- | --- | ---: | ---: | ---: | ---: |
| 2023, 4 | ACC | 28 | +2.20 | −1.61 | 0.267 |
| 2023, 7 | ACC | 32 | +1.16 | −1.53 | 0.217 |
| 2025, 4 | Big 12 | 31 | +10.34 | +3.05 | 0.250 |
| 2025, 7 | Big 12 | 31 | +12.47 | +4.91 | 0.332 |

Other FBS teams shifted by 1.1–2.3 positions on average in absolute terms under the neutral model. As the 2023 ACC added four games against other FBS conferences between checkpoints, its full-evidence mean rank moved from 54.4 to 54.8 in Neutral and from 49.3 to 49.2 in Context. Withholding the ACC's interconference games shifted its mean by 1.2–2.2 ranks in Neutral and changed its team PMFs by 0.217–0.267 in mean total variation. The 2025 Big 12's neutral mean shifted by 10.3–12.5 ranks even though the wider network remained connected.

## Future-game forecasts

The #201 rolling benchmark contributed 2,998 completed FBS–FBS forecasts per arm and a separate 485-game FBS–FCS diagnostic. All three arms used the same forecast population, with evidence 48 hours or more before each cutoff and kickoff after it. The existing #200 likelihood was fitted on 2003–2021, and the retained History and Context scores use those same parameters, supports, and evidence. No parameters were selected from these results.

| FBS–FBS forecast group | Games | Neutral CRPS | History CRPS | Context CRPS | Neutral − Context |
| --- | ---: | ---: | ---: | ---: | ---: |
| All weeks | 2,998 | 9.601 | 8.997 | 8.908 | +0.693 |
| Weeks 1–5 | 815 | 11.182 | 9.374 | 9.072 | +2.110 |
| Weeks 6–10 | 1,069 | 9.054 | 8.811 | 8.797 | +0.257 |
| Weeks 11+ | 1,114 | 8.970 | 8.900 | 8.894 | +0.076 |
| Weeks 11+, within conference | 1,010 | 8.995 | 8.942 | 8.937 | +0.058 |
| Weeks 11+, nonconference | 104 | 8.729 | 8.498 | 8.481 | +0.248 |

The neutral deficit appeared in all four seasons. At weeks 11+ it ranged from 0.041 to 0.146 CRPS points against Context. Grouped by the smaller of the two teams' prior eligible game counts, the deficit was 2.481 points after 0–2 games, 0.356 after 3–5, 0.142 after 6–8, and 0.066 after nine or more. Early nonconference games had a 2.570-point gap against Context under the schedule's conference-game flag. Team affiliations give a similar split. At weeks 11+, the gap was 0.363 across distinct conferences (50 games), 0.166 in games involving an independent (49), and 0.058 within the same conference (1,015). Keeping both definitions identifies same-conference games that the schedule counts as nonconference and independent matchups that it marks as conference games.

Pooled neutral, History, and Context margin NLLs were 4.250, 4.193, and 4.184. Median-margin MAEs were 13.56, 12.68, and 12.53 points, and win Brier scores were 0.195, 0.183, and 0.181. Neutral 80% intervals covered 80.0% at a mean width of 43.45 points. History covered 80.2% at 41.44 points and Context 80.4% at 41.14 points. By week 11 the neutral width excess over Context was 0.52 points. The FBS–FCS diagnostic had a pooled neutral CRPS of 10.268, versus 9.613 for History and 9.493 for Context.

## Descriptive value

By checkpoint 4, neutral versus Quality of Play Spearman correlations were 0.992–0.997 and the top 25 shared 23 teams in each historical season. From checkpoint 2 to 7, the mean absolute rank gap declined in each season, while mean PMF TV increased from 0.061–0.081 to 0.083–0.122. As game evidence narrowed PMFs, even modest shifts in their location or shape could move more probability mass.

- **New Mexico State, 2023.** Context's preseason mean was 95.1. At checkpoint 7, the neutral mean was 76.7, versus 86.5 for Quality of Play and 90.5 for Context. The neutral model also rated its FBS opponents stronger on average, at 94.1 versus 98.5 for Quality of Play. The stronger neutral placement was consistent with wider movement across Conference USA, whose mean was 90.7 neutral versus 97.4 for Quality of Play.
- **Baylor, 2024.** Across 12 games Baylor faced one FBS opponent from outside its conference. It exceeded its preseason Context mean rank of 60.3 in every late comparison. The neutral mean of 31.2 was weaker than Quality of Play's 26.5, with FBS opponents rated about 3.7 positions weaker on average. The three models agreed on improvement, with room for schedule anchoring to affect its magnitude.
- **Rutgers and the Big Ten, 2026.** Rutgers' preseason Context mean was 52.1. At the official cutoff it fell to 80.3 in Quality of Play and 91.6 in the neutral model. Its average FBS opponent rank was 49.6 neutral versus 42.1 in Quality of Play. The conference mean moved from 29.0 in Context and 32.0 in Quality of Play to 39.9 neutral, despite full graph coverage. More generally, strong conferences often looked weaker and lower-ranked conferences stronger in the neutral model.

The model provides informative relative estimates by midseason and a usable prior-free descriptive check by late season. The early forecasting cost, narrower population spread, and sensitivity of collective placements limit confidence in using it as a standalone absolute scale. Late predictive gaps were modest overall and larger in the smaller nonconference sample. The team cases show coherent differences in how opponent evidence propagates, while agreement at the top gives little reason to publish a separate ranking. The prior ablation is worth retaining as a research baseline.

## Reproduction

Run from the repository root with the existing immutable 2022–2025 CFBD game cache. The runner verifies the data hashes, and the manifest records the two historical replay generations and the official snapshot identifiers.

```sh
uv run python scripts/run_issue_295_global_neutral.py \
  --game-root /path/to/retained/cfbd/games \
  --publication-slot 2026-11-29T12-52-07.960360Z
```

The committed output directory always uses the November 29 snapshot IDs, paths, and scientific file hashes in the [frozen input record](../../../config/issue_295_frozen_sources.json). This replay also works after a publication repair or with the site publication files absent. A missing source or a hash mismatch stops the replay. For an exploratory replay, pass a separate `--output` directory. In that mode, `--publication-slot` selects the currently official snapshots for that slot and omitting it selects the latest official 2026 weekly slot.

`ranking_checkpoints.json` includes convergence, evidence coverage, uncertainty distributions, conference connectivity, and aggregate marginals by subdivision. `schedule_sensitivity.json` includes the withheld IDs and paired shifts. `forecast_summary.json` provides season, progress, games-played, and matchup strata with all scores and interval levels. The compressed JSONL files retain every neutral checkpoint PMF, rated FBS team comparison, and matched game score. See the preregistered [protocol](../../../docs/issue_295_global_neutral_protocol.md).
