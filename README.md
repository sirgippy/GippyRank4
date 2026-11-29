# GippyRank4

GippyRank is an experimental probabilistic college-football ranking project.
The public site presents predictive and performance ranking snapshots; its
[methodology page](site/methodology.html) explains the model, uncertainty, and
validation boundaries. It does not use AP, Coaches, or CFP poll inputs.
The canonical public game-browsing page is [Schedule](site/schedule.html);
the legacy `site/week.html` path preserves its query state while redirecting
to that page.

## Static website

The GitHub Pages site in `site/` is deliberately a static consumer of compact
JSON. It knows nothing about posterior inference, historical model fitting, or
CFBD. The publication boundary is:

```text
existing validated snapshot bundles -> scripts/build_site_data.py -> site/data -> GitHub Pages
```

The exporter also writes `site/data/methodology.json`, which keeps the public
page's production model and artifact identifiers tied to the same source of
truth as the serializers and publication checks.

`site/publish_config.json` is the explicit list of snapshot directories approved
for publication. Its ordered `publication_slots` list is the publication
chronology, and each slot must be explicitly marked `official` or `temporary`
(Interim). Predictive Context, Predictive History, Quality of Play, Quality of
Record, and Quality of Results snapshots in a slot inherit that status. The
publisher refuses missing or incompatible metadata, copies display-level summaries only,
and derives records solely from each snapshot's `included_games.csv`. Raw
posterior PMFs remain research artifacts and are not sent to the browser.

Team names link to a deep-linkable `site/team.html` view. It lazy-loads a
snapshot-scoped team-season artifact containing schedule metadata and compact,
Context-anchored game-rating summaries with uncertainty; future results are
redacted relative to the selected cutoff. See
[the team-season artifact contract](docs/team_season_schema.md) for the
mathematical definition and provenance checks.
The artifact's regular-season outlook uses the hierarchical latent-state
engine described in [Season Simulation V1](docs/season_simulation.md).

## Public API

GippyRank publishes a versioned, read-only static JSON API under the same
GitHub Pages site as the human-facing pages. The build reshapes the validated
`site/data` publication artifacts into focused inventory, ranking, team,
weekly-game, individual-game, and season-outlook resources. It never fetches
CFBD data, runs inference, or handles requests at runtime. See the [static API
contract](docs/api.md).

The API base path is
`https://sirgippy.github.io/GippyRank4/api/v1/`. After regenerating the site
data, the same files are available locally under `site/api/v1/`:

```bash
uv run python scripts/build_site_data.py
python -m http.server --directory site 8000
curl 'http://localhost:8000/api/v1/publications.json'
```

An agent can discover an exact snapshot from `publications.json`, then fetch
one focused week such as
`rankings/<snapshot-id>/weeks/3.json`. Future expected margins explicitly use
home minus away orientation; unsupported predictions remain `null` rather
than receiving an invented value.

The rankings page can also download the selected published Top 25 as an
importable r/CFB computer ballot.  This is a browser-only JSON export with
deterministic uncertainty rationales; it does not authenticate to or submit to
the poll site.  See [the ballot export contract](docs/redditcfb_ballot_export.md)
for mapping provenance and exact templates.

Each approved item has a deterministic `publication_slot`. Context and History
entries in the same slot represent the same logical publication, so changing
views preserves (for example) Sep. 5 rather than jumping to Preseason. The
visible **Modeled record** likewise includes only FBS/FCS games eligible for the
ranking model, not a conventional all-games standings record.

Official snapshots are retained as historical comparison checkpoints. The
static export resolves each snapshot's movement baseline as the latest strictly
earlier Official slot with the same season and ranking family, and the same
predictive prior or Performance variant. Interim snapshots remain public until a
later Official is published for their season; that Official retires older Interims from the manifest,
selectors, site data, and static API. Pin an Interim by setting
`"pinned": true` on its temporary entry in `publication_slots`. Retention only
changes public generated artifacts; it leaves snapshot source bundles and
Official comparison baselines intact. Required replay inputs are listed under
`build_dependencies` in the manifest, outside the selectable snapshot and API
inventories. If the configured default has expired, the exporter uses the
newest retained publication slot.

To promote a candidate, change its slot status to `official` in
`publication_slots` and regenerate the public data. No model rebuild is
required. Preview the retention decision and the generated files it would
remove with:

```bash
uv run python scripts/build_site_data.py --dry-run
```

Publication families are registered in `RANKING_FAMILIES` in
`src/gippyrank/site_data.py`. To publish a future family, add its label to that
registry and add compatible, explicitly approved bundles to the configuration;
unknown families are rejected.

### Regenerate public data

After manually building and reviewing a new snapshot, add it to
`site/publish_config.json`, then run:

```bash
uv run python scripts/build_site_data.py
```

Commit the resulting `site/data/` and `site/api/v1/` changes with the
configuration change. This command never creates a snapshot, calls CFBD, or
runs Posterior V1.

### Preview locally

```bash
python -m http.server --directory site 8000
```

Open `http://localhost:8000`. Relative asset and data paths keep the site safe
under the GitHub Pages project-site subpath (`/GippyRank4/`).

### Deployment

`.github/workflows/deploy-pages.yml` deploys the `site/` directory after pushes
to `main`. It runs only the static export/validation step before uploading the
Pages artifact; it does not fetch CFBD, run inference, or require project
secrets beyond GitHub Pages' standard permissions.

For the posterior snapshot contract and math, see
[Posterior Snapshot V1](docs/posterior_v1.md).

## Test suite

The default developer/CI command runs every retained test:

```bash
uv run pytest -q
```

The test inventory, pruning rationale, and timing report are maintained in
[docs/test_suite.md](docs/test_suite.md).

### Browser/UI validation

The repository also includes lightweight Chromium checks for the static site.
The Playwright configuration starts `site/` through the project's Python
environment, so no separate server is required. See
[docs/browser_validation.md](docs/browser_validation.md) for fresh-environment
bootstrap and diagnostic artifact details.

## Weekly ranking update

The reviewed publication path is deliberately separate from Pages deployment:

```text
Actions → Update GippyRank rankings → Run workflow → inspect summary/PR → merge PR → Pages deploys
```

Set the repository Actions secret at **Settings → Secrets and variables →
Actions → New repository secret → `CFBD_API_KEY`**. The update workflow calls
only `GET /games?year=<season>&classification=fbs` and
`GET /games?year=<season>&classification=fcs`; it never calls `/games/teams`.
It writes each raw response under `data/raw/cfbd/games/` with an adjacent,
durable provenance file (endpoint, parameters, retrieval time, source kind, and
SHA-256).

The normal form needs only a season. The acquisition timestamp supplies the
requested/effective evidence boundary and a stable date publication slot; label
and slot are optional overrides. Context and History are built as `weekly`
snapshots from that exact corpus and must agree on cutoffs, source hashes, and
eligible game IDs before any site data is prepared. An invalid or nonconverged
snapshot fails closed. Quality of Play uses the margin-based Performance result;
Quality of Record re-infers the frozen network with win/loss evidence; and
[Quality of Results](docs/quality_of_results.md) re-infers it with full outcome
evidence and conditional scoring-margin likelihood raised to λ=0.25. All three
strip the focal Context prior and are generated, validated, staged, and reported
together. Legacy Performance
links select Quality of Play. See [Quality of Record](docs/quality_of_record.md)
for its historical backfill command. The retained in-season Quality of Results
series was reconstructed with V2 using each publication's original frozen
Context evidence.

The **Publish this ranking as Official** checkbox is unchecked by default. An
unchecked run creates an Interim publication; checking it marks the generated
publication slot Official. This Official/Interim decision is made when the
Update GippyRank rankings workflow is run, and applies together to the Context,
History, Quality of Play, Quality of Record, and Quality of Results snapshots
in that slot.

The Action creates or updates `automation/rankings-<publication-slot>` and its
review PR; it never pushes to `main`, merges, or enables auto-merge. If your
repository restricts workflow-created PRs, enable **Settings → Actions →
General → Workflow permissions → Allow GitHub Actions to create and approve
pull requests**. Merging the candidate PR is the explicit publication decision.

For a local fallback (which prepares artifacts but deliberately does not do any
Git/PR operation), run:

```bash
CFBD_API_KEY=... uv run python scripts/update_rankings.py --season 2026
```

Add `--official` to mark the generated publication slot Official; without it,
the local CLI also defaults to Interim.

Repeated candidates use the same logical slot and replace that slot's Context/
History configuration entries while preserving older approved slots and
Preseason. The site opens its explicit `default_publication_slot` (normally the
newest weekly candidate). A repeat with identical rankings and eligible games
reports no publishable change rather than opening a timestamp-only PR.
