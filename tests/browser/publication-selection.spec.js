const { test, expect } = require("@playwright/test");
const manifest = require("../../site/data/manifest.json");
const { SITE_ORIGIN, installStaticSiteRoute } = require("./static-site");

const surfaces = ["rankings", "schedule", "team"];
const historyEntry = manifest.snapshots.find((entry) => entry.season === 2026 && entry.ranking_family === "predictive" && entry.prior_family === "history" && entry.publication_slot === manifest.default_publication_slot);
const contextEntry = manifest.snapshots.find((entry) => entry.season === 2026 && entry.ranking_family === "predictive" && entry.prior_family === "context" && entry.publication_slot === manifest.default_publication_slot);
const qualityOfPlayEntry = manifest.snapshots.find((entry) => entry.season === 2026 && entry.ranking_family === "performance" && (entry.ranking_variant ?? entry.performance_variant ?? "quality_of_play") === "quality_of_play" && entry.publication_slot === manifest.default_publication_slot);
const qualityOfRecordEntry = manifest.snapshots.find((entry) => entry.season === 2026 && entry.ranking_family === "performance" && entry.performance_variant === "quality_of_record" && entry.publication_slot === manifest.default_publication_slot);
const alternateQualityOfRecordEntry = manifest.snapshots.find((entry) => entry.season === 2026 && entry.ranking_family === "performance" && entry.performance_variant === "quality_of_record" && entry.publication_slot !== manifest.default_publication_slot);
const missingVariantSlot = manifest.default_publication_slot;

test.beforeEach(async ({ page }) => {
  await installStaticSiteRoute(page);
  await page.route("**/*", async (route) => {
    if (route.request().resourceType() === "image") {
      await route.fulfill({ status: 200, contentType: "image/svg+xml", body: '<svg xmlns="http://www.w3.org/2000/svg"/>' });
      return;
    }
    if (new URL(route.request().url()).origin !== SITE_ORIGIN) {
      await route.fulfill({ status: 204 });
      return;
    }
    await route.fallback();
  });
});

function urlFor(surface, query) {
  const path = surface === "rankings" ? "/" : surface === "schedule" ? "/schedule.html" : "/team.html";
  const params = new URLSearchParams(query);
  if (surface === "team") params.set("team", "61");
  return `${path}?${params.toString()}`;
}

function statusFor(page, surface) {
  return page.locator(surface === "rankings" ? "#snapshot-status" : surface === "schedule" ? "#schedule-status" : "#team-page-status");
}

function rowsFor(page, surface) {
  return page.locator(surface === "rankings" ? "#rankings-body tr" : surface === "schedule" ? ".weekly-game-card" : "#schedule-list .game-card");
}

async function expectResolved(page, surface, entry, familyText) {
  if (surface === "rankings") {
    await expect(page.locator("#snapshot-title")).toContainText(familyText);
    await expect(page.locator("#rankings-body tr").first()).toBeVisible();
    await expect(page.locator("#snapshot-select")).toHaveValue(entry.publication_slot);
  } else if (surface === "schedule") {
    await expect(page.locator("#weekly-schedule .weekly-game-card").first()).toBeVisible();
    await expect(page.locator("#snapshot-select")).toHaveValue(entry.publication_slot);
    if (entry.ranking_family === "predictive") {
      await expect(page.locator(`[data-prior="${entry.prior_family}"]`)).toHaveClass(/is-active/);
    } else {
      await expect(page.locator(`[data-variant="${entry.ranking_variant ?? entry.performance_variant ?? "quality_of_play"}"]`)).toHaveAttribute("aria-pressed", "true");
    }
  } else {
    await expect(page.locator("#team-page-meta")).toContainText(familyText);
    await expect(page.locator("#schedule-list .game-card").first()).toBeVisible();
  }
  if (surface === "schedule") await expect(statusFor(page, surface)).toHaveText("");
  else await expect(statusFor(page, surface)).toBeHidden();
}

for (const surface of surfaces) {
  test(`${surface} resolves an exact snapshot ID without requiring omitted selectors`, async ({ page }) => {
    expect(historyEntry).toBeTruthy();
    await page.goto(urlFor(surface, { season: "2026", snapshot: historyEntry.snapshot_id }));
    await expectResolved(page, surface, historyEntry, "History");
  });

  test(`${surface} resolves an explicit Performance publication slot for the requested variant`, async ({ page }) => {
    expect(qualityOfRecordEntry).toBeTruthy();
    await page.goto(urlFor(surface, {
      season: "2026",
      family: "performance",
      variant: "quality_of_record",
      snapshot: qualityOfRecordEntry.publication_slot,
    }));
    await expectResolved(page, surface, qualityOfRecordEntry, "Quality of Record");
  });

  test(`${surface} resolves a legacy slot link and remains valid after reload`, async ({ page }) => {
    expect(qualityOfRecordEntry).toBeTruthy();
    await page.goto(urlFor(surface, {
      season: "2026",
      family: "performance",
      variant: "quality_of_record",
      slot: qualityOfRecordEntry.publication_slot,
    }));
    await expectResolved(page, surface, qualityOfRecordEntry, "Quality of Record");

    const currentUrl = new URL(page.url());
    if (surface === "team") {
      expect(currentUrl.searchParams.get("slot")).toBe(qualityOfRecordEntry.publication_slot);
    } else {
      expect(currentUrl.searchParams.has("slot")).toBe(false);
      expect(currentUrl.searchParams.get("snapshot")).toBe(qualityOfRecordEntry.snapshot_id);
    }

    await page.reload();
    await expectResolved(page, surface, qualityOfRecordEntry, "Quality of Record");
  });

  test(`${surface} shows an unavailable state for an unknown snapshot and keeps its URL`, async ({ page }) => {
    const requested = "issue-239-missing-snapshot";
    for (const parameter of ["snapshot", "slot"]) {
      await page.goto(urlFor(surface, { season: "2026", family: "predictive", prior: "context", [parameter]: requested }));
      await expect(statusFor(page, surface)).toBeVisible();
      await expect(statusFor(page, surface)).toContainText(requested);
      await expect(rowsFor(page, surface)).toHaveCount(0);
      await expect(page).toHaveURL(new RegExp(`${parameter}=${requested}`));
      if (surface !== "team") {
        await expect(page.locator("#snapshot-select")).toHaveValue(requested);
        await expect(page.locator("#snapshot-select option:checked")).toHaveText(`Unavailable request: ${requested}`);
      }
    }
  });

  test(`${surface} rejects mismatched family, prior, and variant selectors`, async ({ page }) => {
    const requests = [
      {
        query: { season: "2026", family: "performance", snapshot: historyEntry.snapshot_id },
        expected: "belongs to Predictive",
        entry: historyEntry,
      },
      {
        query: { season: "2026", family: "predictive", prior: "context", snapshot: historyEntry.snapshot_id },
        expected: "uses history starting point",
        entry: historyEntry,
      },
      {
        query: { season: "2026", family: "performance", variant: "quality_of_record", snapshot: qualityOfPlayEntry.snapshot_id },
        expected: "is Quality of Play",
        entry: qualityOfPlayEntry,
      },
      {
        query: { season: "2026", family: "predictive", variant: "quality_of_record", snapshot: contextEntry.publication_slot },
        expected: "applies to Performance and Priorless publications",
        entry: contextEntry,
      },
    ];
    for (const request of requests) {
      await page.goto(urlFor(surface, request.query));
      await expect(statusFor(page, surface)).toBeVisible();
      await expect(statusFor(page, surface)).toContainText(request.expected);
      await expect(rowsFor(page, surface)).toHaveCount(0);
      await expect(page).toHaveURL(new RegExp(`snapshot=${request.query.snapshot.replaceAll(".", "\\.")}`));
    }
  });

  test(`${surface} explains an unavailable variant and offers an explicit available publication`, async ({ page }) => {
    const withoutRecord = structuredClone(manifest);
    withoutRecord.snapshots = withoutRecord.snapshots.filter((entry) => !(
      entry.season === 2026
      && entry.publication_slot === missingVariantSlot
      && entry.ranking_family === "performance"
      && entry.performance_variant === "quality_of_record"
    ));
    await page.route("**/data/manifest.json", (route) => route.fulfill({ json: withoutRecord }));
    await page.goto(urlFor(surface, {
      season: "2026",
      family: "performance",
      variant: "quality_of_record",
      snapshot: missingVariantSlot,
    }));
    const status = statusFor(page, surface);
    await expect(status).toBeVisible();
    await expect(status).toContainText("Quality of Record is unavailable");
    await expect(status).toContainText("Quality of Play");
    await expect(rowsFor(page, surface)).toHaveCount(0);
    await expect(page).toHaveURL(new RegExp(`snapshot=${missingVariantSlot}`));

    if (surface === "rankings") {
      await expect(page.locator('[data-variant="quality_of_play"]')).toBeEnabled();
      await page.locator('[data-variant="quality_of_play"]').click();
      await expect(page.locator("#snapshot-title")).toContainText("Quality of Play");
      await expect(page.locator("#rankings-body tr").first()).toBeVisible();
    } else {
      const alternative = status.locator("a").filter({ hasText: "Quality of Play" }).first();
      await expect(alternative).toBeVisible();
      await alternative.click();
      await expectResolved(page, surface, qualityOfPlayEntryForSlot(missingVariantSlot), "Quality of Play");
    }
  });
}

function qualityOfPlayEntryForSlot(slot) {
  return manifest.snapshots.find((entry) => entry.season === 2026 && entry.publication_slot === slot && entry.ranking_family === "performance" && (entry.ranking_variant ?? entry.performance_variant ?? "quality_of_play") === "quality_of_play");
}

test("rankings clears a legacy slot while switching variants and publications", async ({ page }) => {
  expect(qualityOfPlayEntry).toBeTruthy();
  expect(qualityOfRecordEntry).toBeTruthy();
  expect(alternateQualityOfRecordEntry).toBeTruthy();
  await page.goto(urlFor("rankings", {
    season: "2026",
    family: "performance",
    variant: "quality_of_play",
    slot: qualityOfPlayEntry.publication_slot,
  }));
  await expectResolved(page, "rankings", qualityOfPlayEntry, "Quality of Play");

  await page.getByRole("button", { name: "Quality of Record", exact: true }).click();
  await expect(page.locator("#snapshot-title")).toContainText("Quality of Record");
  let currentUrl = new URL(page.url());
  expect(currentUrl.searchParams.has("slot")).toBe(false);
  expect(currentUrl.searchParams.get("snapshot")).toBe(qualityOfRecordEntry.snapshot_id);

  await page.locator("#snapshot-select").selectOption(alternateQualityOfRecordEntry.publication_slot);
  await expect(page.locator("#snapshot-title")).toContainText("Quality of Record");
  currentUrl = new URL(page.url());
  expect(currentUrl.searchParams.has("slot")).toBe(false);
  expect(currentUrl.searchParams.get("snapshot")).toBe(alternateQualityOfRecordEntry.snapshot_id);
  await page.reload();
  await expectResolved(page, "rankings", alternateQualityOfRecordEntry, "Quality of Record");
});

test("Schedule clears legacy slot parameters when switching publications and variants", async ({ page }) => {
  expect(qualityOfRecordEntry).toBeTruthy();
  expect(qualityOfPlayEntry).toBeTruthy();
  expect(alternateQualityOfRecordEntry).toBeTruthy();
  const legacyScheduleQuery = {
    season: "2026",
    family: "performance",
    variant: "quality_of_record",
    slot: qualityOfRecordEntry.publication_slot,
    week: qualityOfRecordEntry.default_week,
    view: "all",
  };
  await page.goto(urlFor("schedule", legacyScheduleQuery));
  await expectResolved(page, "schedule", qualityOfRecordEntry, "Quality of Record");

  await page.locator("#snapshot-select").selectOption(alternateQualityOfRecordEntry.publication_slot);
  await expectResolved(page, "schedule", alternateQualityOfRecordEntry, "Quality of Record");
  let currentUrl = new URL(page.url());
  expect(currentUrl.searchParams.has("slot")).toBe(false);
  expect(currentUrl.searchParams.get("snapshot")).toBe(alternateQualityOfRecordEntry.publication_slot);
  await page.reload();
  await expectResolved(page, "schedule", alternateQualityOfRecordEntry, "Quality of Record");

  await page.goto(urlFor("schedule", legacyScheduleQuery));
  await expectResolved(page, "schedule", qualityOfRecordEntry, "Quality of Record");
  await page.locator('[data-variant="quality_of_play"]').click();
  await expectResolved(page, "schedule", qualityOfPlayEntry, "Quality of Play");
  currentUrl = new URL(page.url());
  expect(currentUrl.searchParams.has("slot")).toBe(false);
  expect(currentUrl.searchParams.get("variant")).toBe("quality_of_play");
});

test("team Performance variant links clear the legacy slot parameter", async ({ page }) => {
  expect(qualityOfPlayEntry).toBeTruthy();
  expect(qualityOfRecordEntry).toBeTruthy();
  await page.goto(urlFor("team", {
    season: "2026",
    family: "performance",
    variant: "quality_of_play",
    slot: qualityOfPlayEntry.publication_slot,
  }));
  await expectResolved(page, "team", qualityOfPlayEntry, "Quality of Play");
  const recordLink = page.locator('[data-variant-link="quality_of_record"]');
  const linkUrl = new URL(await recordLink.getAttribute("href"), page.url());
  expect(linkUrl.searchParams.has("slot")).toBe(false);

  await recordLink.click();
  await expectResolved(page, "team", qualityOfRecordEntry, "Quality of Record");
  let currentUrl = new URL(page.url());
  expect(currentUrl.searchParams.has("slot")).toBe(false);
  expect(currentUrl.searchParams.get("snapshot")).toBe(qualityOfRecordEntry.snapshot_id);
  await page.reload();
  await expectResolved(page, "team", qualityOfRecordEntry, "Quality of Record");
});

for (const surface of surfaces) {
  test(`${surface} handles an unpublished Quality of Results slot without falling back`, async ({ page }) => {
    const withoutResults = structuredClone(manifest);
    withoutResults.snapshots = withoutResults.snapshots.filter((entry) => !(
      entry.publication_slot === missingVariantSlot && entry.performance_variant === "quality_of_results"
    ));
    await page.route("**/data/manifest.json", (route) => route.fulfill({ json: withoutResults }));
    await page.goto(urlFor(surface, {
      season: "2026", family: "performance", variant: "quality_of_results", snapshot: missingVariantSlot,
    }));
    await expect(statusFor(page, surface)).toBeVisible();
    await expect(statusFor(page, surface)).toContainText("Quality of Results is unavailable");
    await expect(rowsFor(page, surface)).toHaveCount(0);
    await expect(page).toHaveURL(/variant=quality_of_results/);
  });
}

test("retired Quality of Results v2 links offer a Quality of Results publication", async ({ page }) => {
  const wanted = manifest.snapshots.find((entry) => entry.performance_variant === "quality_of_results");
  expect(wanted).toBeTruthy();
  const withoutWanted = { ...manifest, snapshots: manifest.snapshots.filter((entry) => entry.snapshot_id !== wanted.snapshot_id) };
  await page.route("**/data/manifest.json", (route) => route.fulfill({ json: withoutWanted }));

  for (const selectors of [{ family: "performance" }, {}]) {
    await page.goto(urlFor("rankings", { ...selectors, snapshot: wanted.snapshot_id }));
    const status = statusFor(page, "rankings");
    await expect(status).toContainText("is unavailable");
    const link = status.getByRole("link", { name: /Quality of Results/ });
    await expect(link).toBeVisible();
    await expect(link).toHaveAttribute("href", /variant=quality_of_results/);
  }
});

test("published Quality of Results remains selected through ballot, team and schedule", async ({ page }, testInfo) => {
  const resultsEntry = manifest.snapshots.find((entry) => entry.performance_variant === "quality_of_results" && entry.publication_slot === "2026-09-27");
  expect(resultsEntry).toBeTruthy();
  await page.goto(urlFor("rankings", { season: "2026", family: "performance", variant: "quality_of_results", snapshot: resultsEntry.publication_slot }));
  await expectResolved(page, "rankings", resultsEntry, "Quality of Results");
  const [download] = await Promise.all([page.waitForEvent("download"), page.locator("#download-ballot").click()]);
  expect(download.suggestedFilename()).toContain("quality-of-results");
  const ballotPath = testInfo.outputPath("ballot.json");
  await download.saveAs(ballotPath);
  const ballot = JSON.parse(await require("node:fs/promises").readFile(ballotPath, "utf8"));
  expect(ballot.overall_rationale).toContain("Quality of Results emphasizes wins and losses while retaining opponent-adjusted scoring-margin evidence. The conditional scoring-margin likelihood uses an exponent of 0.25.");
  const ranking = require(`../../site/${resultsEntry.data_path}`).rankings.filter((row) => row.rated).slice(0, 25);
  expect(ballot.entries.map((entry) => entry.team_handle)).toEqual(ranking.map((row) => manifest.redditcfb.team_handles[row.team_id]));
  await page.locator('#rankings-body a[href*="team.html"]').first().click();
  await expect(page.locator("#team-page-meta")).toContainText("Quality of Results");
  await expect(page).toHaveURL(/variant=quality_of_results/);
  await page.locator("#back-to-schedule").click();
  await expect(page.locator('[data-variant="quality_of_results"]')).toHaveAttribute("aria-pressed", "true");
  await expect(page).toHaveURL(/variant=quality_of_results/);
});


test("Priorless selectors and links preserve the publication and variant across views", async ({ page }) => {
  const entry = manifest.snapshots.find((item) => item.ranking_family === "priorless"
    && item.ranking_variant === "quality_of_record" && item.publication_slot === manifest.default_publication_slot);
  expect(entry).toBeTruthy();
  await page.goto(urlFor("rankings", { snapshot: entry.snapshot_id }));
  await expectResolved(page, "rankings", entry, "Priorless Quality of Record");
  await expect(page.getByLabel("Ranking family")).toHaveValue("priorless");
  await page.getByRole("button", { name: /rank uncertainty/ }).first().click();
  await expect(page.locator("#detail-content .distribution-chart")).toBeVisible();
  await page.locator("#detail-close").click();
  await expect(page.getByRole("button", { name: "Download r/CFB ballot" })).toBeEnabled();
  const ballotPromise = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download r/CFB ballot" }).click();
  const ballot = await ballotPromise;
  expect(ballot.suggestedFilename()).toContain("-priorless-quality-of-record.json");

  await page.getByRole("button", { name: "Quality of Results", exact: true }).click();
  await expect(page.locator("#snapshot-title")).toContainText("Priorless Quality of Results");
  const next = manifest.snapshots.find((item) => item.ranking_family === "priorless"
    && item.ranking_variant === "quality_of_results" && item.publication_slot === entry.publication_slot);
  await page.goto(urlFor("schedule", { snapshot: next.snapshot_id }));
  await expectResolved(page, "schedule", next, "Priorless Quality of Results");
  await page.goto(urlFor("team", { snapshot: next.snapshot_id }));
  await expectResolved(page, "team", next, "Priorless Quality of Results");
  await expect(page.locator("#prediction-source")).toContainText("Predictive Context");
});

test("Priorless historical schedule retains the paired Context kickoff time", async ({ page }) => {
  const priorless = manifest.snapshots.find((item) => item.publication_slot === "2026-09-27"
    && item.ranking_family === "priorless" && item.ranking_variant === "quality_of_play");
  const kickoff = page.locator('[data-game-id="401858246"] .weekly-game-date span');
  await page.goto(urlFor("schedule", { snapshot: priorless.source_context_snapshot_id, week: "5" }));
  await expect(kickoff).toBeVisible();
  const pairedTime = await kickoff.textContent();
  await page.goto(urlFor("schedule", { snapshot: priorless.snapshot_id, week: "5" }));
  await expect(kickoff).toBeVisible();
  await expect(kickoff).toHaveText(pairedTime);
});

test("Priorless Schedule keeps the inferred variant when switching publications", async ({ page }) => {
  const [first, second] = manifest.snapshots.filter((item) => item.ranking_family === "priorless"
    && item.ranking_variant === "quality_of_record");
  await page.goto(urlFor("schedule", { snapshot: first.snapshot_id }));
  await expectResolved(page, "schedule", first, "Priorless Quality of Record");

  await page.locator("#snapshot-select").selectOption(second.publication_slot);

  await expectResolved(page, "schedule", second, "Priorless Quality of Record");
  await expect(page.locator("#family-select")).toHaveValue("priorless");
});
