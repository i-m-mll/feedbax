import { expect, test, jobTimeout } from './fixtures/studio';
import type { Page } from '@playwright/test';
import {
  rolloutRetention, type StudioJobSubmission, type StudioProjectSnapshot, type StudioSceneGeometryResponse,
} from '../../src/generated/studioContracts';
import { mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { pick, reveal, showTrials } from './fixtures/controls';
import { storedStep, submittedFor } from './fixtures/stored';

test.use({ viewport: { width: 1440, height: 900 } });

const tab = (page: Page, name: string) => page.getByRole('tablist', { name: 'Details' }).getByRole('tab', { name, exact: true });
const runsTable = (page: Page) => page.getByRole('table', { name: 'Runs', exact: true });
const scene = (page: Page) => page.getByRole('tabpanel', { name: 'Scene', exact: true });
const inspector = (page: Page) => page.getByRole('complementary', { name: 'Inspector', exact: true });
const outline = (page: Page) => page.getByRole('complementary', { name: 'Details Drawer', exact: true })
  .getByRole('tree', { name: 'Outline', exact: true });

async function run(page: Page, runs: string, step: string) {
  await mapStep(page, step).click();
  await tab(page, 'Runs').click();
  const accepted = page.waitForResponse((response) => response.request().method() === 'POST' && new URL(response.url()).pathname === runs);
  await page.getByRole('button', { name: 'Run', exact: true }).click();
  const response = await accepted;
  expect(response.status(), await response.text()).toBe(202);
  expect(submittedFor((await response.json() as StudioJobSubmission).items, step).map(({ disposition }) => disposition)).toContain('admitted');
  await expect(runsTable(page).getByText('Done', { exact: true }).first()).toBeVisible({ timeout: jobTimeout });
}

// Catches a Retain choice that writes the default, writes nothing for Outputs, does not read back after a reload, or
// leaves the row Done; and a replay of an Evaluate that retained outputs that draws the Model at rest (or any pose) in
// place of its unretained state, drops the undrawn element from the drawer, puts its diagnostic on another row or none,
// leaves the Inspector without it, or draws the Model at rest under Mean.
test('an Evaluate retaining outputs replays only what it recorded, stating each undrawn element\'s diagnostic once', { tag: '@round' }, async ({ page, studio }) => {
  const projectId = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.canonical_evaluate', 'seed', studio.home, 'retain'));
  const path = `/api/projects/${projectId}`;
  const retain = inspector(page).getByRole('combobox', { name: rolloutRetention.title, exact: true });
  async function choose(choice: keyof typeof rolloutRetention.choices) {
    const saving = page.waitForResponse((response) => response.request().method() === 'PATCH' && new URL(response.url()).pathname === path);
    await pick(retain, rolloutRetention.choices[choice]);
    const response = await saving;
    expect(response.ok(), await response.text()).toBe(true);
    const step = storedStep(await response.json() as StudioProjectSnapshot, 'baseline');
    const inline = step?.base && 'inline' in step.base ? step.base.inline : undefined;
    return (inline?.params as Record<string, unknown> | undefined)?.retention;
  }
  await page.goto(`/?project=${encodeURIComponent(projectId)}`);
  await run(page, `${path}/train-runs`, 'train');
  await run(page, `${path}/train-runs`, 'baseline');
  await reveal(page, 'Inspector');
  await expect(retain).toHaveText(rolloutRetention.choices[rolloutRetention.default]);

  expect(await choose('observations')).toBe('observations');
  await expect(runsTable(page).getByText('Out of date', { exact: true }).first()).toBeVisible();
  expect(await choose('raw_states')).toBeUndefined();
  expect(await choose('observations')).toBe('observations');
  await page.reload();
  await mapStep(page, 'baseline').click();
  await tab(page, 'Runs').click();
  await expect(retain).toHaveText(rolloutRetention.choices.observations);

  await run(page, `${path}/train-runs`, 'baseline');
  const replayed = page.waitForResponse((response) => new URL(response.url()).pathname === `${path}/scene/geometry` &&
    (response.request().postDataJSON() as { draw: { kind: string } }).draw.kind === 'recorded');
  await runsTable(page).getByRole('button', { name: /^\d+ Baseline$/ }).click();
  await tab(page, 'Scene').click();
  const reply = await (await replayed).json() as StudioSceneGeometryResponse;
  if (reply.drawn.kind !== 'recorded') throw new Error('A recorded trial was answered with another kind of pose.');
  const undrawn = reply.drawn.elements.filter(({ diagnostic }) => diagnostic);
  expect(undrawn.length).toBeGreaterThan(0);
  await expect(scene(page).locator('[data-scene-layer="bodies"], [data-scene-rest] > *')).toHaveCount(0);
  await reveal(page, 'Drawer');
  for (const { name, diagnostic } of undrawn) {
    const row = outline(page).getByRole('treeitem').filter({ hasText: name });
    await expect(row.getByRole('img', { name: diagnostic!.message, exact: true })).toHaveCount(1);
    await expect(page.getByRole('img', { name: diagnostic!.message, exact: true })).toHaveCount(1);
    await row.click();
    await expect(inspector(page).getByText(diagnostic!.message, { exact: true })).toBeVisible();
  }

  await showTrials(page, 'Mean');
  await expect(scene(page).locator('[data-scene-rest] > *')).toHaveCount(0);
});
