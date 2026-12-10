import { expect, test } from './fixtures/studio';
import type { Page } from '@playwright/test';
import type { StudioProjectSnapshot, StudioSceneGeometryResponse, StudioTrainAuthoring } from '../../src/generated/studioContracts';
import { mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { pick, reveal, showTrials } from './fixtures/controls';
import { storedStep } from './fixtures/stored';
import { studioName, studioRunStatus } from '../../src/components/activity/studioVocabulary';
import { detailsDrawer, runStep, runsTable, tab, windowInspector } from './fixtures/page';

const retention = '/params/retention';
const scene = (page: Page) => page.getByRole('tabpanel', { name: studioName('scene'), exact: true });
const outline = (page: Page) => detailsDrawer(page)
  .getByRole('tree', { name: studioName('outline'), exact: true });
const retain = (page: Page) => windowInspector(page).locator(`[data-field="${retention}"]`).getByRole('combobox');

async function openBaseline(page: Page) {
  await mapStep(page, 'baseline').click();
  await tab(page, 'runs').click();
}

/**
 * Opens the project on the Evaluate step, and gives the labels the Service's form gives the Retain choice's values. The
 * form is read once, when the step is first shown, which may be as the project opens.
 */
async function openProject(page: Page, projectId: string, path: string) {
  const read = page.waitForResponse((response) => new URL(response.url()).pathname === `${path}/authoring/train/baseline`);
  await page.goto(`/?project=${encodeURIComponent(projectId)}`);
  await openBaseline(page);
  const form = await (await read).json() as StudioTrainAuthoring;
  const control = form.fields.find(({ id }) => id === retention)?.control;
  if (control?.kind !== 'choice') throw new Error('The Evaluate form offers no Retain choice.');
  return Object.fromEntries(control.options.map(({ value, label }) => [String(value), label]));
}

// Catches a Retain choice that writes the default, writes nothing for Outputs, does not read back after a reload, or
// leaves the row Done; and a replay of an Evaluate that retained outputs that draws a pose in place of the mechanism's
// unretained state (at rest, or the trial's start beneath), drops the root effector's track, leaves the mechanism in the
// composite out of the drawer, puts its diagnostic on another row or none, leaves the Inspector without it, or under
// Mean draws the mechanism from the Task's inits, beneath or in place, instead of stating its diagnostic.
test('an Evaluate retaining outputs replays only what it recorded, stating the undrawn mechanism\'s diagnostic once', { tag: '@jobs' }, async ({ page, studio }) => {
  const projectId = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.retain_outputs', 'seed', studio.home, 'retain'));
  const path = `/api/projects/${projectId}`;
  async function choose(label: string) {
    const saving = page.waitForResponse((response) => response.request().method() === 'PATCH' && new URL(response.url()).pathname === path);
    await pick(retain(page), label);
    const response = await saving;
    expect(response.ok(), await response.text()).toBe(true);
    const step = storedStep(await response.json() as StudioProjectSnapshot, 'baseline');
    const inline = step?.base && 'inline' in step.base ? step.base.inline : undefined;
    return (inline?.params as Record<string, unknown> | undefined)?.retention;
  }
  const labels = await openProject(page, projectId, path);
  await runStep(page, path, 'train');
  await runStep(page, path, 'baseline');
  await reveal(page, 'inspector');
  await expect(retain(page)).toHaveText(labels.raw_states);

  expect(await choose(labels.observations)).toBe('observations');
  await expect(runsTable(page).getByText(studioRunStatus('stale'), { exact: true }).first()).toBeVisible();
  expect(await choose(labels.raw_states)).toBeUndefined();
  await expect(runsTable(page).getByText(studioRunStatus('succeeded'), { exact: true }).first()).toBeVisible();
  expect(await choose(labels.observations)).toBe('observations');
  await page.reload();
  await openBaseline(page);
  await expect(retain(page)).toHaveText(labels.observations);

  await runStep(page, path, 'baseline');
  const replayed = page.waitForResponse((response) => new URL(response.url()).pathname === `${path}/scene/geometry` &&
    (response.request().postDataJSON() as { draw: { kind: string } }).draw.kind === 'recorded');
  await runsTable(page).getByRole('button', { name: /^\d+ Baseline$/ }).click();
  await tab(page, 'scene').click();
  const reply = await (await replayed).json() as StudioSceneGeometryResponse;
  if (reply.drawn.kind !== 'recorded') throw new Error('A recorded trial was answered with another kind of pose.');
  const undrawn = reply.drawn.elements.filter(({ address }) => address.composites.includes('body'));
  expect(undrawn.map(({ diagnostic }) => diagnostic?.kind)).toEqual(['state_not_retained']);
  await expect(scene(page).locator('[data-scene-track]')).not.toHaveCount(0);
  await expect(scene(page).locator('[data-scene-layer="bodies"], [data-scene-rest] > *')).toHaveCount(0);
  await reveal(page, 'drawer');
  const [{ name, diagnostic }] = undrawn;
  if (diagnostic?.kind !== 'state_not_retained') throw new Error('The mechanism in the composite is drawn.');
  const row = outline(page).getByRole('treeitem').filter({ hasText: name });
  await expect(row.getByRole('img', { name: diagnostic.message, exact: true })).toHaveCount(1);
  await expect(page.getByRole('img', { name: diagnostic.message, exact: true })).toHaveCount(1);
  await row.click();
  await expect(windowInspector(page).getByText(diagnostic.message, { exact: true })).toBeVisible();

  const averaged = page.waitForResponse((response) => {
    if (new URL(response.url()).pathname !== `${path}/scene/geometry`) return false;
    const { draw } = response.request().postDataJSON() as { draw: { kind: string; poses?: unknown[]; initial_pose?: unknown } };
    return draw.kind === 'recorded' && draw.poses?.length === 1 && draw.initial_pose === undefined;
  });
  await showTrials(page, 'Mean');
  const mean = await (await averaged).json() as StudioSceneGeometryResponse;
  if (mean.drawn.kind !== 'recorded') throw new Error('The Mean was answered with another kind of pose.');
  expect(mean.drawn.elements.find(({ address }) => address.composites.includes('body'))?.diagnostic).toEqual(diagnostic);
  await expect(row.getByRole('img', { name: diagnostic.message, exact: true })).toHaveCount(1);
  await expect(scene(page).locator('[data-scene-layer="bodies"], [data-scene-rest] > *')).toHaveCount(0);
});
