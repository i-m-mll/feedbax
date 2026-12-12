import { expect, test } from './fixtures/studio';
import type { Page } from '@playwright/test';
import type { StudioSceneGeometryResponse } from '../../src/generated/studioContracts';
import { mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { reveal, showTrials } from './fixtures/controls';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { detailsDrawer, runStep, runsTable, tab, windowInspector } from './fixtures/page';

const scene = (page: Page) => page.getByRole('tabpanel', { name: studioName('scene'), exact: true });
const outline = (page: Page) => detailsDrawer(page)
  .getByRole('tree', { name: studioName('outline'), exact: true });

// Catches a replay of an Evaluate that keeps outputs and not states that draws a pose in place of the mechanism's
// unrecorded state (at rest, or the trial's start beneath), drops the root effector's track, leaves the mechanism in the
// composite out of the drawer, puts its diagnostic on another row or none, leaves the Inspector without it, or under
// Mean draws the mechanism from the Task's inits, beneath or in place, instead of stating its diagnostic.
test('an Evaluate keeping outputs replays only what it recorded, stating the undrawn mechanism\'s diagnostic once', { tag: '@jobs' }, async ({ page, studio }) => {
  const projectId = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.retain_outputs', 'seed', studio.home, 'retain'));
  const path = `/api/projects/${projectId}`;
  await page.goto(`/?project=${encodeURIComponent(projectId)}`);
  await mapStep(page, 'baseline').click();
  await tab(page, 'runs').click();
  await runStep(page, path, 'train');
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
