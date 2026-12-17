import { expect, test } from './fixtures/studio';
import type { Page } from '@playwright/test';
import type { StudioProjectDocument } from '../../src/generated/studioContracts';
import { appendManagedFiles, mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { trialPicker } from './fixtures/controls';
import { slotPinAnalyze } from './fixtures/seeds/slotPin';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { tab } from './fixtures/page';

const panel = (page: Page, name: string) => page.getByRole('tabpanel', { name, exact: true });
const footer = (page: Page) => page.locator('[data-studio-focus-region="bottom"]');

// Catches a pin that does not keep its step when another is selected, one that freezes the slot's trial as well as its
// step (the pinned Scene not following the one clock), and one not kept with the split across a reload.
test('a Scene pinned on an Evaluate stays beside its Analyze\'s figures and follows the clock', async ({ page, request, studio }) => {
  const project: string = JSON.parse(await runProjectFixture(
    'web.e2e.studio.fixtures.canonical_evaluate', 'seed', studio.home, 'slot-pin',
  ));
  const opened = await request.post(`/api/projects/${project}/op/readProjectOpened`, { data: {} });
  expect(opened.ok(), await opened.text()).toBe(true);
  const { snapshot } = await opened.json() as StudioProjectDocument;
  await appendManagedFiles(request, snapshot, await slotPinAnalyze());

  await page.goto('/?project=' + encodeURIComponent(project));
  await mapStep(page, 'baseline').click();
  await tab(page, 'runs').click();
  await page.getByRole('button', { name: studioName('splitDetails'), exact: true }).click();
  await tab(page, 'scene').click();
  const scene = panel(page, 'Scene');
  await expect(scene.getByRole('group', { name: studioName('scene'), exact: true })).toBeVisible();
  await scene.getByRole('button', { name: studioName('pin'), exact: true }).click();

  await mapStep(page, 'analyze').click();
  await panel(page, 'Runs').click();
  await tab(page, 'figures').click();
  await expect(panel(page, 'Figures')).toBeVisible();
  await expect(scene.getByRole('button', { name: studioName('unpin'), exact: true })).toBeVisible();
  await expect(scene.getByText('Baseline', { exact: true })).toBeVisible();

  await expect(trialPicker(page)).toHaveText('nominal');
  const target = scene.getByRole('button', { name: 'Select target_pos', exact: true });
  await expect(target).toHaveCount(0);
  await footer(page).getByRole('slider', { name: studioName('playbackPosition') }).press('End');
  await expect(target.locator('[data-scene-shown]')).toHaveCount(1);

  await page.reload();
  await expect(panel(page, 'Figures')).toBeVisible();
  await expect(scene.getByText('Baseline', { exact: true })).toBeVisible();
  await expect(scene.getByRole('group', { name: studioName('scene'), exact: true })).toBeVisible();
});
