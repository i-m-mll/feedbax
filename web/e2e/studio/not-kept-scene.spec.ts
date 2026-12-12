import { expect, test, jobTimeout } from './fixtures/studio';
import type { Page } from '@playwright/test';
import type { StudioTrialReplayResponse } from '../../src/generated/studioContracts';
import { mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { studioName, studioRunStatus } from '../../src/components/activity/studioVocabulary';
import { runsPanel, runsTable, tab } from './fixtures/page';

const scene = (page: Page) => page.getByRole('tabpanel', { name: studioName('scene'), exact: true });

// Catches a Scene of an Evaluate whose positions are not kept that shows a read failure, or nothing, instead of Not
// kept with Recompute Result; and a Recompute Result that does not make the positions again, so the Scene still cannot
// draw the trial, or whose replay the window does not hold.
test('the Scene of an Evaluate whose positions are not kept shows Not kept, and Recompute Result draws the trial', { tag: '@jobs' }, async ({ page, request, studio }) => {
  const project: string = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.not_kept_scene', 'seed', studio.home, 'not-kept-scene'));
  const path = '/api/projects/' + project;
  await page.goto('/?project=' + encodeURIComponent(project));
  for (const step of ['train', 'baseline']) {
    await mapStep(page, step).click();
    await tab(page, 'runs').click();
    await runsPanel(page).getByRole('button', { name: studioName('run'), exact: true }).click();
    await expect(runsTable(page).getByText(studioRunStatus('succeeded'), { exact: true }).first()).toBeVisible({ timeout: jobTimeout });
  }

  await runsTable(page).getByRole('button').first().click();
  await tab(page, 'scene').click();
  await expect(scene(page).getByText(studioName('notKept'), { exact: true })).toBeVisible();

  const holding = page.waitForResponse((response) => new URL(response.url()).pathname === `${path}/result-keeping/holds`,
    { timeout: jobTimeout });
  const read = page.waitForResponse(async (response) => response.request().method() === 'POST'
    && new URL(response.url()).pathname === `${path}/evaluate-replay` && response.ok(), { timeout: jobTimeout });
  await scene(page).getByRole('button', { name: new RegExp(`^${studioName('recomputeResult')}\\b`) }).click();
  expect((await (await read).json() as StudioTrialReplayResponse).held).toBe(true);
  expect((await holding).ok()).toBe(true);
  await expect(scene(page).locator('[data-scene-cursor]')).toBeVisible();
  await expect(scene(page).getByText(studioName('notKept'), { exact: true })).toHaveCount(0);
});
