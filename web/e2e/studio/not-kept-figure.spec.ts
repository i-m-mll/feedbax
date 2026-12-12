import { expect, test, jobTimeout } from './fixtures/studio';
import type { Page } from '@playwright/test';
import type { StudioFigureMean } from '../../src/generated/studioContracts';
import { mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { showTrials } from './fixtures/controls';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { runStep, runsTable, tab } from './fixtures/page';

const figures = (page: Page) => page.getByRole('tabpanel', { name: studioName('figures'), exact: true });

// Catches a figure whose Mean reads an Evaluate output released after the figure's job, which shows the read's
// failure instead of Not kept with Recompute Result; a Recompute Result that does not make that output again, so the
// Mean still cannot be drawn; and a Mean the window does not hold.
test('a figure\'s Mean over outputs not kept shows Not kept, and Recompute Result draws it', { tag: '@jobs' }, async ({ page, studio }) => {
  const project: string = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.canonical_evaluate', 'seed-not-kept-mean-figure', studio.home, 'not-kept-figure'));
  const path = `/api/projects/${project}`;
  await page.goto(`/?project=${encodeURIComponent(project)}`);
  for (const step of ['train', 'baseline', 'analyze']) await runStep(page, path, step);
  await mapStep(page, 'baseline').click();
  await runsTable(page).getByRole('button', { name: /^\d+ Baseline$/ }).click();
  await tab(page, 'scene').click();
  await showTrials(page, 'Mean');
  await mapStep(page, 'analyze').click();
  await tab(page, 'figures').click();
  await figures(page).getByRole('button', { name: 'By trial', exact: true }).click();
  await expect(figures(page).getByText(studioName('notKept'), { exact: true })).toBeVisible({ timeout: jobTimeout });

  const holding = page.waitForResponse((response) => new URL(response.url()).pathname === `${path}/result-keeping/holds`,
    { timeout: jobTimeout });
  const drawn = page.waitForResponse((response) => new URL(response.url()).pathname === `${path}/figures/mean` && response.ok(),
    { timeout: jobTimeout });
  await figures(page).getByRole('button', { name: new RegExp(`^${studioName('recomputeResult')}\\b`) }).click();
  const { figure, holds } = await (await drawn).json() as StudioFigureMean;
  expect(holds.some((request) => request.startsWith('evaluate:'))).toBe(true);
  expect((await holding).ok()).toBe(true);
  await expect(figures(page).locator('g.scatterlayer g.trace')).toHaveCount(figure.data.length);
  await expect(figures(page).getByText(studioName('notKept'), { exact: true })).toHaveCount(0);
});
