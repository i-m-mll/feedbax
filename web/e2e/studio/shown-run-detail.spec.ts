import type { Page } from '@playwright/test';
import { expect, test } from './fixtures/studio';
import type { StudioRunDetailsRead } from '../../src/generated/studioContracts';
import { mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { runsPanel, tab } from './fixtures/page';

const module = 'web.e2e.studio.fixtures.populated';

const shownTrials = (page: Page) => runsPanel(page)
  .getByRole('table', { name: studioName('runs'), exact: true }).locator('[data-result-run] [data-run-record="trials"]');

// Catches a window that reads what Evaluate results recorded for runs it does not show, so opening a project reads
// every Evaluate's results, or one that never reads it, so a shown run's trials stay blank.
test('the window reads the recorded trials of the Evaluate runs it shows, and of no others', { tag: '@slow' }, async ({ page, studio }) => {
  // The first run after a change to Feedbax's source computes the project's saved results.
  test.setTimeout(300_000);
  const name = 'shown-run-detail';
  const project: string = JSON.parse(await runProjectFixture(module, 'seed', studio.home, name, '10'));
  await runProjectFixture(module, 'results', studio.home, name, '10');
  const asked = new Set<string>();
  page.on('request', (sent) => {
    if (sent.method() !== 'POST' || !new URL(sent.url()).pathname.endsWith('/run-details')) return;
    for (const { step } of (sent.postDataJSON() as StudioRunDetailsRead).keys) asked.add(step);
  });
  await page.goto(`/?project=${encodeURIComponent(project)}`);
  await tab(page, 'runs').click();
  await mapStep(page, 'evaluate-0').click();
  await expect(shownTrials(page)).toHaveText([/^[1-9]\d*$/]);
  expect([...asked]).toEqual(['evaluate-0']);

  await mapStep(page, 'evaluate-1').click();
  await expect(shownTrials(page)).toHaveText([/^[1-9]\d*$/]);
  expect([...asked].sort()).toEqual(['evaluate-0', 'evaluate-1']);
});
