import type { Page } from '@playwright/test';
import type { StudioJobSnapshot } from '../../src/generated/studioContracts';
import { expect, jobTimeout, test } from './fixtures/studio';
import { mapStep, runProjectFixture } from './fixtures/canonicalTrain';

test.use({ viewport: { width: 1440, height: 900 } });

const tab = (page: Page, name: string) => page.getByRole('tab', { name, exact: true });

async function run(page: Page, step: string) {
  await mapStep(page, step).click();
  await tab(page, 'Runs').click();
  await page.getByRole('tabpanel', { name: 'Runs', exact: true }).getByRole('button', { name: 'Run', exact: true }).click();
}

// Catches an Analyze that reports nothing while it runs, so its bar has no value: here its count over saved updates.
test('a running Analyze shows a bar with the share of its saved updates done', { tag: '@jobs' }, async ({ page, request, studio }) => {
  const project = JSON.parse(await runProjectFixture(
    'web.e2e.studio.fixtures.canonical_evaluate', 'seed-analyze-progress', studio.home, 'analyze-progress'));
  await page.goto(`/?project=${encodeURIComponent(project)}`);
  const table = page.getByRole('table', { name: 'Runs', exact: true });
  await run(page, 'train');
  await expect(table.getByText('Done', { exact: true })).toBeVisible({ timeout: jobTimeout });
  await run(page, 'analyze');
  await expect(table.getByRole('progressbar')).toHaveAttribute('value', /^0?\.\d*[1-9]/, { timeout: jobTimeout });
  const jobs = await request.get('/api/jobs', { params: { project } });
  expect(jobs.ok(), await jobs.text()).toBe(true);
  const running = (await jobs.json() as StudioJobSnapshot).jobs.filter(({ status }) => status === 'running');
  const stopped = await request.post('/api/jobs/stop', { data: { job_ids: running.map(({ job_id }) => job_id), mode: 'force' } });
  expect(stopped.ok(), await stopped.text()).toBe(true);
});
