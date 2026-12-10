import type { StudioJobSnapshot } from '../../src/generated/studioContracts';
import { expect, jobTimeout, test } from './fixtures/studio';
import { runProjectFixture } from './fixtures/canonicalTrain';
import { runStep, runsTable } from './fixtures/page';

// Catches an Analyze that reports nothing while it runs, so its bar has no value: here its count over saved updates.
test('a running Analyze shows a bar with the share of its saved updates done', { tag: '@jobs' }, async ({ page, request, studio }) => {
  const project = JSON.parse(await runProjectFixture(
    'web.e2e.studio.fixtures.canonical_evaluate', 'seed-analyze-progress', studio.home, 'analyze-progress'));
  await page.goto(`/?project=${encodeURIComponent(project)}`);
  const projectPath = `/api/projects/${encodeURIComponent(project)}`;
  const table = runsTable(page);
  await runStep(page, projectPath, 'train');
  await runStep(page, projectPath, 'analyze', { done: 0 });
  await expect(table.getByRole('progressbar')).toHaveAttribute('value', /^0?\.\d*[1-9]/, { timeout: jobTimeout });
  const jobs = await request.get('/api/jobs', { params: { project } });
  expect(jobs.ok(), await jobs.text()).toBe(true);
  const running = (await jobs.json() as StudioJobSnapshot).jobs.filter(({ status }) => status === 'running');
  const stopped = await request.post('/api/jobs/stop', { data: { job_ids: running.map(({ job_id }) => job_id), mode: 'force' } });
  expect(stopped.ok(), await stopped.text()).toBe(true);
});
