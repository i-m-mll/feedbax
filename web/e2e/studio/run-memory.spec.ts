import type { APIRequestContext, Page } from '@playwright/test';
import type { RunMemory, StudioJobSnapshot, StudioJobSubmission } from '../../src/generated/studioContracts';
import { expect, jobTimeout, test } from './fixtures/studio';
import { fixture, mapStep, seedManagedProject } from './fixtures/canonicalTrain';
import { hostCommand } from './fixtures/host';
import { hostReasons } from './fixtures/stepConditions';
import { trainPlan } from './fixtures/stored';
import { studioName, studioRunStatus } from '../../src/components/activity/studioVocabulary';
import { runsPanel } from './fixtures/page';

const GIB = 2 ** 30;

async function setMemory(request: APIRequestContext, limit: number | null) {
  const changed = await request.put('/api/run-memory', { data: { limit } });
  expect(changed.ok(), await changed.text()).toBe(true);
  return await changed.json() as RunMemory;
}

// The Host is shared by this worker's tests, so each leaves its default pool.
test.afterEach(async ({ request }) => { await setMemory(request, null); });

async function openSettings(page: Page, request: APIRequestContext) {
  const { snapshot, configuration } = await seedManagedProject(request, []);
  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await expect(page.getByRole('heading', { level: 1, name: configuration.project })).toBeVisible();
  await page.getByRole('button', { name: studioName('settings'), exact: true }).click();
  return page.getByRole('region', { name: studioName('settings'), exact: true });
}

/** Submits the Train runs at `indices` of a project whose runs are long, and gives their jobs. */
async function submit(request: APIRequestContext, projectPath: string, revision: string, indices: readonly number[]) {
  const runs = (await trainPlan(request, projectPath, revision)).rows.filter(({ key }) => key.step === 'train');
  const submitted = await request.post(`${projectPath}/train-runs`, { data: {
    revision, token: crypto.randomUUID(), run_keys: indices.map((index) => runs[index].key),
  } });
  expect(submitted.status(), await submitted.text()).toBe(202);
  return (await submitted.json() as StudioJobSubmission).items.map(({ job_id }) => job_id!);
}

async function jobStatus(request: APIRequestContext, jobId: string) {
  const read = await request.get('/api/jobs');
  expect(read.ok(), await read.text()).toBe(true);
  return (await read.json() as StudioJobSnapshot).jobs.find((job) => job.job_id === jobId)?.status;
}

// Catches: a setting that shows no machine total, or one that is not kept by the Host.
test('Memory for Runs shows the machine\'s memory and keeps a changed value', async ({ page, request }) => {
  const settings = await openSettings(page, request);
  const field = settings.getByRole('textbox', { name: studioName('memoryForRuns'), exact: true });
  const { total, default: half } = await setMemory(request, null);
  await expect(field).toHaveValue(String(Math.round(half / GIB * 10) / 10));
  await expect(settings.locator('[data-machine-memory]')).toContainText(String(Math.round(total / GIB * 10) / 10));
  await field.fill('3');
  await field.press('Enter');
  await expect.poll(async () => (await (await request.get('/api/run-memory')).json() as RunMemory).limit).toBe(3 * GIB);
  await page.reload();
  await page.getByRole('button', { name: studioName('settings'), exact: true }).click();
  await expect(page.getByRole('region', { name: studioName('settings'), exact: true })
    .getByRole('textbox', { name: studioName('memoryForRuns'), exact: true })).toHaveValue('3');
});

// Catches: a run waiting for memory drawn as queued or running, or with no word of what it waits for.
test('a run waiting for memory reads Starting, waiting for memory', { tag: '@jobs' }, async ({ page, request, studio }) => {
  const { snapshot, projectPath, configuration } = await seedManagedProject(
    request, await fixture('ordinary-files', '6000', '0.001', '0.002'));
  const [first] = await submit(request, projectPath, snapshot.revision, [0]);
  // A Train claims once it has compiled, after it is running.
  let claimed = 0;
  await expect.poll(async () => claimed = Number(await hostCommand(studio.home, `
print(max((event["data"]["need"] for event in host.events({"instance": host.ping()["stream_id"], "position": 0}, limit=1024)["events"]
           if event["kind"] == "memory_claim" and event["job_id"] == sys.argv[2]), default=0))`, first)),
  { timeout: jobTimeout }).toBeGreaterThan(0);
  // The second run's claim is about the first's, so it does not fit beside it.
  await setMemory(request, Math.floor(claimed * 1.5));
  const [second] = await submit(request, projectPath, snapshot.revision, [1]);
  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await page.getByRole('button', { name: /^Activity( \d+)?$/ }).click();
  const attempt = page.getByRole('region', { name: studioName('activity'), exact: true })
    .getByRole('region', { name: configuration.project, exact: true }).locator(`[data-job="${second}"]`);
  await expect(attempt).toContainText('Waiting for memory', { timeout: jobTimeout });
  await expect(attempt).toContainText(studioRunStatus('starting'));
  const stopped = await request.post('/api/jobs/stop', { data: { job_ids: [first, second], mode: 'force' } });
  expect(stopped.ok(), await stopped.text()).toBe(true);
});

// Catches: a run refused for memory that runs anyway, or whose Problem is not drawn on the run, or drawn twice.
test('a run that cannot fit fails with its Problem, shown once on the run', { tag: '@jobs' }, async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('ordinary-files', '2'));
  await setMemory(request, 2 ** 20);
  const jobs = await submit(request, projectPath, snapshot.revision, [0]);
  await expect.poll(() => jobStatus(request, jobs[0]), { timeout: jobTimeout }).toBe('failed');
  const [reason] = await hostReasons(request, jobs);
  expect(reason).toContain('Memory for runs');
  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'train').press('Enter');
  const runs = runsPanel(page);
  await expect(runs.getByRole('row').filter({ hasText: studioRunStatus('failed') })).toContainText(reason, { timeout: jobTimeout });
  await expect(page.getByText(reason, { exact: true })).toHaveCount(1);
});
