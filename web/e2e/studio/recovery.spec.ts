import { expect, jobTimeout } from './fixtures/studio';
import { type Page } from '@playwright/test';
import type { StudioJobSnapshot, StudioJobSubmission } from '../../src/generated/studioContracts';
import { fixture, mapStep, openResultsSlot, runName, seedManagedProject } from './fixtures/canonicalTrain';
import { isolatedTest as test, test as sharedTest } from './fixtures/studio';
import { hostPid, processExists } from './fixtures/studioRecovery';
import { submittedFor, trainPlan } from './fixtures/stored';
import { metricPlot } from './fixtures/metricPlot';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { readSaved, runsPanel, runsTable, tab, windowInspector } from './fixtures/page';

function lossCurve(page: Page) {
  return metricPlot(page, 'train_loss').getByRole('img').locator('polyline');
}

sharedTest.use({ viewport: { width: 1440, height: 900 } });

const unreachable = 'Service unreachable';

test('shows a lost service once in the bottom bar and reconnects by itself', { tag: '@slow' }, async ({ page, studio, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('ordinary-files', '2'), studio.origin);
  await page.goto(studio.origin + '/?project=' + snapshot.project_id);
  await mapStep(page, 'train').click();
  const runs = page.locator('[data-slot="primary"]').getByRole('tabpanel', { name: studioName('runs'), exact: true });
  const table = runs.getByRole('table', { name: studioName('runs'), exact: true });
  await expect(table).toBeVisible();
  await runs.getByRole('button', { name: studioName('splitDetails'), exact: true }).click();
  await tab(page, 'model').click();
  const model = page.locator('[data-slot="secondary"]').getByRole('tabpanel', { name: studioName('model'), exact: true });
  const modelNode = model.locator('.react-flow__node').first();
  await expect(modelNode).toBeVisible();
  const footer = page.locator('[data-studio-focus-region="bottom"]');
  const run = runs.getByRole('button', { name: studioName('run'), exact: true });
  await expect(run).toBeEnabled();

  await studio.stopBackend();
  await expect(footer.getByRole('alert')).toHaveText(new RegExp(unreachable));
  await expect(page.getByText(unreachable)).toHaveCount(1);
  await expect(footer.getByRole('button', { name: studioName('retry'), exact: true })).toBeEnabled();
  await expect(table).toBeVisible();
  await expect(modelNode).toBeVisible();
  await expect(mapStep(page, 'train')).toBeVisible();
  await expect(run).toBeDisabled();
  for (const region of [runs, model, page.locator('[data-studio-focus-region="map"]')]) {
    await expect(region.getByRole('alert')).toHaveCount(0);
  }

  const refetched = page.waitForResponse((response) =>
    new URL(response.url()).pathname === projectPath + '/train-runs' && response.request().method() === 'GET', { timeout: jobTimeout });
  await studio.startBackend();
  await expect(footer.getByRole('alert')).toHaveCount(0, { timeout: jobTimeout });
  expect((await refetched).ok()).toBe(true);
  await expect(run).toBeEnabled();
  await expect(table).toBeVisible();
  await expect(modelNode).toBeVisible();
});

test('a page loaded without the service shows its regions loading and the reason in the bottom bar', { tag: '@slow' }, async ({
  page, studio, request,
}) => {
  const { snapshot } = await seedManagedProject(request, await fixture('ordinary-files', '2'), studio.origin);
  const service = (url: URL) => url.pathname.startsWith('/api/');
  await page.route(service, (route) => route.abort('connectionrefused'));
  await page.goto(studio.origin + '/?project=' + snapshot.project_id);
  const footer = page.locator('[data-studio-focus-region="bottom"]');
  await expect(footer.getByRole('alert')).toHaveText(new RegExp(unreachable));
  await expect(page.getByText(unreachable)).toHaveCount(1);
  await expect(page.locator('[data-studio-focus-region="map"] [aria-busy="true"]')).toBeVisible();

  await page.unroute(service);
  await expect(mapStep(page, 'train')).toBeVisible({ timeout: jobTimeout });
  await expect(footer.getByRole('alert')).toHaveCount(0);
});

// Catches a window that says the service is unreachable while it is still reading its jobs.
// A busy Service answers the read late, and the event stream opens only at that read's cursor; the read is held here.
sharedTest('a window whose jobs read is slow shows no unreachable alert', { tag: '@jobs' }, async ({ page, studio, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('ordinary-files', '2'), studio.origin);
  const project = snapshot.project_id;
  const admission = await request.post(studio.origin + projectPath + '/train-runs', { data: {
    token: 'replayed-history', revision: snapshot.revision,
    run_keys: [{ variant: 'default', step: 'train', row: 'default' }],
  } });
  expect(admission.status(), await admission.text()).toBe(202);
  await expect.poll(async () => {
    const response = await request.get(studio.origin + '/api/jobs', { params: { project } });
    return (await response.json() as StudioJobSnapshot).jobs.map((job) => job.status);
  }, { timeout: jobTimeout }).toEqual(['succeeded']);

  let release!: () => void;
  const released = new Promise<void>((resolve) => { release = resolve; });
  const held = [new Promise<void>((resolve) => {
    void page.route((url) => url.pathname === '/api/jobs', async (route) => {
      resolve();
      await released;
      await route.continue();
    });
  })];
  await page.clock.install();
  await page.goto(studio.origin + '/?project=' + project);
  await page.clock.resume();
  await Promise.all(held);
  const health = page.waitForResponse((response) => new URL(response.url()).pathname === '/api/health');
  await page.clock.runFor(2_000);
  expect((await health).ok()).toBe(true);
  await page.clock.runFor(10_000);
  const footer = page.locator('[data-studio-focus-region="bottom"]');
  await expect(page.locator('[data-studio-focus-region="map"]')).toBeVisible();
  await expect(footer.getByRole('alert')).toHaveCount(0);

  release();
  await expect(mapStep(page, 'train')).toBeVisible();
  await page.clock.runFor(10_000);
  await expect(page.getByRole('alert')).toHaveCount(0);
});

// Catches a test whose page carries the machine's live Mandible toolbar, or a test build stamped for a walkthrough.
sharedTest('a test server serves its pages without the notes toolbar or source stamps', async ({ page, studio, request }) => {
  expect(await (await request.get(studio.origin + '/')).text()).not.toContain('/embed/notes.js');
  await page.goto(studio.origin + '/');
  await expect(page.locator('#root > *').first()).toBeAttached();
  await expect(page.locator('[data-source]')).toHaveCount(0);
});

sharedTest('an endpoint answering with an error fails its own region only', async ({ page, studio, request }) => {
  const { snapshot } = await seedManagedProject(request, await fixture('ordinary-files', '2'), studio.origin);
  await page.route((url) => url.pathname.endsWith('/op/readModelProjection'), (route) =>
    route.fulfill({ status: 500, contentType: 'application/json', body: '{"defect":"0badc0de"}' }));
  await page.goto(studio.origin + '/?project=' + snapshot.project_id);
  await mapStep(page, 'train').click();
  const runs = page.locator('[data-slot="primary"]').getByRole('tabpanel', { name: studioName('runs'), exact: true });
  await expect(runs.getByRole('table', { name: studioName('runs'), exact: true })).toBeVisible();
  await runs.getByRole('button', { name: studioName('splitDetails'), exact: true }).click();
  await tab(page, 'model').click();
  const model = page.locator('[data-slot="secondary"]').getByRole('tabpanel', { name: studioName('model'), exact: true });
  await expect(model.getByRole('alert')).toHaveText('Model unavailable');
  await expect(model.getByRole('button', { name: studioName('retry'), exact: true })).toBeVisible();
  await expect(page.locator('[data-studio-focus-region="bottom"]').getByRole('alert')).toHaveCount(0);
  await expect(runs.getByRole('alert')).toHaveCount(0);
  await expect(page.getByRole('alert')).toHaveCount(1);
});

sharedTest('a mounted Model render failure reports to the service and retries only its slot', async ({
  page, studio, request,
}) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('ordinary-files', '2'), studio.origin);
  await hostPid(studio.home);
  const message = 'Model canvas observer failed';
  await page.addInitScript((detail) => {
    const NativeObserver = window.ResizeObserver;
    window.ResizeObserver = class extends NativeObserver {
      observe(target: Element, options?: ResizeObserverOptions) {
        if (document.documentElement.dataset.failModelObserve === 'true' &&
            target.matches('[data-slot="secondary"] .studio-model-surface .react-flow__renderer')) {
          throw new Error(detail);
        }
        super.observe(target, options);
      }
    };
  }, message);
  await page.goto(studio.origin + '/?project=' + snapshot.project_id);
  await mapStep(page, 'train').click();
  const runs = runsPanel(page);
  const table = runs.getByRole('table', { name: studioName('runs'), exact: true });
  const row = table.getByRole('row').filter({ has: page.getByRole('button') });
  const inspector = windowInspector(page);
  await expect(table).toBeVisible();
  await row.getByRole('button').click();
  await expect(inspector.getByRole('heading')).toBeVisible();
  await page.evaluate(() => { document.documentElement.dataset.failModelObserve = 'true'; });
  const report = page.waitForResponse((response) => new URL(response.url()).pathname === '/api/studio/errors'
    && response.request().postDataJSON()?.message === message);
  void report.catch(() => {});
  // The split opens Scene, which shows this point-mass Model; the new slot then shows Model.
  await runs.getByRole('button', { name: studioName('splitDetails'), exact: true }).click();
  await expect(page.locator('[data-slot="secondary"]').getByRole('tabpanel', { name: studioName('scene'), exact: true })).toBeVisible();
  await tab(page, 'model').click();
  const model = page.getByRole('tabpanel', { name: studioName('model'), exact: true });
  await expect(model.getByRole('alert')).toHaveText('Model failed to render');
  expect((await report).status()).toBe(204);
  const ref = await model.getByRole('alert').getAttribute('data-note-ref');
  expect(ref).toMatch(/^[0-9a-f]{8}$/);
  await expect.poll(studio.serviceLog).toMatch(new RegExp(`Studio error ${ref} .*"kind":"render".*"region":"model"`));
  await page.evaluate(() => { delete document.documentElement.dataset.failModelObserve; });

  await runs.focus();
  await expect(inspector.getByRole('heading')).toBeVisible();
  await expect(mapStep(page, 'train')).toBeVisible();
  await expect(table).toBeVisible();
  const activity = page.getByRole('region', { name: studioName('activity'), exact: true });
  await page.getByRole('button', { name: /^Activity( \d+)?$/ }).click();
  await expect(activity.getByRole('list', { name: studioName('runs'), exact: true })).toBeVisible();
  await activity.getByRole('button', { name: studioName('close'), exact: true }).click();

  const failedReports = () => studio.serviceLog().split(`"message":"${message}"`).length - 1;
  expect(failedReports()).toBe(1);
  await model.getByRole('button', { name: studioName('retry'), exact: true }).press('Enter');
  await expect(model).toBeFocused();
  await expect(model.getByRole('alert')).toHaveCount(0);
  await expect(model.locator('.react-flow__node').first()).toBeVisible();
  await expect(table).toBeVisible();
  await expect(mapStep(page, 'train')).toBeVisible();
  await runs.focus();
  await expect(inspector.getByRole('heading')).toBeVisible();
  const current = await readSaved(request, studio.origin + projectPath);
  expect(current).toMatchObject({ revision: snapshot.revision, presentation_revision: snapshot.presentation_revision });
  expect(current.project).toEqual(snapshot.project);
  expect(failedReports()).toBe(1);
});

test('reopens the same live run and restores loss after backend and host restart', { tag: '@jobs' }, async ({
  page, request, studio,
}) => {
  // Long enough to outlive the backend's restart.
  const batches = 20000;
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('ordinary-files', String(batches)), studio.origin);
  const mounted = '/?project=' + snapshot.project_id;
  const snapshots = new URL('/api/jobs', studio.origin);
  snapshots.searchParams.set('project', snapshot.project_id);
  const jobs = async () => {
    const response = await request.get(snapshots.href);
    expect(response.ok(), await response.text()).toBe(true);
    return (await response.json() as StudioJobSnapshot).jobs;
  };

  await page.goto(studio.origin + mounted);
  await mapStep(page, 'train').click();
  await tab(page, 'runs').click();
  const submission = page.waitForResponse((response) =>
    new URL(response.url()).pathname === projectPath + '/train-runs' && response.request().method() === 'POST');
  await page.getByRole('button', { name: studioName('run'), exact: true }).click();
  const admission = await submission;
  expect(admission.status()).toBe(202);
  const items = submittedFor((await admission.json() as StudioJobSubmission).items, 'train');
  expect(items).toHaveLength(1);
  const jobId = items[0].job_id;
  if (!jobId) throw new Error('Studio did not admit the reaching run');
  const job = async () => (await jobs()).find((row) => row.job_id === jobId);

  await runsTable(page).getByRole('button').first().click();
  await openResultsSlot(page);
  const liveLoss = lossCurve(page);
  await expect(liveLoss).toHaveAttribute('points', /\S+ \S+/, { timeout: jobTimeout });
  const retainedPoints = (await liveLoss.getAttribute('points'))!.split(' ').length;
  const live = await job();
  if (!live) throw new Error('The admitted reaching run is missing');
  expect(live.status).toBe('running');
  const originalHost = await hostPid(studio.home);

  await studio.stopBackend();
  await studio.startBackend();
  expect((await job())?.status).toBe('running');
  expect(await hostPid(studio.home)).toBe(originalHost);

  process.kill(originalHost, 'SIGKILL');
  await expect.poll(() => processExists(originalHost)).toBe(false);
  expect(await hostPid(studio.home)).not.toBe(originalHost);

  const reopened = await page.context().newPage();
  await page.close();
  try {
    await reopened.goto(studio.origin + mounted);
    await mapStep(reopened, 'train').click();
    await reopened.getByRole('tab', { name: studioName('runs'), exact: true }).click();
    const plan = await trainPlan(request, projectPath, snapshot.revision);
    const row = plan.rows.find(({ request_id, attempts }) =>
      request_id === live.request_id && attempts.some((attempt) => attempt.job_id === jobId),
    );
    if (!row) throw new Error('The reopened Plan does not contain the admitted Train attempt');
    await reopened.locator('[data-slot="primary"]').getByRole('table', { name: studioName('runs'), exact: true })
      .getByRole('button', { name: runName('Train') }).click();
    await openResultsSlot(reopened);
    const restored = lossCurve(reopened);
    await expect(restored).toBeVisible();
    await expect.poll(async () =>
      (await restored.getAttribute('points'))?.split(' ').length ?? 0,
    ).toBeGreaterThanOrEqual(retainedPoints);
    await expect.poll(async () => (await job())?.status, { timeout: jobTimeout }).toBe('succeeded');
    const finished = await jobs();
    expect(finished).toHaveLength(1);
    expect(finished[0]).toMatchObject({
      job_id: jobId,
      request_id: live.request_id,
      run_key: live.run_key,
      progress: { fraction: 1, completed: batches, total: batches },
    });
  } finally {
    await reopened.close();
  }
});
