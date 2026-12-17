import type { APIRequestContext, Page } from '@playwright/test';
import type { StudioJobSnapshot } from '../../src/generated/studioContracts';
import { expect, jobTimeout, test } from './fixtures/studio';
import { fixture, mapStep, seedManagedProject } from './fixtures/canonicalTrain';
import { reveal } from './fixtures/controls';
import { watchInspector } from './fixtures/inspectorWatch';
import { failStep, holdSource, hostReasons } from './fixtures/stepConditions';
import { studioName, studioReason, studioRunStatus } from '../../src/components/activity/studioVocabulary';
import { runsPanel, runsTable, tab, windowInspector } from './fixtures/page';

// Every Train fails at once on this backend, with the Host's reason.
/** The text of the exception every Train's worker raises on this backend (`tests/support/minimal_worker.py`). */
const FAILURE = 'Update 1 failed in minimal_worker';

test.use({ viewport: { width: 1440, height: 1600 }, studioBackend: 'conditions' });

test('a failed Train run draws the Host\'s reason in its row', { tag: '@jobs' }, async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('ordinary-files', '2'));
  const jobs = await failStep(request, projectPath, snapshot.revision, 'train');
  await page.goto('/?project=' + snapshot.project_id);
  await mapStep(page, 'train').press('Enter');
  const rows = runsPanel(page).getByRole('table', { name: studioName('runs'), exact: true })
    .getByRole('row').filter({ hasText: studioRunStatus('failed') });
  await expect(rows).toHaveCount(jobs.length, { timeout: jobTimeout });
  const [reason, ...others] = new Set(await hostReasons(request, jobs));
  expect(others).toEqual([]);
  for (const row of await rows.all()) await expect(row).toContainText(reason);
});

// Catches: a failed run's line in Activity that shows the text of the exception its worker raised, rather than the
// failure the Host stored: here a defect, shown by its ref.
test('a failed run\'s Activity line states its failure and no exception text', { tag: '@jobs' }, async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('ordinary-files', '2'));
  const [job] = await failStep(request, projectPath, snapshot.revision, 'train');
  await page.goto('/?activity=1');
  const line = page.getByRole('list', { name: studioName('runs'), exact: true })
    .getByRole('region', { name: snapshot.project_id, exact: true }).getByRole('listitem');
  await expect(line.getByText(studioRunStatus('failed'), { exact: true })).toBeVisible({ timeout: jobTimeout });
  const listed = (await (await request.get('/api/jobs')).json() as StudioJobSnapshot).jobs.find(({ job_id }) => job_id === job);
  const failure = listed?.outcome?.error;
  expect(failure && 'defect' in failure).toBe(true);
  await expect(line).toContainText(studioReason('runDefect', (failure as { defect: string }).defect));
  await expect(line).not.toContainText(FAILURE);
});

// Catches: a Run click that changes nothing in view while it is submitted, and a disabled Run that gives no reason.
test('Run is acknowledged while it is submitted, and a disabled Run says why', { tag: '@jobs' }, async ({ page, request, studio }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('ordinary-files', '2'));
  await page.goto('/?project=' + snapshot.project_id);
  await mapStep(page, 'train').press('Enter');
  const run = runsPanel(page).getByRole('button', { name: studioName('run'), exact: true }).first();
  await expect(run).toBeEnabled();
  const admit = await holdSource(studio, 'admission-gate');
  const submitted = page.waitForResponse((response) => response.request().method() === 'POST'
    && new URL(response.url()).pathname === `${projectPath}/train-runs`);
  await run.click();
  await expect(run).toHaveAttribute('aria-busy', 'true');
  await admit();
  expect((await submitted).status()).toBe(202);
  await expect(run).not.toHaveAttribute('aria-busy');
  // A Train with no Objective cannot run.
  const cut = await request.patch(projectPath, { data: {
    revision: snapshot.revision, address: { kind: 'step', id: 'train' },
    patches: [{ op: 'remove', path: '/base/inline/trial_documents/objective' }],
  } });
  expect(cut.ok(), await cut.text()).toBe(true);
  await expect(run).toBeDisabled();
  await expect(run).toHaveAccessibleDescription(/\S/);
});

/** Opens the project with the Train's one run failed and chosen in the Runs table, and its failure read. */
async function chooseFailedRun(page: Page, request: APIRequestContext) {
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('ordinary-files', '2'));
  const jobs = await failStep(request, projectPath, snapshot.revision, 'train');
  const inspector = windowInspector(page);
  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'train').click();
  await tab(page, 'runs').click();
  await reveal(page, 'inspector');
  const failed = runsTable(page).getByRole('row').filter({ hasText: studioRunStatus('failed') });
  await expect(failed).toHaveCount(1, { timeout: jobTimeout });
  const [reason] = await hostReasons(request, jobs);
  await failed.getByRole('button').first().click();
  await expect(inspector.getByText(reason)).toBeVisible();
  await expect(inspector.locator('[aria-busy="true"]')).toHaveCount(0);
  return { inspector, reason, batches: inspector.getByRole('textbox', { name: studioName('batches'), exact: true }) };
}

// Catches: a chosen run's fields drawn before its reasons, which push them down when they are read.
test('a chosen run\'s fields wait for its reasons, and nothing drawn moves', { tag: '@jobs' }, async ({ page, request, studio }) => {
  const { inspector, reason, batches } = await chooseFailedRun(page, request);
  // A new backend process has checked nothing, and the gate holds every check.
  const release = await holdSource(studio, 'check-gate');
  await studio.stopBackend();
  await studio.startBackend();
  await page.reload();
  await expect(inspector.locator('[data-status-unread]').first()).toBeVisible();
  const watched = await watchInspector(page);
  await expect(inspector.locator('h3')).toBeVisible();
  await expect(inspector.locator('[data-region-loading]:not(:empty)').first()).toBeVisible();
  await expect(batches).toBeHidden();
  await release();
  await expect(inspector.getByText(reason)).toBeVisible();
  await expect(batches).toBeVisible();
  expect(await watched()).toEqual({ moved: [], blank: false });
});

// Catches: an edit of a chosen run that hides, moves or remounts the field being edited while its new status is read,
// or that leaves the reason of the revision before it on screen.
test('a field of a chosen run stays in place with its draft while an edit\'s results are read', { tag: '@jobs' }, async ({ page, request, studio }) => {
  const { inspector, reason, batches } = await chooseFailedRun(page, request);
  const release = await holdSource(studio, 'check-gate');
  await batches.focus();
  const watched = await watchInspector(page);
  await batches.fill('5');
  await batches.press('Enter');
  await expect(inspector.locator('[data-status-unread]').first()).toBeVisible();
  await batches.fill('7');
  await expect(inspector.getByText(reason)).toHaveCount(0);
  await expect(inspector.locator('[aria-busy="true"]:not([data-status-unread]) > div > div')).toBeVisible();
  await expect(batches).toBeFocused();
  await expect(batches).toHaveValue('7');
  expect(await watched()).toEqual({ moved: [], blank: false });
  await release();
  // The edited run has not run, so no reason of its own replaces the one it had.
  await expect(inspector.locator('[data-status-unread]')).toHaveCount(0);
  await expect(inspector.getByText(reason)).toHaveCount(0);
  await expect(batches).toBeFocused();
  await expect(batches).toHaveValue('7');
});
