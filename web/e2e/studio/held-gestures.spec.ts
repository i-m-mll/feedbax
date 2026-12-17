import { expect, jobTimeout, test } from './fixtures/studio';
import type { StudioJobSubmission, StudioProjectSnapshot, StudioSideRunLaunch, StudioSideRunLaunched, StudioSideRuns } from '../../src/generated/studioContracts';
import { isPlan } from './fixtures/heldRequest';
import { fixture, mapStep, runProjectFixture, seedManagedProject } from './fixtures/canonicalTrain';
import { palette, readSaved, runsTable, tab, windowInspector } from './fixtures/page';
import type { Page } from '@playwright/test';
import { stepKeys, trainPlan } from './fixtures/stored';
import { studioName, studioReason, studioRunStatus } from '../../src/components/activity/studioVocabulary';

/** Gestures made while an edit is saving run once it saves, in the order made, each on the state it finds. */
test('gestures made while an edit saves run in order once it saves', { tag: '@slow' }, async ({ page, request, studio }) => {
  const projectId: string = JSON.parse(await runProjectFixture(
    'web.e2e.studio.fixtures.canonical_evaluate', 'seed-step-rename', studio.home, 'held-gestures',
  ));
  const projectPath = `/api/projects/${projectId}`;
  const steps = async () => {
    return stepKeys(await readSaved(request, projectPath)).sort();
  };
  const modelTab = tab(page, 'model');

  await page.goto(`/?project=${encodeURIComponent(projectId)}`);
  await mapStep(page, 'train').click();
  await expect(modelTab).toHaveAttribute('aria-selected', 'false');

  // Each edit and run the page sends, in order; the first, the duplicate's save, is held until released.
  const writes: string[] = [];
  let release!: () => void;
  const released = new Promise<void>((resolve) => { release = resolve; });
  let saving!: () => void;
  const saveSent = new Promise<void>((resolve) => { saving = resolve; });
  await page.route((url) => url.pathname.startsWith(projectPath), async (route) => {
    const sent = route.request();
    const path = new URL(sent.url()).pathname.slice(projectPath.length);
    // Reads are posted too; only these edit the project or run it.
    if (sent.method() === 'GET') return route.fallback();
    if (path === '/train-runs') {
      writes.push('run ' + (sent.postDataJSON() as { run_keys: { step: string }[] }).run_keys.map(({ step }) => step).join(','));
    } else if (path === '/op/commandProjectMember' || path === '/op/replayProject') {
      writes.push(path);
    } else return route.fallback();
    if (writes.length === 1) {
      saving();
      await released;
    }
    await route.fallback();
  });

  await page.getByRole('button', { name: studioName('commandPalette'), exact: true }).click();
  await page.getByRole('dialog', { name: studioName('commandPalette') }).getByRole('option', { name: /^Duplicate Step fitting \/ Train\b/ }).click();
  await saveSent;
  await page.keyboard.press('Meta+Z');
  await page.keyboard.press('Meta+Shift+Z');
  await page.keyboard.press('Meta+2');
  await page.keyboard.press('Meta+R');
  // While the save is held, nothing made after it has run.
  await expect(modelTab).toHaveAttribute('aria-selected', 'false');
  expect(writes).toEqual(['/op/commandProjectMember']);
  release();

  // The duplicate saves, Undo removes the copy, Redo restores it, the Model view opens, and Run runs the copy it selects.
  await expect.poll(() => writes).toEqual(['/op/commandProjectMember', '/op/replayProject', '/op/replayProject', 'run train-2']);
  await expect(modelTab).toHaveAttribute('aria-selected', 'true');
  expect(await steps()).toEqual(['baseline', 'train', 'train-2']);
});

/** A gesture made while the window is still connecting runs once it connects. */
test('a gesture made while the window connects runs once it connects', async ({ page, studio }) => {
  const projectId: string = JSON.parse(await runProjectFixture(
    'web.e2e.studio.fixtures.canonical_evaluate', 'seed-step-rename', studio.home, 'held-connecting',
  ));
  const runsPath = `/api/projects/${projectId}/train-runs`;
  const runs: string[][] = [];
  page.on('request', (sent) => {
    if (sent.method() === 'POST' && new URL(sent.url()).pathname === runsPath) {
      runs.push((sent.postDataJSON() as { run_keys: { step: string }[] }).run_keys.map(({ step }) => step));
    }
  });
  // The event stream does not open until released, so the window stays connecting.
  let release!: () => void;
  const released = new Promise<void>((resolve) => { release = resolve; });
  await page.route((url) => url.pathname === '/api/events', async (route) => {
    await released;
    await route.fallback();
  });

  const planRead = page.waitForResponse((response) => new URL(response.url()).pathname === runsPath);
  await page.goto(`/?project=${encodeURIComponent(projectId)}`);
  await mapStep(page, 'train').click();
  // The plan has arrived; only the connection, which brings its statuses, is still settling.
  await planRead;
  await page.keyboard.press('Meta+R');
  await page.evaluate(() => new Promise(requestAnimationFrame));
  expect(runs).toEqual([]);
  release();

  await expect.poll(() => runs).toEqual([['train']]);
});

/** Holds the requests `matches` picks until `release` is called. */
async function holdRequests(page: Page, matches: (url: URL, method: string) => boolean) {
  let release!: () => void;
  const released = new Promise<void>((resolve) => { release = resolve; });
  await page.route((url) => matches(url, ''), async (route) => {
    if (!matches(new URL(route.request().url()), route.request().method())) return route.fallback();
    await released;
    await route.fallback();
  });
  return release;
}

/** Chooses New Step in the palette with Enter, as a keyboard user does, and checks that its menu opens once released. */
async function newStepFromPalette(page: Page, release: () => void) {
  await page.getByRole('button', { name: studioName('commandPalette'), exact: true }).click();
  const palette = page.getByRole('dialog', { name: studioName('commandPalette'), exact: true });
  await palette.getByRole('combobox').fill('New Step');
  await expect(palette.getByRole('option', { name: studioName('newStep'), exact: true })).toHaveAttribute('aria-selected', 'true');
  await palette.getByRole('combobox').press('Enter');
  await expect(palette).toBeHidden();
  const kinds = page.getByRole('menu').locator('[data-step-insert]');
  await expect(kinds).toHaveCount(0);
  release();
  // It offers the kinds of the selection it finds; made from the keyboard, it starts on the first one offered.
  await expect(page.getByRole('menu').locator('[data-step-insert]:not([data-disabled])').first()).toBeFocused();
}

test('New Step chosen in the palette while the window connects opens once it connects', async ({ page, studio }) => {
  const projectId: string = JSON.parse(await runProjectFixture(
    'web.e2e.studio.fixtures.canonical_evaluate', 'seed-step-rename', studio.home, 'held-palette-connecting',
  ));
  const release = await holdRequests(page, (url) => url.pathname === '/api/events');
  const planRead = page.waitForResponse((response) => new URL(response.url()).pathname === `/api/projects/${projectId}/train-runs`);
  await page.goto(`/?project=${encodeURIComponent(projectId)}`);
  await mapStep(page, 'train').click();
  await planRead;
  await newStepFromPalette(page, release);
});

test('New Step chosen in the palette while the plan of an edit loads opens once it loads', async ({ page, studio }) => {
  const projectId: string = JSON.parse(await runProjectFixture(
    'web.e2e.studio.fixtures.canonical_evaluate', 'seed-step-rename', studio.home, 'held-palette-plan',
  ));
  const projectPath = `/api/projects/${projectId}`;
  await page.goto(`/?project=${encodeURIComponent(projectId)}`);
  await mapStep(page, 'train').click();
  await expect(runsTable(page).getByText(studioRunStatus('not_run'), { exact: true }).first()).toBeVisible();
  // The plan of the duplicate's revision does not arrive until released.
  const release = await holdRequests(page, (url, method) => isPlan(projectPath)(url.pathname) && method !== 'POST');
  const saved = page.waitForResponse((response) => new URL(response.url()).pathname === `${projectPath}/op/commandProjectMember`);
  await page.getByRole('button', { name: studioName('commandPalette'), exact: true }).click();
  await page.getByRole('dialog', { name: studioName('commandPalette') }).getByRole('option', { name: /^Duplicate Step fitting \/ Train\b/ }).click();
  expect((await saved).ok()).toBe(true);
  await newStepFromPalette(page, release);
});

test('entering a Model composite while an edit saves happens at once', async ({ page, request, studio }) => {
  const { projectPath, configuration } = await seedManagedProject(request, []);
  await runProjectFixture('web.e2e.studio.fixtures.stored_model', studio.home, configuration.project, 'sweep');
  const opened = await request.post(`${projectPath}/op/readProjectOpened`, { data: {} });
  expect(opened.ok(), await opened.text()).toBe(true);
  await page.goto(`/?project=${encodeURIComponent((await opened.json()).snapshot.project_id)}`);
  await mapStep(page, 'baseline').click();
  await tab(page, 'model').click();
  const model = page.getByRole('tabpanel', { name: studioName('model'), exact: true });
  await expect(model.locator('[data-id="wrapper"] header')).toBeVisible();
  // The duplicate's save is held, so the workspace stays unsettled.
  const release = await holdRequests(page, (url) => url.pathname === `${projectPath}/op/commandProjectMember`);
  await page.getByRole('button', { name: studioName('commandPalette'), exact: true }).click();
  await page.getByRole('dialog', { name: studioName('commandPalette') }).getByRole('option', { name: /^Duplicate Step Evaluate\b/ }).click();
  await model.locator('[data-id="wrapper"] header').dblclick();
  await expect(model.locator('[data-id="controller"] header')).toBeVisible();
  release();
});

test('Rename chosen from an Analyze canvas menu while an edit saves opens a field that takes the new name', async ({ page, studio }) => {
  const project: string = JSON.parse(await runProjectFixture(
    'web.e2e.studio.fixtures.managed_report', 'seed_labels', studio.home, 'held-canvas-rename',
  ));
  const projectPath = `/api/projects/${project}`;
  const analysis = page.getByRole('tabpanel', { name: studioName('analysis'), exact: true });
  await page.goto(`/?project=${encodeURIComponent(project)}`);
  await mapStep(page, 'analyze').dblclick();
  await tab(page, 'analysis').click();
  const summarize = analysis.getByRole('group', { name: 'Select Summarize', exact: true });
  await expect(summarize).toBeVisible();

  // The step's rename saves while held; the operation's Rename, made meanwhile, waits for it and the state it leaves.
  const release = await holdRequests(page, (url) => url.pathname === `${projectPath}/op/commandProjectMember`);
  await page.getByRole('button', { name: studioName('commandPalette'), exact: true }).click();
  const palette = page.getByRole('dialog', { name: studioName('commandPalette'), exact: true });
  await palette.getByRole('combobox').fill('Rename Step');
  await palette.getByRole('combobox').press('Enter');
  const stepName = page.locator('[data-map-step="analyze"]').getByRole('textbox', { name: 'Rename Analyze', exact: true });
  await stepName.fill('Velocity');
  await stepName.press('Enter');
  await summarize.click({ button: 'right' });
  await page.getByRole('menuitem', { name: /^Rename\b/ }).click();
  const operationName = analysis.getByRole('textbox', { name: 'Rename Summarize', exact: true });
  await expect(operationName).toHaveCount(0);
  const saved = page.waitForResponse((response) => new URL(response.url()).pathname === `${projectPath}/op/commandProjectMember`);
  release();
  expect((await saved).ok()).toBe(true);
  await expect(page.locator('[data-map-step="analyze"]').getByText('Velocity', { exact: true })).toBeVisible();

  await expect(operationName).toBeFocused();
  await operationName.fill('Summary');
  await operationName.press('Enter');
  await expect(analysis.getByRole('group', { name: 'Select Summary', exact: true })).toBeVisible();
});

// Catches: a Run with Changes made while its step compiles that opens on a run of the plan before, launches more than
// once, or launches on a revision other than the one saved.
test('Run with Changes chosen while the plan of an edit loads opens once it loads and launches once on the saved revision', async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('ordinary-files', '2'));
  const launches: StudioSideRunLaunch[] = [];
  page.on('request', (sent) => {
    if (sent.method() === 'POST' && new URL(sent.url()).pathname === `${projectPath}/side-runs`) {
      launches.push(sent.postDataJSON() as StudioSideRunLaunch);
    }
  });
  const table = runsTable(page);
  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'train').click();
  await table.getByRole('button').first().click();
  await expect(table.getByText(studioRunStatus('not_run'), { exact: true })).toBeVisible();

  // The plan of the edit's revision does not arrive until released.
  const release = await holdRequests(page, (url, method) => isPlan(projectPath)(url.pathname) && method !== 'POST');
  const saved = page.waitForResponse((response) => response.request().method() === 'PATCH' &&
    new URL(response.url()).pathname === projectPath);
  const batches = windowInspector(page).getByRole('textbox', { name: studioName('batches'), exact: true });
  await batches.fill('3');
  await batches.press('Enter');
  const edited = await saved;
  expect(edited.ok(), await edited.text()).toBe(true);
  const { revision } = await edited.json() as StudioProjectSnapshot;

  await palette(page, 'runWithChanges');
  const dialog = page.getByRole('dialog', { name: /^Run with Changes / });
  await page.evaluate(() => new Promise(requestAnimationFrame));
  await expect(dialog).toHaveCount(0);
  release();
  const field = dialog.getByRole('textbox', { name: studioName('batches'), exact: true });
  await expect(field).toHaveValue('3');
  await field.fill('5');
  await field.press('Enter');
  await dialog.getByRole('button', { name: studioName('runWithChanges'), exact: true }).click();
  await expect(dialog).toBeHidden();
  expect(launches).toHaveLength(1);
  expect(launches[0]).toMatchObject({ revision, patches: { 'training_config.n_batches': { value: 5 } } });
});

// Catches: a Stop made before the run's step is checked that does nothing, or that stops the run more than once.
test('Stop pressed before its step is checked stops the run once, when the check arrives', { tag: '@jobs' }, async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('ordinary-files', '100000'));
  const plan = await trainPlan(request, projectPath, snapshot.revision);
  const run = await request.post(`${projectPath}/train-runs`, { data: {
    revision: snapshot.revision, run_keys: [plan.rows[0].key], token: crypto.randomUUID(),
  } });
  expect(run.status(), await run.text()).toBe(202);
  const job = (await run.json() as StudioJobSubmission).items[0].job_id!;
  const status = async () =>
    (await trainPlan(request, projectPath, snapshot.revision)).rows[0].attempts?.at(-1)?.status;
  await expect.poll(status, { timeout: jobTimeout }).toBe('running');
  const stops: unknown[] = [];
  page.on('request', (sent) => {
    if (sent.method() === 'POST' && new URL(sent.url()).pathname === '/api/jobs/stop') stops.push(sent.postDataJSON());
  });

  const release = await holdRequests(page, (url, method) => url.pathname === `${projectPath}/train-runs` && method !== 'POST');
  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'train').click();
  await runsTable(page).getByRole('button').first().click();
  await page.keyboard.press('Meta+Period');
  await page.evaluate(() => new Promise(requestAnimationFrame));
  expect(stops).toEqual([]);
  release();

  await expect.poll(status, { timeout: jobTimeout }).toBe('stopped');
  expect(stops).toEqual([expect.objectContaining({ job_ids: [job] })]);
});

// Catches: Open Run dropped or disabled on a side run whose attempt the window has yet to receive, and a Resume that
// waits for it, though the attempt's id is known. The backend starts again, so that the attempt, stopped and dismissed,
// is one of the earlier jobs; the page holds their frames back. Catches too: an Open Run that waits for good, or does
// nothing unsaid, once the attempt's read has failed, which the page makes of the frame it held.
test('Open Run on a side run whose attempt is still to come opens it once it comes or says it cannot be read, and Resume does not wait', { tag: '@jobs' }, async ({ page, request, studio }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('ordinary-files', '100000'));
  const plan = await trainPlan(request, projectPath, snapshot.revision);
  const launched = await request.post(`${projectPath}/side-runs`, { data: {
    revision: snapshot.revision, run: plan.rows[0].key, patches: { 'training_config.batch_size': { value: 2 } }, note: 'earlier',
    token: crypto.randomUUID(), until: 1,
  } });
  expect(launched.status(), await launched.text()).toBe(202);
  const { job_id: job } = (await launched.json() as StudioSideRunLaunched).submission.items[0];
  const listed = async () => (await (await request.get(`${projectPath}/side-runs`)).json() as StudioSideRuns).side_runs[0];
  await expect.poll(async () => (await listed()).status, { timeout: jobTimeout }).toBe('stopped');
  expect((await request.post(`/api/jobs/${job}/seen`)).status()).toBe(200);

  await page.addInitScript(() => {
    const listen = EventSource.prototype.addEventListener;
    const held: ((fails: boolean) => void)[] = [];
    let holding = true;
    EventSource.prototype.addEventListener = function (this: EventSource, type: string, listener: EventListener, ...rest: unknown[]) {
      const heard = type !== 'earlier_jobs' ? listener : (event: Event) => {
        if (!holding || !(event instanceof MessageEvent)) { listener.call(this, event); return; }
        held.push((fails) => {
          const read = JSON.parse(event.data);
          const unreadable = read.jobs.map(({ project_id, job_id, label }: Record<string, string>) => ({ project_id, job_id, label, reason: 'OSError()' }));
          const data = fails ? JSON.stringify({ ...read, jobs: [], unreadable }) : event.data;
          listener.call(this, new MessageEvent(event.type, { data, lastEventId: event.lastEventId }));
        });
      };
      (listen as (...args: unknown[]) => void).call(this, type, heard, ...rest);
    } as typeof listen;
    const release = (fails: boolean) => () => { holding = false; for (const tell of held.splice(0)) tell(fails); };
    window.addEventListener('release-earlier-jobs', release(false));
    window.addEventListener('fail-earlier-jobs', release(true));
  });
  const resumed: string[] = [];
  await page.route((url) => url.pathname.endsWith('/resume'), async (route) => {
    resumed.push(new URL(route.request().url()).pathname);
    await route.abort();
  });
  const results = tab(page, 'results');
  const line = page.getByRole('list', { name: studioName('sideRuns'), exact: true }).getByRole('button').first();
  /** Opens the window on a backend that has read no job, and selects the side run. */
  const awaiting = async () => {
    await page.goto('about:blank');
    await studio.stopBackend();
    await studio.startBackend();
    await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
    await mapStep(page, 'train').click();
    await tab(page, 'runs').click();
    await line.click();
    await expect(results).toHaveAttribute('aria-selected', 'false');
  };
  const openRun = async (then: 'release-earlier-jobs' | 'fail-earlier-jobs') => {
    await palette(page, 'openRun');
    await page.evaluate(() => new Promise(requestAnimationFrame));
    await expect(results).toHaveAttribute('aria-selected', 'false');
    await page.evaluate((event) => window.dispatchEvent(new Event(event)), then);
  };
  await awaiting();
  await palette(page, 'resume');
  await expect.poll(() => resumed).toEqual([`${projectPath}/jobs/${job}/resume`]);

  await openRun('release-earlier-jobs');
  await expect(results).toHaveAttribute('aria-selected', 'true');

  await awaiting();
  await openRun('fail-earlier-jobs');
  await expect(line).toHaveAccessibleDescription(studioReason('unreadable', 'earlier'));
  await expect(results).toHaveAttribute('aria-selected', 'false');
});
