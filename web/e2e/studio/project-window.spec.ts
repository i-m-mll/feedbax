import { expect, test, jobTimeout } from './fixtures/studio';
import { type Locator } from '@playwright/test';
import { mkdtemp, readFile, rename, writeFile } from 'node:fs/promises';
import { basename, join } from 'node:path';
import { type StudioJobSubmission, type StudioSceneGeometryRequest } from '../../src/generated/studioContracts';
import {
  captureStudioWindow, chooseSweepValue, enter, fixture, mapStep, seedManagedProject, mapCard } from './fixtures/canonicalTrain';
import { trialPicker } from './fixtures/controls';
import { isPlan } from './fixtures/heldRequest';
import { longReplicateNames, planarAndFlat, refusedException, sceneModels } from './fixtures/seeds/projectWindow';
import { scanStudio } from './fixtures/studioAccessibility';
import { tabTo } from './fixtures/studioKeyboard';
import { trainPlan } from './fixtures/stored';
import { studioName, studioProblemDetail, studioRunStatus } from '../../src/components/activity/studioVocabulary';
import { readSaved, runsPanel, runsTable, tab, windowInspector } from './fixtures/page';

const rejectedDeclarations = [
  { name: 'invalid JSON', content: '{', field: 'Expecting property name enclosed in double quotes' },
  {
    name: 'invalid Store field',
    content: JSON.stringify({ schema_version: 'feedbax.project.v1', store: ['an invalid Store value'] }),
    field: 'store:',
    hidden: 'an invalid Store value',
  },
];
for (const malformed of rejectedDeclarations) {
  test(`opens a readable project beside a malformed project folder (${malformed.name})`, async ({ page, request, studio }) => {
    const { snapshot, configuration } = await seedManagedProject(request, []);
    const projectId = snapshot.project_id;
    const projects = join(studio.home, 'state', 'web', 'projects');
    const brokenFolder = await mkdtemp(join(projects, 'malformed-project-'));
    const brokenId = basename(brokenFolder);
    const declaration = brokenId + '.feedbax';
    await writeFile(join(brokenFolder, declaration), malformed.content, { flag: 'wx' });

    async function open(id: string) {
      const opened = page.waitForResponse((response) => response.request().method() === 'POST'
        && new URL(response.url()).pathname === `/api/projects/${encodeURIComponent(id)}/op/readProjectOpened`);
      await page.goto(`/?project=${encodeURIComponent(id)}`);
      return opened;
    }

    const heading = page.getByRole('heading', { name: configuration.project, exact: true, level: 1 });
    expect((await open(projectId)).status()).toBe(200);
    await expect(heading).toBeVisible();

    const refused = await open(brokenId);
    expect(refused.status()).toBe(422);
    const [{ detail, at }] = (await refused.json() as { refusals: [{ detail: string; at: { file: string } }] }).refusals;
    expect(at.file).toContain(declaration);
    expect(detail).toContain(malformed.field);
    if (malformed.hidden) {
      expect(detail).not.toContain(malformed.hidden);
      expect(detail).not.toContain('https://');
    }
    const alert = page.getByRole('alert');
    await expect(alert).toBeVisible();
    await expect(alert).toContainText(detail);

    expect((await open(projectId)).status()).toBe(200);
    await expect(heading).toBeVisible();
    await expect(alert.filter({ hasText: detail })).toHaveCount(0);
  });
}

test('a failed Task read retries in its slot without disturbing Runs', async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('ordinary-files', '2'));
  const routePath = '**' + projectPath + '/op/readTrialAuthoring';
  let resume!: () => void;
  const waiting = new Promise<void>((resolve) => { resume = resolve; });
  await page.route(routePath, async (route) => {
    await waiting;
    await route.fulfill({ status: 500, json: { defect: '0badc0de' } });
  }, { times: 1 });
  try {
    await page.goto('/?project=' + snapshot.project_id);
    await mapStep(page, 'train').press('Enter');
    const primary = runsPanel(page);
    const table = primary.getByRole('table', { name: studioName('runs'), exact: true });
    await expect(table).toBeVisible();
    await primary.getByRole('button', { name: studioName('splitDetails') }).click();
    await tab(page, 'task').click();
    const task = page.getByRole('tabpanel', { name: studioName('task'), exact: true });
    await expect(task.locator('[aria-busy="true"]')).toBeVisible();
    resume();
    await expect(task.getByRole('alert')).toHaveText('Task unavailable');
    await expect(table).toBeVisible();
    const retry = task.getByRole('button', { name: studioName('retry'), exact: true });
    await retry.press('Enter');
    await expect(task).toBeFocused();
    await expect(task.getByRole('alert')).toHaveCount(0);
    await expect(task.getByRole('button', { name: /^Task Document / })).toBeVisible();
    await expect(table).toBeVisible();
    const current = await request.post(projectPath + '/op/readProject', { data: {} });
    expect(current.ok()).toBe(true);
    expect(await current.json()).toMatchObject({ revision: snapshot.revision });
  } finally {
    resume();
  }
});

test('a real Model edit updates map, drawer, and Runs from the saved plan', { tag: '@jobs' }, async ({ page, request }, info) => {
  const { snapshot, projectPath, configuration } = await seedManagedProject(request, await fixture('ordinary-files', '2'));
  const host = await request.get('/api/jobs');
  expect(host.ok(), await host.text()).toBe(true);
  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'train').click();
  const card = mapCard(page, 'train');
  const drawer = page.getByRole('navigation', { name: studioName('steps') });
  const table = page.getByRole('table', { name: studioName('runs') });
  const status = page.getByRole('log', { name: studioName('status'), exact: true });
  const runButton = page.getByRole('button', { name: studioName('run'), exact: true });
  await expect(status).toBeEmpty();
  await expect(status).toHaveAttribute('aria-live', 'polite');
  await page.getByRole('button', { name: /^Activity( \d+)?$/ }).click();
  const activity = page.getByRole('region', { name: studioName('activity'), exact: true });
  const activityRow = activity.getByRole('region', { name: configuration.project, exact: true }).getByRole('listitem').filter({
    has: page.getByRole('button', { name: 'Train Train', exact: true }),
  });
  await expect(table.getByText(studioRunStatus('not_run'), { exact: true })).toBeVisible();
  await expect(runButton).toBeEnabled();
  await runsPanel(page).focus();
  await tabTo(page, runButton);
  const submissions: Promise<StudioJobSubmission>[] = [];
  page.on('response', (response) => {
    if (response.request().method() === 'POST' && new URL(response.url()).pathname === projectPath + '/train-runs') {
      submissions.push(response.json());
    }
  });
  const run = page.waitForRequest((request) => request.method() === 'POST'
    && new URL(request.url()).pathname === `${projectPath}/train-runs`);
  await page.keyboard.press('Enter');
  await expect(runButton).toBeFocused();
  // A second Run pressed while the first is submitted waits for it, then attaches to the job the first submitted.
  await page.keyboard.press('Enter');
  expect((await (await run).response())!.status()).toBe(202);
  await expect(table.getByText(studioRunStatus('succeeded'), { exact: true })).toBeVisible({ timeout: jobTimeout });
  await expect(runButton).toBeFocused();
  // However often Run is pressed, the run has one job.
  const jobsSubmitted = (await Promise.all(submissions)).flatMap(({ items }) => items.map(({ job_id }) => job_id));
  expect(new Set(jobsSubmitted).size).toBe(1);
  await expect(activityRow.getByText(studioRunStatus('succeeded'), { exact: true })).toBeVisible();
  await expect(status.getByText('Train · Train: Done', { exact: true })).toHaveCount(1);
  const messages = await status.locator(':scope > div').allTextContents();
  expect(new Set(messages).size).toBe(messages.length);
  for (const message of messages) expect(message).toMatch(/^Train · Train: /);
  await expect(table.locator('tbody [aria-live]')).toHaveCount(0);
  await expect(activityRow.locator('[aria-live]')).toHaveCount(0);
  await info.attach('train-status-announcements', { body: JSON.stringify(messages), contentType: 'application/json' });
  await activity.getByRole('button', { name: studioName('close'), exact: true }).click();

  await page.getByRole('button', { name: studioName('splitDetails'), exact: true }).click();
  const rail = page.getByRole('navigation', { name: studioName('details'), exact: true });
  await rail.getByRole('tab', { name: studioName('model'), exact: true }).click();
  await page.getByRole('tabpanel', { name: studioName('model'), exact: true })
    .getByRole('article', { name: 'Point mass', exact: true }).locator('header').click();
  const mass = page.getByRole('complementary', { name: studioName('windowInspector') }).getByRole('textbox', { name: 'Mass', exact: true });
  await expect(mass).toHaveValue(/^1(?:\.0)?$/);
  await expect(mass).toBeEditable();
  const write = page.waitForResponse((response) => {
    if (response.request().method() !== 'POST' || new URL(response.url()).pathname !== projectPath + '/op/editModel') return false;
    return response.request().postDataJSON()?.command?.operation?.op === 'set_field';
  });
  await mass.fill('2');
  await mass.press('Enter');
  const saved = await write;
  expect(saved.ok(), await saved.text()).toBe(true);
  expect((await saved.json()).result.status).toBe('applied');
  await expect(table.getByText(studioRunStatus('stale'), { exact: true })).toBeVisible();
  await expect(card.getByRole('button', { name: 'Select Train · Out of date', exact: true })).toBeVisible();
  await expect(drawer.getByRole('treeitem', { name: 'Train Out of date', exact: true })).toBeVisible();
  await page.getByRole('button', { name: studioName('commandPalette'), exact: true }).click();
  await page.getByRole('dialog', { name: studioName('commandPalette') }).getByRole('option', { name: /^Undo\b/ }).click();
  await expect(table.getByText(studioRunStatus('succeeded'), { exact: true })).toBeVisible();
  await expect(card.getByRole('button', { name: 'Select Train · Done', exact: true })).toBeVisible();
  await expect(drawer.getByRole('treeitem', { name: 'Train Done', exact: true })).toBeVisible();
});

test('outside saved-folder edits join the mounted Undo history', { tag: '@slow' }, async ({ page, request, studio }, info) => {
  const { snapshot, projectPath, configuration } = await seedManagedProject(request, await fixture('ordinary-files', '2'));
  const root = join(studio.home, 'state', 'web', 'projects', configuration.project);
  const modelPath = join(root, 'documents', 'point-mass.json');
  const stepPath = join(root, 'steps', 'train.json');
  const panel = (name: string) => page.getByRole('tabpanel', { name, exact: true });
  async function saved(method: string, suffix: string, action: () => Promise<void>) {
    const transaction = page.waitForResponse((response) => response.request().method() === method &&
      new URL(response.url()).pathname === projectPath + suffix);
    const [response] = await Promise.all([transaction, action()]);
    expect(response.ok(), await response.text()).toBe(true);
    return response;
  }
  async function edit(field: Locator, value: string, model = false) {
    await expect(field).toBeEditable();
    const response = await saved(model ? 'POST' : 'PATCH', model ? '/op/editModel' : '', () => enter(field, value));
    if (model) expect((await response.json()).result.status).toBe('applied');
    await expect(field).toHaveValue(value);
  }
  async function menu(label: string) {
    await page.getByRole('button', { name: studioName('commandPalette'), exact: true }).click();
    const palette = page.getByRole('dialog', { name: studioName('commandPalette'), exact: true });
    await expect(palette.getByRole('option', { name: new RegExp(`^${label}\\b`) })).toBeVisible();
    await page.keyboard.press('Escape');
    await expect(palette).toBeHidden();
  }
  const read = (path: string) => readFile(path, 'utf8');
  async function outside(path: string, contents: string) {
    const temporary = path + '.outside';
    await writeFile(temporary, contents);
    await rename(temporary, path);
  }
  const json = (data: unknown) => JSON.stringify(data, null, 4) + '\n';
  const model = panel('Model');
  const plant = model.getByRole('article', { name: 'Point mass', exact: true }).locator('header');
  const mass = page.getByRole('complementary', { name: studioName('windowInspector') }).getByRole('textbox', { name: 'Mass', exact: true });
  const batches = page.getByRole('complementary', { name: studioName('windowInspector') }).getByRole('textbox', { name: studioName('batches'), exact: true });
  const batchSize = page.getByRole('complementary', { name: studioName('windowInspector') }).getByRole('textbox', { name: studioName('batchSize'), exact: true });
  async function history(keys: string, view: string, suffix = '') {
    await panel(view).focus();
    const response = await saved(suffix ? 'POST' : 'PATCH', suffix, () => page.keyboard.press(keys));
    if (suffix === '/op/undoModel') expect((await response.json()).result.status).toBe('applied');
    return response.request().postDataJSON();
  }

  await page.goto('/?project=' + snapshot.project_id);
  await mapStep(page, 'train').click();
  await tab(page, 'runs').click();
  await edit(batchSize, '6');
  await edit(batches, '5');
  await tab(page, 'model').click();
  await plant.click();
  await edit(mass, '2', true);

  const beforeOutside = await read(modelPath);
  const changed = JSON.parse(beforeOutside);
  changed.payload.interior.components.plant.fields.mass = 3;
  await outside(modelPath, json(changed));
  await expect(mass).toHaveValue('3', { timeout: jobTimeout });
  await menu('Undo Outside Change');
  await history('Meta+Z', 'Model', '/op/replayProject');
  await expect(mass).toHaveValue('2');
  expect(await read(modelPath)).toBe(beforeOutside);

  await history('Meta+Z', 'Model', '/op/undoModel');
  await expect(mass).toHaveValue('1');
  await tab(page, 'runs').click();
  await history('Meta+Z', 'Runs');
  await expect(batches).toHaveValue('2');
  await history('Meta+Z', 'Runs');
  await expect(batchSize).toHaveValue('4');

  await history('Meta+Shift+Z', 'Runs');
  await expect(batchSize).toHaveValue('6');
  await history('Meta+Shift+Z', 'Runs');
  await expect(batches).toHaveValue('5');
  await tab(page, 'model').click();
  await history('Meta+Shift+Z', 'Model', '/op/undoModel');
  await plant.click();
  await expect(mass).toHaveValue('2');
  await menu('Redo Outside Change');
  await history('Meta+Shift+Z', 'Model', '/op/replayProject');
  await expect(mass).toHaveValue('3');
  expect(await read(modelPath)).toBe(json(changed));

  const step = await read(stepPath);
  const outsideStep = JSON.parse(step);
  outsideStep.base.inline.training_config.batch_size = 8;
  const outsideModel = structuredClone(changed);
  outsideModel.payload.interior.components.plant.fields.mass = 4;
  await outside(modelPath, json(outsideModel));
  await expect(mass).toHaveValue('4', { timeout: jobTimeout });
  await outside(stepPath, json(outsideStep));
  await tab(page, 'runs').click();
  await expect(batchSize).toHaveValue('8', { timeout: jobTimeout });
  const burst = await history('Meta+Z', 'Runs', '/op/replayProject');
  expect(burst.files.map(({ address }: { address: { id: string } }) => address.id).sort()).toEqual(['point-mass', 'train']);
  await expect(batchSize).toHaveValue('6');
  expect(await read(stepPath)).toBe(step);
  expect(await read(modelPath)).toBe(json(changed));
});

test('an Inspector edit typed before the field projection arrives is kept and saved', async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('ordinary-files', '2'));
  const inspector = page.getByRole('complementary', { name: studioName('windowInspector') });
  const mass = inspector.getByRole('textbox', { name: 'Mass', exact: true });
  let release!: () => void;
  const held = new Promise<void>((resolve) => { release = resolve; });
  await page.route(`**${projectPath}/op/readModelFields`, async (route) => { await held; await route.continue(); });
  await page.goto('/?project=' + snapshot.project_id);
  await mapStep(page, 'train').click();
  await tab(page, 'model').click();
  await page.getByRole('tabpanel', { name: studioName('model'), exact: true })
    .getByRole('article', { name: 'Point mass', exact: true }).locator('header').click();
  // The field is drawn from the saved document while its projection is held, and the person types into it.
  await expect(mass).toBeEditable();
  await mass.fill('2');
  release();
  await expect(inspector.locator('[aria-busy="true"]')).toHaveCount(0);
  const [saved] = await Promise.all([
    page.waitForResponse((response) => response.request().method() === 'POST' &&
      new URL(response.url()).pathname === projectPath + '/op/editModel'),
    mass.press('Enter'),
  ]);
  expect(saved.ok(), await saved.text()).toBe(true);
  await expect(mass).toHaveValue('2');
});

test('a Model field edit waits for the plan of the revision it edits', async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('ordinary-files', '2'));
  const mass = page.getByRole('complementary', { name: studioName('windowInspector') }).getByRole('textbox', { name: 'Mass', exact: true });
  const batches = page.getByRole('complementary', { name: studioName('windowInspector') }).getByRole('textbox', { name: studioName('batches'), exact: true });
  // The page records, in order, each plan that arrives and each field edit sent.
  await page.addInitScript((path) => {
    const order: string[] = [];
    (window as Window & { studioOrder?: string[] }).studioOrder = order;
    const fetched = window.fetch;
    window.fetch = async (input, init) => {
      const url = new URL(input instanceof Request ? input.url : String(input), location.href);
      const edit = init?.method === 'POST' && (url.pathname === path + '/op/editModel' ||
        url.pathname === path + '/op/readModelFields' && typeof init.body === 'string' && 'edit' in JSON.parse(init.body));
      if (edit) order.push(`edit ${url.pathname.slice(path.length)}`);
      const response = await fetched(input, init);
      if (url.pathname === path + '/plan-structure') order.push('plan');
      return response;
    };
  }, projectPath);
  await page.goto('/?project=' + snapshot.project_id);
  await mapStep(page, 'train').click();
  // The Model view is read once before the hold, so it has a projection to keep while the next one waits.
  await tab(page, 'model').click();
  await page.getByRole('tabpanel', { name: studioName('model'), exact: true })
    .getByRole('article', { name: 'Point mass', exact: true }).locator('header').click();
  await expect(mass).toBeEditable();
  await tab(page, 'runs').click();
  await expect(batches).toBeEditable();
  // The plan read after the step edit is held, so the field shows the new revision before its plan names the steps lit.
  // The field stays editable, and its edit is sent once that plan has arrived.
  let release!: () => void;
  const held = new Promise<void>((resolve) => { release = resolve; });
  await page.route((url) => isPlan(projectPath)(url.pathname), async (route) => { await held; await route.continue(); });
  const [step] = await Promise.all([
    page.waitForResponse((response) => response.request().method() === 'PATCH' && new URL(response.url()).pathname === projectPath),
    enter(batches, '5'),
  ]);
  expect(step.ok(), await step.text()).toBe(true);
  await page.evaluate(() => { (window as Window & { studioOrder?: string[] }).studioOrder!.length = 0; });
  await tab(page, 'model').click();
  await page.getByRole('tabpanel', { name: studioName('model'), exact: true })
    .getByRole('article', { name: 'Point mass', exact: true }).locator('header').click();
  // The window's map slot holds the map, and both are named for it; the map is the inner one.
  const map = page.getByRole('region', { name: studioName('pipelineMap'), exact: true }).last();
  await expect(map).toHaveAttribute('aria-busy', 'true');
  await expect(mass).toBeEditable();
  await expect(map).toHaveAttribute('data-region-pending', '');
  const saved = page.waitForResponse((response) => response.request().method() === 'POST' &&
    new URL(response.url()).pathname === projectPath + '/op/editModel');
  await enter(mass, '2');
  release();
  expect((await saved).ok(), await (await saved).text()).toBe(true);
  expect((await (await saved).json()).result.status).toBe('applied');
  await expect(mass).toHaveValue('2');
  await expect(map).not.toHaveAttribute('aria-busy', 'true');
  await expect(map).not.toHaveAttribute('data-region-pending');
  const order = await page.evaluate(() => (window as Window & { studioOrder?: string[] }).studioOrder!);
  // After the step edit, the held plan is the first to arrive, and the field's edit is sent after it.
  expect(order[0], order.join(', ')).toBe('plan');
  expect(order.findIndex((event) => event.startsWith('edit')), order.join(', ')).toBeGreaterThan(0);
});

test('the managed window shares selection and retains the folded slot without editing the folder', async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('managed-files'));
  const id = snapshot.project_id;
  await page.goto(`/?project=${encodeURIComponent(id)}`);
  await mapStep(page, 'train').click();
  const primary = page.locator('[data-slot="primary"]');
  const secondary = page.locator('[data-slot="secondary"]');
  await expect(primary.getByRole('table', { name: studioName('runs') })).toBeVisible();
  await page.getByRole('button', { name: studioName('splitDetails'), exact: true }).click();
  await tab(page, 'results').click();
  await expect(secondary.getByRole('heading', { name: studioName('results'), exact: true })).toBeVisible();

  await mapStep(page, 'successor').click();
  await expect(mapStep(page, 'successor')).toHaveAttribute('aria-pressed', 'true');
  await page.getByRole('button', { name: studioName('back'), exact: true }).click();
  await expect(mapStep(page, 'train')).toHaveAttribute('aria-pressed', 'true');
  await page.getByRole('button', { name: studioName('forward'), exact: true }).click();
  await expect(mapStep(page, 'successor')).toHaveAttribute('aria-pressed', 'true');

  const separator = page.getByRole('separator', { name: studioName('slotWidth'), exact: true });
  await separator.press('ArrowLeft');
  const width = await separator.getAttribute('aria-valuenow');
  await page.setViewportSize({ width: 620, height: 850 });
  await expect(separator).toBeVisible();
  await expect(page.getByRole('complementary', { name: studioName('detailsDrawer') })).toBeHidden();
  await page.setViewportSize({ width: 520, height: 850 });
  await expect(separator).toBeHidden();
  await expect(page.locator('.studio-window-slot__strip')).toBeVisible();
  await page.setViewportSize({ width: 1440, height: 900 });
  await expect(separator).toHaveAttribute('aria-valuenow', width!);

  await page.getByRole('button', { name: studioName('showDetails'), exact: true }).click();
  await expect(mapStep(page, 'successor')).toBeHidden();
  await expect(page.locator('.studio-window-map__compact').getByRole('button', { name: 'Select successor' })).toBeVisible();
  await expect(page.getByRole('button', { name: studioName('showDetails'), exact: true })).toHaveAttribute('aria-pressed', 'true');
  await expect(secondary.getByRole('heading', { name: studioName('results'), exact: true })).toBeVisible();
  await expect(separator).toHaveAttribute('aria-valuenow', width!);

  const reopened = await readSaved(request, projectPath);
  expect(reopened.revision).toBe(snapshot.revision);
  expect(reopened.presentation_revision).toBe(snapshot.presentation_revision);
});

test('keyboard reaches the last Runs column in a narrow split', async ({ page, request }, info) => {
  const { snapshot } = await seedManagedProject(request, await longReplicateNames());
  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'train').click();
  await page.getByRole('button', { name: studioName('splitDetails'), exact: true }).click();
  await tab(page, 'model').click();
  await page.getByRole('button', { name: studioName('showDetails'), exact: true }).click();
  await runsPanel(page).focus();
  await page.getByRole('button', { name: studioName('hideInspector'), exact: true }).click();
  await page.setViewportSize({ width: 620, height: 860 });
  await expect(page.getByRole('tabpanel', { name: studioName('model'), exact: true })).toBeVisible();
  const table = runsTable(page);
  const scroll = table.locator('..');
  const progress = table.getByRole('columnheader', { name: studioName('progress'), exact: true });
  const position = () => scroll.evaluate((element) => ({
    offset: element.scrollLeft,
    limit: element.scrollWidth - element.clientWidth,
  }));
  await expect.poll(async () => (await position()).limit).toBeGreaterThan(0);
  await expect(progress).not.toBeInViewport();
  const row = table.getByRole('button', { name: /FirstReplicate/ });
  await row.focus();
  const rowCells = row.locator('xpath=ancestor::tr').getByRole('cell');
  for (let column = 0; column < await rowCells.count(); column++) {
    await page.keyboard.press('ArrowRight');
    await expect(rowCells.nth(column)).toBeFocused();
  }
  await expect.poll(async () => {
    const { limit, offset } = await position();
    return limit - offset;
  }).toBeLessThanOrEqual(1);
  await expect(progress).toBeInViewport({ ratio: 0.9 });
  await expect(rowCells.last()).toBeFocused();
  await expect(page.locator('.studio-window-slot__strip')).toHaveCount(0);
  await captureStudioWindow(page, info, 'narrow-runs-overflow');
});

test('mounted Scene owns its drawer and inspector and Problems matches the saved Plan', { tag: '@slow' }, async ({ page, request }, info) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await sceneModels());
  const host = await request.get('/api/jobs');
  expect(host.ok(), await host.text()).toBe(true);
  // The first plan of these multibody models compiles their MuJoCo and JAX kinematics in the
  // backend (about 5-8 s cold, 0.5 s warm), so this read waits on that real cost.
  const { window_map } = await trainPlan(request, projectPath, snapshot.revision);
  const problems = window_map!.problems;
  const brokenProblems = problems.filter(({ at }) => at?.step === 'broken');
  expect(brokenProblems.length, JSON.stringify(window_map!.steps)).toBeGreaterThan(0);
  expect(window_map!.steps.find(({ step_id }) => step_id === 'broken')?.status_counts).toEqual({ cannot_run: 1 });
  expect(window_map!.rows.filter(({ key }) => key.step === 'rowless')).toHaveLength(0);
  const answered = (trial: string) => page.waitForResponse((response) => {
    if (new URL(response.url()).pathname !== `${projectPath}/op/readSceneGeometry`) return false;
    const { draw } = response.request().postDataJSON() as StudioSceneGeometryRequest;
    return draw.kind === 'planned' && draw.trial === trial;
  });
  const nominal = answered('nominal');
  await page.goto(`/?project=${snapshot.project_id}`);
  await mapStep(page, 'train').click();
  await page.getByRole('button', { name: studioName('splitDetails'), exact: true }).click();
  const scene = page.locator('[data-slot="secondary"]').getByRole('tabpanel', { name: studioName('scene'), exact: true });
  const upper = scene.getByRole('button', { name: 'Select upper', exact: true });
  await expect(upper).toBeVisible();
  const drawer = page.getByRole('complementary', { name: studioName('detailsDrawer') });
  await drawer.getByRole('tree', { name: studioName('outline') }).getByRole('treeitem', { name: 'upper', exact: true }).click();
  await expect(upper).toHaveAttribute('aria-pressed', 'true');
  await expect(page.getByRole('complementary', { name: studioName('windowInspector') })).toContainText('upper.proximal');
  await scanStudio(page, info, 'train-scene-geometry');
  const primary = page.locator('[data-slot="primary"] > section');
  await primary.focus();
  await tab(page, 'model').click();
  await scene.focus();
  await page.getByRole('button', { name: studioName('showDetails'), exact: true }).click();
  await scene.focus();
  const model = primary.locator('.react-flow');
  await expect(model.getByRole('article', { name: 'Mechanics', exact: true })).toBeVisible();
  const zoom = () => model.locator('.react-flow__viewport').evaluate((viewport) =>
    new DOMMatrix(getComputedStyle(viewport).transform).a);
  const initialZoom = await zoom();
  const drawing = scene.getByRole('group', { name: studioName('scene'), exact: true });
  await expect.poll(() => drawing.evaluate((svg: SVGSVGElement) =>
    Math.abs(svg.viewBox.baseVal.width - svg.clientWidth) + Math.abs(svg.viewBox.baseVal.height - svg.clientHeight),
  )).toBeLessThanOrEqual(2);
  await expect(primary.getByRole('heading', { name: studioName('model'), exact: true })).toBeVisible();
  const headerHeight = await page.evaluate(() => getComputedStyle(document.documentElement).getPropertyValue('--panel-header-height').trim());
  await expect(primary.locator('.studio-window-slot__header')).toHaveCSS('height', headerHeight);
  await expect(scene.locator('.studio-window-slot__header')).toHaveCSS('height', headerHeight);
  await captureStudioWindow(page, info, '02-model-scene');
  await page.setViewportSize({ width: 1240, height: 820 });
  await expect.poll(zoom).toBeCloseTo(initialZoom);
  await page.setViewportSize({ width: 1440, height: 900 });
  await expect.poll(zoom).toBeCloseTo(initialZoom);

  const sceneScale = () => upper.evaluate((limb: SVGGraphicsElement) => limb.getBBox().width);
  const initialScale = await sceneScale();
  await scene.getByRole('button', { name: studioName('zoomIn'), exact: true }).click();
  await expect.poll(sceneScale).toBeGreaterThan(initialScale);
  const deliberateScale = await sceneScale();
  await primary.focus();
  await model.hover();
  await page.mouse.wheel(0, 180);
  await expect.poll(zoom).toBeLessThan(initialZoom);
  const deliberateZoom = await zoom();
  const modelWidth = await model.evaluate(({ clientWidth }) => clientWidth);
  await page.setViewportSize({ width: 1160, height: 820 });
  await expect.poll(() => model.evaluate(({ clientWidth }) => clientWidth)).toBeLessThan(modelWidth);
  expect(await zoom()).toBeCloseTo(deliberateZoom);
  expect(await sceneScale()).toBeCloseTo(deliberateScale);
  await scene.getByRole('button', { name: studioName('fitView'), exact: true }).click();
  await expect.poll(sceneScale).toBeLessThan(deliberateScale);
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.getByRole('button', { name: studioName('showBoth'), exact: true }).click();
  await primary.focus();
  await page.keyboard.press('ControlOrMeta+3');
  await expect(primary.getByRole('heading', { name: studioName('task'), exact: true })).toBeVisible();
  await expect(primary.getByRole('button', { name: /^Task Document / })).toBeVisible();
  await expect(page.getByRole('complementary', { name: studioName('windowInspector') }).getByText('upper.proximal')).toHaveCount(0);

  // Catches a target or its samples drawn over a Model the trial does not pose. The Drawn value shows that the picked
  // trial is read. Showing a sample reads them all, so back at nominal they could be drawn at once.
  const drawnTarget = primary.getByRole('table', { name: studioName('variables'), exact: true })
    .getByRole('cell', { name: '[0.3, 0.2]', exact: true });
  const onlyModel = async () => {
    await expect(drawnTarget).toHaveCount(1);
    await expect(upper).toBeVisible();
    await expect(drawing.getByRole('button', { name: 'Select target', exact: true })).toHaveCount(0);
  };
  const pickTrial = async (trial: string) => {
    await trialPicker(page).click();
    await page.getByRole('radio', { name: trial, exact: true }).click();
    await expect(trialPicker(page)).toHaveText(trial);
  };
  expect((await nominal).ok()).toBe(true);
  await onlyModel();
  const sample = answered('trial:0');
  await pickTrial('sample 1 of 4');
  expect((await sample).ok()).toBe(true);
  await onlyModel();
  await pickTrial('nominal');
  await onlyModel();

  // Catches a Model drawn at rest for a trial that cannot pose it, with nothing on its row saying why.
  const mechanics = drawer.getByRole('tree', { name: studioName('outline') }).getByRole('treeitem', { name: /^Mechanics/ });
  const [problem] = problems.filter(({ at }) => at?.step === 'train');
  await scene.focus();
  await expect(mechanics.getByRole('img', { name: studioProblemDetail(problem), exact: true })).toBeVisible();
  await expect(page.getByRole('complementary', { name: studioName('windowInspector') })).toContainText('upper.proximal');
  await mapStep(page, 'single').click();
  await expect(scene.locator('header')).toContainText('Single');
  await expect(scene.getByRole('button', { name: 'Select forearm', exact: true })).toBeHidden();
  await expect(page.getByRole('complementary', { name: studioName('windowInspector') }).getByText('upper.proximal')).toHaveCount(0);
  await page.getByRole('button', { name: studioName('back'), exact: true }).click();
  await expect(upper).toBeVisible();

  await page.getByRole('button', { name: studioName('showBoth'), exact: true }).click();
  const problemButton = page.getByRole('button', { name: /^Problems \d+$/ });
  await expect(problemButton).toHaveAccessibleName(`Problems ${problems.length}`);
  await problemButton.click();
  const list = page.getByRole('dialog', { name: studioName('problems') });
  await expect(list.getByRole('listitem')).toHaveCount(problems.length);
  const close = list.getByRole('button', { name: studioName('close'), exact: true });
  await expect(close).toBeFocused();
  async function anchored() {
    const entry = (await problemButton.boundingBox())!;
    const panel = (await list.boundingBox())!;
    expect(Math.abs(panel.x + panel.width - entry.x - entry.width)).toBeLessThan(2);
    expect(panel.y + panel.height).toBeLessThan(entry.y);
    expect(panel.x).toBeGreaterThanOrEqual(0);
  }
  await anchored();
  await close.press('Escape');
  await expect(problemButton).toBeFocused();

  const broken = mapCard(page, 'broken');
  const scoped = broken.getByRole('button', { name: "1 Can't run", exact: true });
  await scoped.press('Enter');
  await expect(list.getByRole('listitem')).toHaveCount(brokenProblems.length);
  await anchored();
  await close.press('Escape');
  await expect(scoped).toBeFocused();
  await scoped.press('Enter');
  const missingTraining = 'Training · Field required';
  await list.getByRole('button', { name: missingTraining, exact: true }).press('Enter');
  await expect(list).toBeHidden();
  const inspector = windowInspector(page);
  await expect(tab(page, 'runs')).toHaveAttribute('aria-selected', 'true');
  await expect(inspector.getByText(missingTraining, { exact: true })).toBeVisible();
  await expect(inspector.locator(':focus')).toHaveCount(1);
  // Selecting moves no card, so the selected run is read in Runs; the card says only that runs of it are selected.
  await expect(broken).toHaveAttribute('data-map-selection', 'rows');
  await expect(page.getByRole('table', { name: studioName('runs'), exact: true }).getByRole('row', { selected: true })).toHaveText(/Broken/);

  const rowless = mapCard(page, 'rowless');
  await rowless.getByRole('button', { name: studioRunStatus('cannot_run'), exact: true }).click();
  await expect(list.getByRole('listitem')).toHaveCount(1);
  await list.getByRole('listitem').getByRole('button').click();
  await expect(mapStep(page, 'rowless')).toHaveAttribute('aria-pressed', 'true');

  await problemButton.click();
  // The group heading names the document; the row names the field the problem is about.
  await list.locator('section').filter({ has: page.getByRole('heading', { name: 'Empty Model', exact: true }) })
    .getByRole('button', { name: /^Components · Model has no components\./ }).click();
  const emptyReason = page.getByText('Components · Model has no components.', { exact: true });
  const empty = page.getByRole('tabpanel', { name: studioName('model'), exact: true }).filter({ has: emptyReason });
  await expect(empty.locator(':scope > header')).toContainText('Empty Model');
  await expect(emptyReason).toBeFocused();
  await expect(mapCard(page, 'empty')).toHaveAttribute('data-map-selection', 'rows');

  await page.setViewportSize({ width: 520, height: 860 });
  await problemButton.click();
  await expect(list.getByRole('listitem')).toHaveCount(problems.length);
  await anchored();
});

test('a run whose own exception is refused dims its definition views with the problem', async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await refusedException());
  const reads: string[] = [];
  page.on('request', (sent) => {
    if (new URL(sent.url()).pathname === projectPath + '/op/readTrialAuthoring') reads.push(sent.postDataJSON().run.row);
  });
  await page.goto('/?project=' + snapshot.project_id);
  const card = page.locator('[data-map-step="train"]');
  await mapStep(page, 'train').click();
  await chooseSweepValue(card, 'Learning Rate', '0.001');
  for (const view of ['task', 'objective', 'training'] as const) {
    const disabled = tab(page, view);
    await expect(disabled).toHaveAttribute('aria-disabled', 'true');
    await disabled.hover();
    await expect(page.getByRole('tooltip')).toContainText("'0' is addressed by its id");
  }
  await expect(page.getByRole('button', { name: studioName('retry'), exact: true })).toHaveCount(0);
  expect(reads).not.toContain('rate=rate-0');

  await chooseSweepValue(card, 'Learning Rate', '0.01');
  for (const name of ['Model', 'Objective']) {
    await expect(page.getByRole('tab', { name, exact: true })).not.toHaveAttribute('aria-disabled', 'true');
  }
  const task = tab(page, 'task');
  await expect(task).not.toHaveAttribute('aria-disabled', 'true');
  await task.click();
  await expect(page.getByRole('tabpanel', { name: studioName('task'), exact: true })).toBeVisible();
  await expect(page.getByRole('button', { name: studioName('retry'), exact: true })).toHaveCount(0);
});

test('a view with nothing to show is dimmed in the rail, and an open one gives way to the default view', async ({ page, request }) => {
  const { snapshot } = await seedManagedProject(request, await planarAndFlat());
  await page.goto(`/?project=${snapshot.project_id}`);
  const sceneTab = tab(page, 'scene');
  const runsTab = tab(page, 'runs');
  const scene = page.getByRole('tabpanel', { name: studioName('scene'), exact: true });
  const runs = runsPanel(page);

  await mapStep(page, 'flat').click();
  await expect(runs).toBeVisible();
  await expect(sceneTab).toHaveAttribute('aria-disabled', 'true');
  await sceneTab.hover();
  await expect(page.getByRole('tooltip').locator('.app-hover-tip__name')).toHaveText('Scene · Model has no planar geometry');
  await sceneTab.click({ force: true });
  await expect(runsTab).toHaveAttribute('aria-selected', 'true');
  await expect(scene).toHaveCount(0);

  await mapStep(page, 'planar').click();
  await expect(sceneTab).not.toHaveAttribute('aria-disabled', 'true');
  // The first plan of a multibody model compiles its kinematics in the backend, which this read waits on.
  await sceneTab.click({ timeout: jobTimeout });
  await expect(scene).toBeVisible();
  await mapStep(page, 'flat').click();
  await expect(runs).toBeVisible();
  await expect(scene).toHaveCount(0);
  await expect(page.getByText('Unavailable', { exact: true })).toHaveCount(0);
  await mapStep(page, 'planar').click();
  await expect(scene).toBeVisible();
});
