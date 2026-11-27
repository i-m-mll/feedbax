import { expect, test, jobTimeout } from './fixtures/studio';
import { type Locator } from '@playwright/test';
import { mkdtemp, readFile, rename, writeFile } from 'node:fs/promises';
import { basename, join } from 'node:path';
import { blankStoredTask, objectiveDocumentSchemaId, taskDocumentSchemaId, type StudioJobSubmission, type StudioProjectSnapshot, type StudioSavedTrainRuns } from '../../src/generated/studioContracts';
import {
  captureStudioWindow, chooseSweepValue, enter, fixture, mapStep, runProjectFixture, seedManagedProject, mapCard } from './fixtures/canonicalTrain';
import { scanStudio } from './fixtures/studioAccessibility';
import { tabTo } from './fixtures/studioKeyboard';

test.use({ viewport: { width: 1440, height: 900 } });

test('opens a readable project beside a malformed project folder', async ({ page, request, studio }, info) => {
  const { snapshot, configuration } = await seedManagedProject(request, []);
  const projectId = snapshot.project_id;
  const projects = join(studio.home, 'state', 'web', 'projects');
  const brokenFolder = await mkdtemp(join(projects, 'malformed-project-'));
  const brokenId = basename(brokenFolder);
  const declaration = brokenId + '.feedbax';
  await writeFile(join(brokenFolder, declaration), '{', { flag: 'wx' });

  async function open(id: string) {
    const opened = page.waitForResponse((response) => response.request().method() === 'GET'
      && new URL(response.url()).pathname === `/api/projects/${encodeURIComponent(id)}/open`);
    await page.goto(`/?project=${encodeURIComponent(id)}`);
    return opened;
  }

  const heading = page.getByRole('heading', { name: configuration.project, exact: true, level: 1 });
  expect((await open(projectId)).status()).toBe(200);
  await expect(heading).toBeVisible();

  const refused = await open(brokenId);
  expect(refused.status()).toBe(422);
  const { detail } = await refused.json() as { detail: string };
  expect(detail).toContain(declaration);
  expect(detail).toContain('Expecting property name enclosed in double quotes');
  const alert = page.getByRole('alert');
  await expect(alert).toBeVisible();
  await expect(alert).toHaveText(detail);

  expect((await open(projectId)).status()).toBe(200);
  await expect(heading).toBeVisible();
  await expect(alert.filter({ hasText: detail })).toHaveCount(0);
});

test('a failed Task read retries in its slot without disturbing Runs', async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('ordinary-files', '2'));
  const routePath = '**' + projectPath + '/authoring/trials';
  let resume!: () => void;
  const waiting = new Promise<void>((resolve) => { resume = resolve; });
  await page.route(routePath, async (route) => {
    await waiting;
    await route.fulfill({ status: 500, json: { detail: 'private Task implementation detail' } });
  }, { times: 1 });
  try {
    await page.goto('/?project=' + snapshot.project_id);
    await mapStep(page, 'train').press('Enter');
    const primary = page.getByRole('tabpanel', { name: 'Runs', exact: true });
    const table = primary.getByRole('table', { name: 'Runs', exact: true });
    await expect(table).toBeVisible();
    await primary.getByRole('button', { name: 'Split Details' }).click();
    await page.getByRole('tab', { name: 'Task', exact: true }).click();
    const task = page.getByRole('tabpanel', { name: 'Task', exact: true });
    await expect(task.locator('[aria-busy="true"]')).toBeVisible();
    resume();
    await expect(task.getByRole('alert')).toHaveText('Task unavailable');
    await expect(table).toBeVisible();
    const retry = task.getByRole('button', { name: 'Retry', exact: true });
    await retry.press('Enter');
    await expect(task).toBeFocused();
    await expect(task.getByRole('alert')).toHaveCount(0);
    await expect(task.getByRole('button', { name: /^Task Document / })).toBeVisible();
    await expect(table).toBeVisible();
    const current = await request.get(projectPath);
    expect(current.ok()).toBe(true);
    expect(await current.json()).toMatchObject({ revision: snapshot.revision });
  } finally {
    resume();
  }
});

test('a failed Train run draws the Host\'s reason in its row', async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('ordinary-files', '2'));
  const message = 'Loss became NaN at update 3.';
  // The plan read reports the Train's runs failed with the Host's message, as a crashed attempt projects them.
  await page.route((url) => url.pathname === projectPath + '/train-runs', async (route) => {
    if (route.request().method() !== 'GET') return route.continue();
    const plan = await (await route.fetch()).json() as StudioSavedTrainRuns;
    const failed = { status: 'failed' as const, reason: message };
    plan.rows = plan.rows.map((row) => ({ ...row, ...failed }));
    for (const row of plan.window_map?.rows ?? []) if (row.key.step === 'train') Object.assign(row, failed);
    await route.fulfill({ json: plan });
  });
  await page.goto('/?project=' + snapshot.project_id);
  await mapStep(page, 'train').press('Enter');
  const rows = page.getByRole('tabpanel', { name: 'Runs', exact: true }).getByRole('table', { name: 'Runs', exact: true })
    .getByRole('row').filter({ hasText: 'Failed' });
  await expect(rows.first()).toBeVisible();
  for (const row of await rows.all()) await expect(row).toContainText(message);
  // The Service's plan change events read the plan again; a read still in the route when the test ends is dropped.
  await page.unrouteAll({ behavior: 'ignoreErrors' });
});

// Catches: a Run click that changes nothing in view while it is submitted, and a disabled Run that gives no reason.
test('Run is acknowledged while it is submitted, and a disabled Run says why', async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('ordinary-files', '2'));
  let release!: () => void;
  const released = new Promise<void>((resolve) => { release = resolve; });
  let refuse = false;
  const reason = 'The fixture holds this run.';
  await page.route((url) => url.pathname === projectPath + '/train-runs', async (route) => {
    if (route.request().method() === 'POST') {
      await released;
      return route.fulfill({ status: 202, json: {
        id: 'held', token: 'held', project_id: snapshot.project_id, items: [],
      } satisfies StudioJobSubmission });
    }
    if (!refuse) return route.continue();
    const plan = await (await route.fetch()).json() as StudioSavedTrainRuns;
    const held = { status: 'cannot_run' as const, reason };
    plan.rows = plan.rows.map((row) => ({ ...row, ...held }));
    for (const row of plan.window_map?.rows ?? []) if (row.key.step === 'train') Object.assign(row, held);
    await route.fulfill({ json: plan });
  });
  await page.goto('/?project=' + snapshot.project_id);
  await mapStep(page, 'train').press('Enter');
  const run = page.getByRole('tabpanel', { name: 'Runs', exact: true }).getByRole('button', { name: 'Run', exact: true }).first();
  await expect(run).toBeEnabled();
  await run.click();
  await expect(run).toHaveAttribute('aria-busy', 'true');
  refuse = true;
  release();
  await expect(run).not.toHaveAttribute('aria-busy');
  await expect(run).toBeDisabled();
  await expect(run).toHaveAccessibleDescription(new RegExp(reason));
  await page.unrouteAll({ behavior: 'ignoreErrors' });
});

test('a real Model edit updates map, drawer, and Runs from the saved plan', { tag: '@round' }, async ({ page, request }, info) => {
  const { snapshot, projectPath, configuration } = await seedManagedProject(request, await fixture('ordinary-files', '2'));
  const host = await request.get('/api/jobs');
  expect(host.ok(), await host.text()).toBe(true);
  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'train').click();
  const card = mapCard(page, 'train');
  const drawer = page.getByRole('navigation', { name: 'Steps' });
  const table = page.getByRole('table', { name: 'Runs' });
  const status = page.getByRole('log', { name: 'Status', exact: true });
  const runButton = page.getByRole('button', { name: 'Run', exact: true });
  await expect(status).toBeEmpty();
  await expect(status).toHaveAttribute('aria-live', 'polite');
  await page.getByRole('button', { name: /^Activity( \d+)?$/ }).click();
  const activity = page.getByRole('region', { name: 'Activity', exact: true });
  const activityRow = activity.getByRole('region', { name: configuration.project, exact: true }).getByRole('listitem').filter({
    has: page.getByRole('button', { name: 'Train Train', exact: true }),
  });
  await expect(table.getByText('Not run', { exact: true })).toBeVisible();
  await expect(runButton).toBeEnabled();
  const runsPanel = page.getByRole('tabpanel', { name: 'Runs', exact: true });
  await runsPanel.focus();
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
  await expect(table.getByText('Done', { exact: true })).toBeVisible({ timeout: jobTimeout });
  await expect(runButton).toBeFocused();
  // However often Run is pressed, the run has one job.
  const jobsSubmitted = (await Promise.all(submissions)).flatMap(({ items }) => items.map(({ job_id }) => job_id));
  expect(new Set(jobsSubmitted).size).toBe(1);
  await expect(activityRow.getByText('Done', { exact: true })).toBeVisible();
  await expect(status.getByText('Train · Train: Done', { exact: true })).toHaveCount(1);
  const messages = await status.locator(':scope > div').allTextContents();
  expect(new Set(messages).size).toBe(messages.length);
  for (const message of messages) expect(message).toMatch(/^Train · Train: /);
  await expect(table.locator('tbody [aria-live]')).toHaveCount(0);
  await expect(activityRow.locator('[aria-live]')).toHaveCount(0);
  await info.attach('train-status-announcements', { body: JSON.stringify(messages), contentType: 'application/json' });
  await activity.getByRole('button', { name: 'Close', exact: true }).click();

  await page.getByRole('button', { name: 'Split Details', exact: true }).click();
  const rail = page.getByRole('navigation', { name: 'Details', exact: true });
  await rail.getByRole('tab', { name: 'Model', exact: true }).click();
  await page.getByRole('tabpanel', { name: 'Model', exact: true })
    .getByRole('article', { name: 'Point mass', exact: true }).locator('header').click();
  const mass = page.getByRole('complementary', { name: 'Inspector' }).getByRole('textbox', { name: 'Mass', exact: true });
  await expect(mass).toHaveValue(/^1(?:\.0)?$/);
  await expect(mass).toBeEditable();
  const write = page.waitForResponse((response) => {
    if (response.request().method() !== 'POST' || new URL(response.url()).pathname !== projectPath + '/model/edit') return false;
    return response.request().postDataJSON()?.command?.operation?.op === 'set_field';
  });
  await mass.fill('2');
  await mass.press('Enter');
  const saved = await write;
  expect(saved.ok(), await saved.text()).toBe(true);
  expect((await saved.json()).result.status).toBe('applied');
  await expect(table.getByText('Out of date', { exact: true })).toBeVisible();
  await expect(card.getByRole('button', { name: 'Select Train · Out of date', exact: true })).toBeVisible();
  await expect(drawer.getByRole('treeitem', { name: 'Train Out of date', exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Command Palette', exact: true }).click();
  await page.getByRole('dialog', { name: 'Command Palette' }).getByRole('option', { name: /^Undo\b/ }).click();
  await expect(table.getByText('Done', { exact: true })).toBeVisible();
  await expect(card.getByRole('button', { name: 'Select Train · Done', exact: true })).toBeVisible();
  await expect(drawer.getByRole('treeitem', { name: 'Train Done', exact: true })).toBeVisible();
});

test('outside saved-folder edits join the mounted Undo history', { tag: '@slow' }, async ({ page, request, studio }, info) => {
  const { snapshot, projectPath, configuration } = await seedManagedProject(request, await fixture('ordinary-files', '2'));
  const root = join(studio.home, 'state', 'web', 'projects', configuration.project);
  const modelPath = join(root, 'documents', 'point-mass.json');
  const stepPath = join(root, 'steps', 'train.json');
  const panel = (name: string) => page.getByRole('tabpanel', { name, exact: true });
  const tab = (name: string) => page.getByRole('tab', { name, exact: true });
  async function saved(method: string, suffix: string, action: () => Promise<void>) {
    const transaction = page.waitForResponse((response) => response.request().method() === method &&
      new URL(response.url()).pathname === projectPath + suffix);
    const [response] = await Promise.all([transaction, action()]);
    expect(response.ok(), await response.text()).toBe(true);
    return response;
  }
  async function edit(field: Locator, value: string, model = false) {
    await expect(field).toBeEditable();
    const response = await saved(model ? 'POST' : 'PATCH', model ? '/model/edit' : '', () => enter(field, value));
    if (model) expect((await response.json()).result.status).toBe('applied');
    await expect(field).toHaveValue(value);
  }
  async function menu(label: string) {
    await page.getByRole('button', { name: 'Command Palette', exact: true }).click();
    const palette = page.getByRole('dialog', { name: 'Command Palette', exact: true });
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
  const mass = page.getByRole('complementary', { name: 'Inspector' }).getByRole('textbox', { name: 'Mass', exact: true });
  const batches = page.getByRole('complementary', { name: 'Inspector' }).getByRole('textbox', { name: 'Batches', exact: true });
  const batchSize = page.getByRole('complementary', { name: 'Inspector' }).getByRole('textbox', { name: 'Batch Size', exact: true });
  async function history(keys: string, view: string, suffix = '') {
    await panel(view).focus();
    const response = await saved(suffix ? 'POST' : 'PATCH', suffix, () => page.keyboard.press(keys));
    if (suffix === '/model/undo') expect((await response.json()).result.status).toBe('applied');
    return response.request().postDataJSON();
  }

  await page.goto('/?project=' + snapshot.project_id);
  await mapStep(page, 'train').click();
  await tab('Runs').click();
  await edit(batchSize, '6');
  await edit(batches, '5');
  await tab('Model').click();
  await plant.click();
  await edit(mass, '2', true);

  const beforeOutside = await read(modelPath);
  const changed = JSON.parse(beforeOutside);
  changed.payload.interior.components.plant.fields.mass = 3;
  await outside(modelPath, json(changed));
  await expect(mass).toHaveValue('3', { timeout: jobTimeout });
  await menu('Undo Outside Change');
  await history('Meta+Z', 'Model', '/history/replay');
  await expect(mass).toHaveValue('2');
  expect(await read(modelPath)).toBe(beforeOutside);

  await history('Meta+Z', 'Model', '/model/undo');
  await expect(mass).toHaveValue('1');
  await tab('Runs').click();
  await history('Meta+Z', 'Runs');
  await expect(batches).toHaveValue('2');
  await history('Meta+Z', 'Runs');
  await expect(batchSize).toHaveValue('4');

  await history('Meta+Shift+Z', 'Runs');
  await expect(batchSize).toHaveValue('6');
  await history('Meta+Shift+Z', 'Runs');
  await expect(batches).toHaveValue('5');
  await tab('Model').click();
  await history('Meta+Shift+Z', 'Model', '/model/undo');
  await plant.click();
  await expect(mass).toHaveValue('2');
  await menu('Redo Outside Change');
  await history('Meta+Shift+Z', 'Model', '/history/replay');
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
  await tab('Runs').click();
  await expect(batchSize).toHaveValue('8', { timeout: jobTimeout });
  const burst = await history('Meta+Z', 'Runs', '/history/replay');
  expect(burst.files.map(({ address }: { address: { id: string } }) => address.id).sort()).toEqual(['point-mass', 'train']);
  await expect(batchSize).toHaveValue('6');
  expect(await read(stepPath)).toBe(step);
  expect(await read(modelPath)).toBe(json(changed));
});

test('an Inspector edit typed before the field projection arrives is kept and saved', async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('ordinary-files', '2'));
  const inspector = page.getByRole('complementary', { name: 'Inspector' });
  const mass = inspector.getByRole('textbox', { name: 'Mass', exact: true });
  let release!: () => void;
  const held = new Promise<void>((resolve) => { release = resolve; });
  await page.route(`**${projectPath}/model/fields`, async (route) => { await held; await route.continue(); });
  await page.goto('/?project=' + snapshot.project_id);
  await mapStep(page, 'train').click();
  await page.getByRole('tab', { name: 'Model', exact: true }).click();
  await page.getByRole('tabpanel', { name: 'Model', exact: true })
    .getByRole('article', { name: 'Point mass', exact: true }).locator('header').click();
  // The field is drawn from the saved document while its projection is held, and the person types into it.
  await expect(mass).toBeEditable();
  await mass.fill('2');
  release();
  await expect(inspector.locator('[aria-busy="true"]')).toHaveCount(0);
  const [saved] = await Promise.all([
    page.waitForResponse((response) => response.request().method() === 'POST' &&
      new URL(response.url()).pathname === projectPath + '/model/edit'),
    mass.press('Enter'),
  ]);
  expect(saved.ok(), await saved.text()).toBe(true);
  await expect(mass).toHaveValue('2');
});

test('a Model field edit waits for the plan of the revision it edits', async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('ordinary-files', '2'));
  const mass = page.getByRole('complementary', { name: 'Inspector' }).getByRole('textbox', { name: 'Mass', exact: true });
  const batches = page.getByRole('complementary', { name: 'Inspector' }).getByRole('textbox', { name: 'Batches', exact: true });
  // The page records, in order, each plan that arrives and each field edit sent.
  await page.addInitScript((path) => {
    const order: string[] = [];
    (window as Window & { studioOrder?: string[] }).studioOrder = order;
    const fetched = window.fetch;
    window.fetch = async (input, init) => {
      const url = new URL(input instanceof Request ? input.url : String(input), location.href);
      const edit = init?.method === 'POST' && (url.pathname === path + '/model/edit' ||
        url.pathname === path + '/model/fields' && typeof init.body === 'string' && 'edit' in JSON.parse(init.body));
      if (edit) order.push(`edit ${url.pathname.slice(path.length)}`);
      const response = await fetched(input, init);
      if (url.pathname === path + '/train-runs') order.push('plan');
      return response;
    };
  }, projectPath);
  await page.goto('/?project=' + snapshot.project_id);
  await mapStep(page, 'train').click();
  await page.getByRole('tab', { name: 'Runs', exact: true }).click();
  await expect(batches).toBeEditable();
  // The plan read after the step edit is held, so the field shows the new revision before its plan names the steps lit.
  // The field stays editable, and its edit is sent once that plan has arrived.
  let release!: () => void;
  const held = new Promise<void>((resolve) => { release = resolve; });
  await page.route((url) => url.pathname === projectPath + '/train-runs', async (route) => { await held; await route.continue(); });
  const [step] = await Promise.all([
    page.waitForResponse((response) => response.request().method() === 'PATCH' && new URL(response.url()).pathname === projectPath),
    enter(batches, '5'),
  ]);
  expect(step.ok(), await step.text()).toBe(true);
  await page.evaluate(() => { (window as Window & { studioOrder?: string[] }).studioOrder!.length = 0; });
  await page.getByRole('tab', { name: 'Model', exact: true }).click();
  await page.getByRole('tabpanel', { name: 'Model', exact: true })
    .getByRole('article', { name: 'Point mass', exact: true }).locator('header').click();
  // The window's map slot holds the map, and both are named for it; the map is the inner one.
  const map = page.getByRole('region', { name: 'Pipeline Map', exact: true }).last();
  await expect(map).toHaveAttribute('aria-busy', 'true');
  await expect(mass).toBeEditable();
  await expect(map).toHaveAttribute('data-region-pending', '');
  const saved = page.waitForResponse((response) => response.request().method() === 'POST' &&
    new URL(response.url()).pathname === projectPath + '/model/edit');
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
  await expect(primary.getByRole('table', { name: 'Runs' })).toBeVisible();
  await page.getByRole('button', { name: 'Split Details', exact: true }).click();
  await page.getByRole('tab', { name: 'Results', exact: true }).click();
  await expect(secondary.getByRole('heading', { name: 'Results', exact: true })).toBeVisible();

  await mapStep(page, 'successor').click();
  await expect(mapStep(page, 'successor')).toHaveAttribute('aria-pressed', 'true');
  await page.getByRole('button', { name: 'Back', exact: true }).click();
  await expect(mapStep(page, 'train')).toHaveAttribute('aria-pressed', 'true');
  await page.getByRole('button', { name: 'Forward', exact: true }).click();
  await expect(mapStep(page, 'successor')).toHaveAttribute('aria-pressed', 'true');

  const separator = page.getByRole('separator', { name: 'Slot Width', exact: true });
  await separator.press('ArrowLeft');
  const width = await separator.getAttribute('aria-valuenow');
  await page.setViewportSize({ width: 620, height: 850 });
  await expect(separator).toBeVisible();
  await expect(page.getByRole('complementary', { name: 'Details Drawer' })).toBeHidden();
  await page.setViewportSize({ width: 520, height: 850 });
  await expect(separator).toBeHidden();
  await expect(page.locator('.studio-window-slot__strip')).toBeVisible();
  await page.setViewportSize({ width: 1440, height: 900 });
  await expect(separator).toHaveAttribute('aria-valuenow', width!);

  await page.getByRole('button', { name: 'Show Details', exact: true }).click();
  await expect(mapStep(page, 'successor')).toBeHidden();
  await expect(page.locator('.studio-window-map__compact').getByRole('button', { name: 'Select successor' })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Show Details', exact: true })).toHaveAttribute('aria-pressed', 'true');
  await expect(secondary.getByRole('heading', { name: 'Results', exact: true })).toBeVisible();
  await expect(separator).toHaveAttribute('aria-valuenow', width!);

  const latest = await request.get(projectPath);
  expect(latest.ok()).toBe(true);
  const reopened = await latest.json() as StudioProjectSnapshot;
  expect(reopened.revision).toBe(snapshot.revision);
  expect(reopened.presentation_revision).toBe(snapshot.presentation_revision);
});

test('keyboard reaches the last Runs column in a narrow split', async ({ page, request }, info) => {
  const files = await fixture('ordinary-files', '2');
  files.at(-1).step.sweep = { axes: { seed: { values: {
    a: { label: 'DeterministicLongNameForFirstReplicate', patches: { 'seed': { op: 'add', value: 7 } } },
    b: { label: 'DeterministicLongNameForSecondReplicate', patches: { 'seed': { op: 'add', value: 9 } } },
  } } } };
  const { snapshot } = await seedManagedProject(request, files);
  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'train').click();
  await page.getByRole('button', { name: 'Split Details', exact: true }).click();
  await page.getByRole('tablist', { name: 'Details' }).getByRole('tab', { name: 'Model', exact: true }).click();
  await page.getByRole('button', { name: 'Show Details', exact: true }).click();
  await page.getByRole('tabpanel', { name: 'Runs', exact: true }).focus();
  await page.getByRole('button', { name: 'Hide Inspector', exact: true }).click();
  await page.setViewportSize({ width: 620, height: 860 });
  await expect(page.getByRole('tabpanel', { name: 'Model', exact: true })).toBeVisible();
  const table = page.getByRole('table', { name: 'Runs', exact: true });
  const scroll = table.locator('..');
  const progress = table.getByRole('columnheader', { name: 'Progress', exact: true });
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

test('mounted Scene owns its drawer and inspector and Problems matches the saved Plan', async ({ page, request }, info) => {
  const [singleModel, chainModel] = JSON.parse(await runProjectFixture('tests.fixtures.scene_geometry', 'files'));
  const [,,, template] = await fixture('ordinary-files', '2');
  const task = { kind: 'document', id: 'task', document: {
    schema: taskDocumentSchemaId, label: 'Task', payload: blankStoredTask,
  } };
  const objective = { kind: 'document', id: 'objective', document: {
    schema: objectiveDocumentSchemaId, label: 'Objective', payload: { id: 'objective' },
  } };
  const emptyModel = { ...singleModel, id: 'empty-model', document: {
    ...singleModel.document, label: 'Empty Model', payload: { step_seconds: '0.01 s', ports: {}, interior: {} },
  } };
  const documents = (model: string) => ({
    model: { document: model }, task: { document: task.id }, objective: { document: objective.id },
  });
  const step = (id: string, label: string, model: string) => ({
    ...template, id, step: { ...template.step, label, base: { inline: {
      ...template.step.base.inline, trial_documents: documents(model),
    } } },
  });
  const { snapshot, projectPath } = await seedManagedProject(request, [
    singleModel, chainModel, task, objective, emptyModel,
    step('train', 'Train', 'chain'), step('single', 'Single', 'single'), step('empty', 'Empty', 'empty-model'),
    { kind: 'step', id: 'broken', step: { kind: 'train', label: 'Broken', base: { inline: { trial_documents: documents('empty-model') } } } },
    { kind: 'step', id: 'rowless', step: { kind: 'train', label: 'Rowless', base: { document: 'absent-base' } } },
  ]);
  const host = await request.get('/api/jobs');
  expect(host.ok(), await host.text()).toBe(true);
  // The first plan of these multibody models compiles their MuJoCo and JAX kinematics in the
  // backend (about 5-8 s cold, 0.5 s warm), so this read waits on that real cost.
  const read = await request.get(`${projectPath}/train-runs?revision=${snapshot.revision}&window_map=true`, { timeout: jobTimeout });
  expect(read.ok(), await read.text()).toBe(true);
  const { window_map } = await read.json() as StudioSavedTrainRuns;
  const problems = window_map!.problems;
  const brokenProblems = problems.filter(({ step }) => step === 'broken');
  expect(brokenProblems.length, JSON.stringify(window_map!.steps)).toBeGreaterThan(0);
  expect(window_map!.steps.find(({ step_id }) => step_id === 'broken')?.status_counts).toEqual({ cannot_run: 1 });
  expect(window_map!.rows.filter(({ key }) => key.step === 'rowless')).toHaveLength(0);
  await page.goto(`/?project=${snapshot.project_id}`);
  await mapStep(page, 'train').click();
  await page.getByRole('button', { name: 'Split Details', exact: true }).click();
  const scene = page.locator('[data-slot="secondary"]').getByRole('tabpanel', { name: 'Scene', exact: true });
  const upper = scene.getByRole('button', { name: 'Select upper', exact: true });
  await expect(upper).toBeVisible();
  const drawer = page.getByRole('complementary', { name: 'Details Drawer' });
  await drawer.getByRole('tree', { name: 'Outline' }).getByRole('treeitem', { name: 'upper', exact: true }).click();
  await expect(upper).toHaveAttribute('aria-pressed', 'true');
  await expect(page.getByRole('complementary', { name: 'Inspector' })).toContainText('upper.proximal');
  await scanStudio(page, info, 'train-scene-geometry');
  const primary = page.locator('[data-slot="primary"] > section');
  await primary.focus();
  await page.getByRole('tab', { name: 'Model', exact: true }).click();
  await scene.focus();
  await page.getByRole('button', { name: 'Show Details', exact: true }).click();
  await scene.focus();
  const model = primary.locator('.react-flow');
  await expect(model.getByRole('article', { name: 'Mechanics', exact: true })).toBeVisible();
  const zoom = () => model.locator('.react-flow__viewport').evaluate((viewport) =>
    new DOMMatrix(getComputedStyle(viewport).transform).a);
  const initialZoom = await zoom();
  const drawing = scene.getByRole('group', { name: 'Scene', exact: true });
  await expect.poll(() => drawing.evaluate((svg: SVGSVGElement) =>
    Math.abs(svg.viewBox.baseVal.width - svg.clientWidth) + Math.abs(svg.viewBox.baseVal.height - svg.clientHeight),
  )).toBeLessThanOrEqual(2);
  await expect(primary.getByRole('heading', { name: 'Model', exact: true })).toBeVisible();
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
  await scene.getByRole('button', { name: 'Zoom In', exact: true }).click();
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
  await scene.getByRole('button', { name: 'Fit View', exact: true }).click();
  await expect.poll(sceneScale).toBeLessThan(deliberateScale);
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.getByRole('button', { name: 'Show Both', exact: true }).click();
  await primary.focus();
  await page.keyboard.press('Control+3');
  await expect(primary.getByRole('heading', { name: 'Task', exact: true })).toBeVisible();
  await expect(primary.getByRole('button', { name: /^Task Document / })).toBeVisible();
  await expect(page.getByRole('complementary', { name: 'Inspector' }).getByText('upper.proximal')).toHaveCount(0);
  await scene.focus();
  await expect(page.getByRole('complementary', { name: 'Inspector' })).toContainText('upper.proximal');
  await mapStep(page, 'single').click();
  await expect(scene.locator('header')).toContainText('Single');
  await expect(scene.getByRole('button', { name: 'Select forearm', exact: true })).toBeHidden();
  await expect(page.getByRole('complementary', { name: 'Inspector' }).getByText('upper.proximal')).toHaveCount(0);
  await page.getByRole('button', { name: 'Back', exact: true }).click();
  await expect(upper).toBeVisible();

  await page.getByRole('button', { name: 'Show Both', exact: true }).click();
  const problemButton = page.getByRole('button', { name: /^Problems \d+$/ });
  await expect(problemButton).toHaveAccessibleName(`Problems ${problems.length}`);
  await problemButton.click();
  const list = page.getByRole('dialog', { name: 'Problems' });
  await expect(list.getByRole('listitem')).toHaveCount(problems.length);
  const close = list.getByRole('button', { name: 'Close', exact: true });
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
  const inspector = page.getByRole('complementary', { name: 'Inspector', exact: true });
  await expect(page.getByRole('tab', { name: 'Runs', exact: true })).toHaveAttribute('aria-selected', 'true');
  await expect(inspector.getByText(missingTraining, { exact: true })).toBeVisible();
  await expect(inspector.locator(':focus')).toHaveCount(1);
  await expect(broken.locator('.studio-map-run-mark')).toHaveAttribute('aria-pressed', 'true');

  const rowless = mapCard(page, 'rowless');
  await rowless.getByRole('button', { name: "Can't run", exact: true }).click();
  await expect(list.getByRole('listitem')).toHaveCount(1);
  await list.getByRole('listitem').getByRole('button').click();
  await expect(mapStep(page, 'rowless')).toHaveAttribute('aria-pressed', 'true');

  await problemButton.click();
  // The group heading names the document; the row names the field the problem is about.
  await list.locator('section').filter({ has: page.getByRole('heading', { name: 'Empty Model', exact: true }) })
    .getByRole('button', { name: /^Components · Model has no components\./ }).click();
  const emptyReason = page.getByText('Components · Model has no components.', { exact: true });
  const empty = page.getByRole('tabpanel', { name: 'Model', exact: true }).filter({ has: emptyReason });
  await expect(empty.locator(':scope > header')).toContainText('Empty Model');
  await expect(emptyReason).toBeFocused();
  await expect(mapCard(page, 'empty').locator('.studio-map-run-mark')).toHaveAttribute('aria-pressed', 'true');

  await page.setViewportSize({ width: 520, height: 860 });
  await problemButton.click();
  await expect(list.getByRole('listitem')).toHaveCount(problems.length);
  await anchored();
});

test('a run whose own exception is refused dims its definition views with the problem', async ({ page, request }) => {
  const files = await fixture('ordinary-files', '2', '0.001', '0.01');
  const train = files[files.length - 1];
  train.step.sweep.exceptions = { broken: {
    where: { rows: ['rate=rate-0'] },
    patches: { 'trial_documents.objective.terms.0.enabled': { value: true, op: 'replace' } },
  } };
  const { snapshot, projectPath } = await seedManagedProject(request, files);
  const reads: string[] = [];
  page.on('request', (sent) => {
    if (new URL(sent.url()).pathname === projectPath + '/authoring/trials') reads.push(sent.postDataJSON().run.row);
  });
  await page.goto('/?project=' + snapshot.project_id);
  const card = page.locator('[data-map-step="train"]');
  await mapStep(page, 'train').click();
  await chooseSweepValue(card, 'Learning Rate', '0.001');
  for (const name of ['Task', 'Objective', 'Training']) {
    const tab = page.getByRole('tab', { name, exact: true });
    await expect(tab).toHaveAttribute('aria-disabled', 'true');
    await tab.hover();
    await expect(page.getByRole('tooltip')).toContainText("'0' is addressed by its id");
  }
  await expect(page.getByRole('button', { name: 'Retry', exact: true })).toHaveCount(0);
  expect(reads).not.toContain('rate=rate-0');

  await chooseSweepValue(card, 'Learning Rate', '0.01');
  for (const name of ['Model', 'Objective']) {
    await expect(page.getByRole('tab', { name, exact: true })).not.toHaveAttribute('aria-disabled', 'true');
  }
  const task = page.getByRole('tab', { name: 'Task', exact: true });
  await expect(task).not.toHaveAttribute('aria-disabled', 'true');
  await task.click();
  await expect(page.getByRole('tabpanel', { name: 'Task', exact: true })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Retry', exact: true })).toHaveCount(0);
});

test('a view with nothing to show is dimmed in the rail, and an open one gives way to the default view', async ({ page, request }) => {
  const [planarModel] = JSON.parse(await runProjectFixture('tests.fixtures.scene_geometry', 'files'));
  const [,,, template] = await fixture('ordinary-files', '2');
  const task = { kind: 'document', id: 'task', document: {
    schema: taskDocumentSchemaId, label: 'Task', payload: blankStoredTask,
  } };
  const objective = { kind: 'document', id: 'objective', document: {
    schema: objectiveDocumentSchemaId, label: 'Objective', payload: { id: 'objective' },
  } };
  const flatModel = { ...planarModel, id: 'flat-model', document: {
    ...planarModel.document, label: 'Flat Model', payload: { step_seconds: '0.01 s', ports: {}, interior: {} },
  } };
  const step = (id: string, label: string, model: string) => ({
    ...template, id, step: { ...template.step, label, base: { inline: { ...template.step.base.inline, trial_documents: {
      model: { document: model }, task: { document: task.id }, objective: { document: objective.id },
    } } } },
  });
  const { snapshot } = await seedManagedProject(request, [
    planarModel, flatModel, task, objective, step('planar', 'Planar', planarModel.id), step('flat', 'Flat', flatModel.id),
  ]);
  await page.goto(`/?project=${snapshot.project_id}`);
  const sceneTab = page.getByRole('tab', { name: 'Scene', exact: true });
  const runsTab = page.getByRole('tab', { name: 'Runs', exact: true });
  const scene = page.getByRole('tabpanel', { name: 'Scene', exact: true });
  const runs = page.getByRole('tabpanel', { name: 'Runs', exact: true });

  await mapStep(page, 'flat').click();
  await expect(runs).toBeVisible();
  await expect(sceneTab).toHaveAttribute('aria-disabled', 'true');
  await sceneTab.hover();
  await expect(page.getByRole('tooltip')).toHaveText('Scene · Model has no planar geometry');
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
