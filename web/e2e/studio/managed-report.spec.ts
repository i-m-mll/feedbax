import { expect, test } from './fixtures/studio';
import type {
  StudioJobSnapshot, StudioProjectDocument, StudioProjectSnapshot, } from '../../src/generated/studioContracts';
import { mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { pick } from './fixtures/controls';
import { figureButton } from './fixtures/members';
import { chooseStepKind } from './fixtures/studioKeyboard';
import { payloadOf, storedStep, trainPlan } from './fixtures/stored';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { editsSaved, tab } from './fixtures/page';

test('authors an ordered shared Report from a planned Analyze figure', { tag: '@slow' }, async ({ page, request, studio }, info) => {
  const home = studio.home;
  const module = 'web.e2e.studio.fixtures.managed_report';
  const project = JSON.parse(await runProjectFixture(module, 'seed', home, 'managed-report'));
  const path = '/api/projects/' + project;
  const mounted = '/?project=' + encodeURIComponent(project);
  const figures = page.getByRole('tabpanel', { name: studioName('figures'), exact: true });
  const document = page.getByRole('tabpanel', { name: studioName('document'), exact: true });
  const blocks = document.getByRole('listitem');
  const report = (saved: StudioProjectSnapshot) => payloadOf(saved, 'report', 'feedbax.report_document.v1');
  const inputs = (saved: StudioProjectSnapshot) => storedStep(saved, 'report')?.inputs;
  /** The Report's blocks, each figure block as the input it reads. */
  const read = (saved: StudioProjectSnapshot) => report(saved).blocks.map((block) =>
    'figure' in block ? inputs(saved)?.[block.figure] : block);
  const profile = expect.objectContaining({ step: 'analyze', element: 'profile' });
  const comparison = expect.objectContaining({ step: 'analyze', element: 'comparison' });
  const requests = async (revision: string) => JSON.parse(await runProjectFixture(module, 'requests', home, project, revision));

  async function snapshot() {
    const response = await request.get(path + '/open');
    expect(response.ok(), await response.text()).toBe(true);
    return (await response.json() as StudioProjectDocument).snapshot;
  }
  async function windowMap(revision: string) {
    return (await trainPlan(request, path, revision)).window_map!;
  }
  async function edit(action: () => Promise<unknown>) {
    const patched = page.waitForResponse((response) =>
      response.request().method() === 'PATCH' && new URL(response.url()).pathname === path);
    await action();
    const response = await patched;
    expect(response.ok(), await response.text()).toBe(true);
    await editsSaved(page);
    return await response.json() as StudioProjectSnapshot;
  }
  async function palette(name: string) {
    await page.keyboard.press('Meta+K');
    const dialog = page.getByRole('dialog', { name: studioName('commandPalette'), exact: true });
    await dialog.getByRole('combobox').fill(name);
    await dialog.getByRole('option', { name, exact: true }).press('Enter');
  }
  async function addFigure(name: string) {
    await document.getByRole('button', { name: studioName('addFigure'), exact: true }).click();
    const dialog = page.getByRole('dialog', { name: studioName('addFigure'), exact: true });
    // The picker names a figure by its step, as the snapshot names it, and its own name, as the plan names it.
    const saved = await snapshot();
    const [names] = Object.values(saved.variant_names);
    const element = (await windowMap(saved.revision)).analysis_elements?.find((item) => item.key.step === 'analyze' && item.name === name);
    await pick(dialog.getByRole('combobox', { name: studioName('figures') }), `${names.steps.analyze} · ${element?.label}`);
    return edit(() => dialog.getByRole('button', { name: studioName('addFigure'), exact: true }).click());
  }

  await page.goto(mounted);
  const variants = page.getByRole('combobox', { name: studioName('variant'), exact: true });
  await expect(variants).toHaveText('Baseline');
  await mapStep(page, 'analyze').click();
  await tab(page, 'figures').click();
  await expect(figures.getByText('Reach-aligned velocity', { exact: true })).toBeVisible();
  await figureButton(figures, 'profile').click();
  await palette('New Step');
  await chooseStepKind(page, 'Report', true);
  await expect(document.getByRole('textbox', { name: studioName('reportTitle') })).toHaveValue('Velocity profile');
  const created = await snapshot();
  expect(read(created)).toEqual([profile]);
  const map = await windowMap(created.revision);
  expect(map.problems.filter(({ at }) => at?.step === 'report')).toEqual([]);
  expect(map.rows).toContainEqual(expect.objectContaining({
    key: expect.objectContaining({ step: 'report' }), status: 'waiting',
  }));
  for (const variant of ['base', 'compare']) {
    expect(map.edges).toContainEqual(expect.objectContaining({
      from_key: { variant, step: 'analyze', row: 'default' },
      to_key: { variant, step: 'report', row: 'default' },
    }));
  }
  const original = await requests(created.revision);
  expect(original.report.base).toMatch(/^report:/);
  expect(original.report.compare).toBe(original.report.base);

  await pick(variants, 'Comparison');
  await mapStep(page, 'report').click();
  await tab(page, 'document').click();
  await expect(document.getByRole('textbox', { name: studioName('reportTitle') })).toHaveValue('Velocity profile');
  await expect(document.getByRole('textbox', { name: studioName('reportTitle') })).toBeDisabled();
  await pick(variants, 'Baseline');
  await mapStep(page, 'report').click();
  await tab(page, 'document').click();

  await expect(document.getByRole('button', { name: studioName('addText'), exact: true })).toBeEnabled();
  await palette('Add Text');
  const addText = page.getByRole('dialog', { name: studioName('addText'), exact: true });
  await addText.getByRole('textbox', { name: studioName('text') }).fill('**Velocity** by condition.');
  await edit(() => addText.getByRole('button', { name: studioName('addText'), exact: true }).click());
  const ordered = await edit(() => blocks.nth(1).getByRole('button', { name: 'Move Earlier 2' }).click());
  expect(read(ordered)).toEqual([{ markdown: '**Velocity** by condition.' }, profile]);

  const repeated = await addFigure('profile');
  expect(read(repeated).slice(1)).toEqual([profile, profile]);
  expect(inputs(repeated)).toEqual(inputs(ordered));
  const additional = await addFigure('comparison');
  expect(Object.values(inputs(additional)!)).toContainEqual(comparison);
  const removed = await edit(() => blocks.last().getByRole('button', { name: 'Remove 4' }).click());
  expect(inputs(removed)).toEqual(inputs(ordered));
  expect(report(removed).blocks).toEqual(report(repeated).blocks);

  await document.getByRole('textbox', { name: studioName('reportTitle') }).focus();
  await tab(page, 'document').focus();
  const undone = await edit(() => page.keyboard.press('Meta+Z'));
  expect(report(undone)).toEqual(report(additional));
  expect(inputs(undone)).toEqual(inputs(additional));
  const redone = await edit(() => page.keyboard.press('Meta+Shift+Z'));
  expect(report(redone)).toEqual(report(removed));
  expect(inputs(redone)).toEqual(inputs(removed));

  const permissive = await edit(() => pick(document.getByRole('combobox', { name: studioName('completeness') }), 'Allow Omissions'));
  const changed = await requests(permissive.revision);
  expect(changed.report.base).toMatch(/^report:/);
  expect(changed.report.base).not.toBe(original.report.base);
  expect(changed.report.compare).toBe(changed.report.base);
  expect(changed.upstream).toEqual(original.upstream);
  const stale = await request.patch(path, { data: {
    revision: created.revision,
    files: [
      { address: { kind: 'document', id: 'report' }, patches: [
        { op: 'replace', path: '/payload/blocks', value: [{ figure: 'stale' }] },
      ] },
      { address: { kind: 'step', id: 'report' }, patches: [
        { op: 'replace', path: '/inputs', value: { stale: comparison } },
      ] },
    ],
  } });
  expect(stale.status()).toBe(409);

  await page.reload();
  await mapStep(page, 'report').click();
  await tab(page, 'document').click();
  await expect(document.getByRole('combobox', { name: studioName('completeness') })).toHaveText(studioName('allowOmissions'));
  await expect(blocks).toHaveCount(3);
  const reopened = await snapshot();
  expect(reopened.revision).toBe(permissive.revision);
  expect(report(reopened)).toEqual(report(permissive));
  expect(inputs(reopened)).toEqual(inputs(permissive));
  expect((await windowMap(reopened.revision)).problems.filter(({ at }) => at?.step === 'report')).toEqual([]);
  const jobs = await request.get('/api/jobs', { params: { project } });
  expect(jobs.ok(), await jobs.text()).toBe(true);
  expect((await jobs.json() as StudioJobSnapshot).jobs).toEqual([]);
});

// Catches: a Runs field that leaves a pin beside a repeat or a repeat beside a pin, a Layout written at its default, and
// a repeated block whose views are drawn before they are seen or are not named by their values.
test('draws a Report block once per run of its source, by its Runs field', { tag: '@slow' }, async ({ page, request, studio }) => {
  const project = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.managed_report', 'seed_repeat', studio.home, 'repeat'));
  const path = '/api/projects/' + project;
  const document = page.getByRole('tabpanel', { name: studioName('document'), exact: true });
  const runs = document.getByRole('combobox', { name: studioName('runs'), exact: true });
  const layout = document.getByRole('combobox', { name: studioName('repeatLayout'), exact: true });
  const stored = (saved: StudioProjectSnapshot) => ({
    block: payloadOf(saved, 'report', 'feedbax.report_document.v1').blocks[0],
    input: storedStep(saved, 'report')?.inputs?.['figure-profile'],
  });
  async function edit(action: () => Promise<unknown>) {
    const patched = page.waitForResponse((response) =>
      response.request().method() === 'PATCH' && new URL(response.url()).pathname === path);
    await action();
    const response = await patched;
    expect(response.ok(), await response.text()).toBe(true);
    await editsSaved(page);
    return await response.json() as StudioProjectSnapshot;
  }

  await page.goto('/?project=' + encodeURIComponent(project));
  await mapStep(page, 'report').click();
  await tab(page, 'document').click();
  await expect(runs).toHaveText(/ · One$/);
  await expect(layout).toBeHidden();

  const repeated = stored(await edit(() => pick(runs, 'Each Scale')));
  expect(repeated.block).toEqual({ figure: 'figure-profile', repeat: { axis: 'scale' } });
  expect(repeated.input).toEqual({ step: 'analyze', element: 'profile', product: 'figure' });
  const side = await edit(() => pick(layout, 'Side by Side'));
  expect(stored(side).block).toEqual({ figure: 'figure-profile', repeat: { axis: 'scale', layout: 'side_by_side' } });
  const map = (await trainPlan(request, path, side.revision)).window_map!;
  expect(map.problems.filter(({ at }) => at?.step === 'report')).toEqual([]);
  const stacked = stored(await edit(() => pick(layout, 'Stacked')));
  expect(stacked.block).toEqual(repeated.block);

  await document.getByRole('listitem').first().focus();
  await page.keyboard.press('Meta+K');
  const palette = page.getByRole('dialog', { name: studioName('commandPalette'), exact: true });
  await palette.getByRole('combobox').fill('Edit Runs');
  await palette.getByRole('option', { name: /^Edit Runs/ }).press('Enter');
  await expect(runs).toBeFocused();

  const once = stored(await edit(() => pick(runs, / · Two$/)));
  expect(once.block).toEqual({ figure: 'figure-profile' });
  expect(once.input).toEqual({
    step: 'analyze', element: 'profile', product: 'figure', where: { clauses: [{ scale: [{ id: 'two', label: 'Two' }] }] },
  });
  await expect(layout).toBeHidden();

  const { policy, files, names } = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.report_figures', 'render_repeated')) as {
    policy: string; files: Record<string, string>; names: string[];
  };
  await page.route('http://report.test/**', (route) => {
    const name = new URL(route.request().url()).pathname.slice(1);
    if (!(name in files)) return route.fulfill({ status: 404 });
    const contentType = name.endsWith('.html') ? 'text/html' : name.endsWith('.js') ? 'text/javascript' : 'application/json';
    return route.fulfill({ body: files[name], contentType, headers: { 'Content-Security-Policy': policy } });
  });
  await page.goto('http://report.test/report.html');
  const views = page.locator('main figure figure');
  await expect(views.locator('figcaption')).toHaveText(names);
  await expect(page.locator('main > figure > figcaption')).toHaveText('Controller gains');
  await expect(views.first().locator('.plot-container')).toBeVisible();
  await expect(views.last().locator('.plot-container')).toHaveCount(0);
  await views.last().scrollIntoViewIfNeeded();
  await expect(views.last().locator('.plot-container')).toBeVisible();
});
