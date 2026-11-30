import { expect, test, jobTimeout } from './fixtures/studio';
import type { Page, Request } from '@playwright/test';
import {
  analysisDocumentSchemaId, type StudioJobSnapshot, type StudioProjectDocument, type StudioProjectSnapshot,
  type StudioSavedTrainRuns,
} from '../../src/generated/studioContracts';
import { appendManagedFiles, enter, mapStep, runProjectFixture, mapCard } from './fixtures/canonicalTrain';
import { pick, popupListbox } from './fixtures/controls';
import { chooseStepKind, tabTo } from './fixtures/studioKeyboard';
import { managedAnalyzeSpeedLibrary } from './fixtures/seeds/managedAnalyze';
import { analyzeCatalog, choiceLabel } from './fixtures/serviceViews';
import { payloadOf } from './fixtures/stored';

test.use({ viewport: { width: 1440, height: 900 } });

const tab = (page: Page, name: string) => page.getByRole('tab', { name, exact: true });

// Catches a placed figure that reads its key ("speed-by-trial") on its card while the Library names it "Speed by trial".
test('places the installed Speed by trial figure from the Analyze Library under the Library name', async ({ page, request, studio }) => {
  const project: string = JSON.parse(await runProjectFixture(
    'web.e2e.studio.fixtures.canonical_evaluate', 'seed', studio.home, 'speed-library',
  ));
  const path = '/api/projects/' + project;
  const opened = await request.get(path + '/open');
  expect(opened.ok(), await opened.text()).toBe(true);
  const { snapshot } = await opened.json() as StudioProjectDocument;
  await appendManagedFiles(request, snapshot, await managedAnalyzeSpeedLibrary());

  await page.goto('/?project=' + encodeURIComponent(project));
  await mapStep(page, 'analyze').click();
  await tab(page, 'Analysis').click();
  const drawer = page.getByRole('complementary', { name: 'Details Drawer', exact: true });
  await drawer.getByRole('textbox', { name: 'Search Library' }).fill('Speed by trial');
  const stored = page.waitForResponse((response) => response.request().method() === 'PATCH'
    && new URL(response.url()).pathname === path);
  await drawer.getByRole('option', { name: 'Speed by trial', exact: true }).dblclick();
  const saved = await stored;
  expect(saved.ok(), await saved.text()).toBe(true);
  await expect(page.getByRole('tabpanel', { name: 'Analysis', exact: true })
    .getByRole('group', { name: 'Select Speed by trial', exact: true })).toBeVisible();
});

// Catches an added operation that waits for the service before it is drawn, or that moves once its place is stored.
test('an operation added on the canvas is drawn at once where it was put and stays there', async ({ page, request, studio }) => {
  const project: string = JSON.parse(await runProjectFixture(
    'web.e2e.studio.fixtures.canonical_evaluate', 'seed', studio.home, 'placed-operation',
  ));
  const path = '/api/projects/' + project;
  const opened = await request.get(path + '/open');
  expect(opened.ok(), await opened.text()).toBe(true);
  const { snapshot } = await opened.json() as StudioProjectDocument;
  await appendManagedFiles(request, snapshot, await managedAnalyzeSpeedLibrary());
  await page.goto('/?project=' + encodeURIComponent(project));
  await mapStep(page, 'analyze').click();
  await tab(page, 'Analysis').click();
  const canvas = page.getByRole('tabpanel', { name: 'Analysis', exact: true });
  // The canvas takes additions once the Library is read.
  await expect(page.getByRole('complementary', { name: 'Details Drawer', exact: true })
    .getByRole('region', { name: 'Operations', exact: true })).toBeVisible();

  // The Service's naming of the new operation is held until the canvas is checked.
  let release!: () => void;
  const released = new Promise<void>((resolve) => { release = resolve; });
  await page.route((url) => url.pathname === path + '/members/name', async (route) => {
    await released;
    await route.fallback();
  });
  const pane = canvas.locator('.react-flow__pane');
  const box = (await pane.boundingBox())!;
  await pane.dblclick({ position: { x: box.width - 160, y: box.height - 80 } });
  const dialog = page.getByRole('dialog', { name: 'Add Operation', exact: true });
  const chosen = dialog.getByRole('button').first();
  const label = (await chosen.textContent())!.trim();
  await chosen.click();
  const card = canvas.getByRole('group', { name: 'Select ' + label, exact: true });
  await expect(card).toBeVisible();
  // Its place on the canvas, which the viewport's fit does not change.
  const place = () => card.locator('xpath=ancestor::*[contains(@class, "react-flow__node")][1]')
    .evaluate((node) => (node as HTMLElement).style.transform);
  const drawn = await place();
  const placed = page.waitForResponse((response) => response.request().method() === 'PUT'
    && new URL(response.url()).pathname === path + '/presentation');
  release();
  expect((await placed).ok()).toBe(true);
  await expect(page.getByText('Edited', { exact: true })).toBeHidden();
  expect(await place()).toBe(drawn);
});

test('authors a managed Analyze graph from one saved Evaluate run', { tag: '@round' }, async ({ page, request, studio }, info) => {
  const home = studio.home;
  const project = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.canonical_evaluate', 'seed', home, 'managed-analyze'));
  const path = '/api/projects/' + project;
  const runPath = path + '/train-runs';
  const reviewPath = path + '/authoring/analyze';
  const mounted = '/?project=' + encodeURIComponent(project);
  const analysis = page.getByRole('tabpanel', { name: 'Analysis', exact: true });
  const figures = page.getByRole('tabpanel', { name: 'Figures', exact: true });
  const drawer = page.getByRole('complementary', { name: 'Details Drawer', exact: true });
  const inspector = page.getByRole('complementary', { name: 'Inspector', exact: true });
  const graph = (saved: StudioProjectSnapshot) => payloadOf(saved, 'analysis', analysisDocumentSchemaId);
  const summary = (saved: StudioProjectSnapshot) => {
    const view = graph(saved).views?.['velocity-summary'];
    const figure = view && 'figure' in view ? view.figure : undefined;
    if (!figure || !('layers' in figure)) throw new Error('The Analysis has no Velocity Summary figure of its own');
    return figure;
  };
  const mutation = (method: string, route: string) => page.waitForResponse((response) =>
    response.request().method() === method && new URL(response.url()).pathname === route);

  async function snapshot() {
    const response = await request.get(path + '/open');
    expect(response.ok(), await response.text()).toBe(true);
    return (await response.json() as StudioProjectDocument).snapshot;
  }
  async function plan(revision: string) {
    const response = await request.get(runPath, { params: { revision, window_map: 'true' } });
    expect(response.ok(), await response.text()).toBe(true);
    return (await response.json() as StudioSavedTrainRuns).window_map!;
  }
  async function edit(action: () => Promise<unknown>) {
    const saving = mutation('PATCH', path);
    await action();
    const response = await saving;
    expect(response.ok(), await response.text()).toBe(true);
    await expect(page.getByText('Edited', { exact: true })).toBeHidden();
    return await response.json() as StudioProjectSnapshot;
  }
  async function attempts() {
    const response = await request.get('/api/jobs', { params: { project } });
    expect(response.ok(), await response.text()).toBe(true);
    return (await response.json() as StudioJobSnapshot).jobs.map(({ job_id }) => job_id).sort();
  }
  async function runFixtureStep(step: string) {
    await mapStep(page, step).click();
    await tab(page, 'Runs').click();
    const admitted = mutation('POST', runPath);
    await page.getByRole('tabpanel', { name: 'Runs', exact: true }).getByRole('button', { name: 'Run', exact: true }).click();
    expect((await admitted).status()).toBe(202);
    await expect(page.getByRole('table', { name: 'Runs', exact: true }).getByText('Done', { exact: true })).toBeVisible({
      timeout: jobTimeout,
    });
  }

  await page.goto(mounted);
  await runFixtureStep('train');
  await runFixtureStep('baseline');
  const initial = await snapshot();
  const upstream = (await plan(initial.revision)).evaluations!.find(({ key }) => key.step === 'baseline')!;
  expect(upstream.result).toBeTruthy();
  const admittedJobs = await attempts();
  await mapCard(page, 'baseline').locator('.studio-map-run-mark').click();
  await page.keyboard.press('Meta+K');
  const palette = page.getByRole('dialog', { name: 'Command Palette', exact: true });
  await palette.getByRole('combobox').fill('New Step');
  await palette.getByRole('option', { name: 'New Step', exact: true }).press('Enter');
  await chooseStepKind(page, 'Analyze', true);
  await expect(analysis).toBeVisible();
  const created = await snapshot();
  expect((await plan(created.revision)).steps.find(({ step_id }) => step_id === 'analyze')).toMatchObject({
    kind: 'analyze', inputs: [expect.objectContaining({ source_step_id: upstream.key.step })],
  });
  expect((await plan(created.revision)).edges).toContainEqual(expect.objectContaining({
    from_key: upstream.key, to_key: expect.objectContaining({ step: 'analyze' }),
  }));

  const search = drawer.getByRole('textbox', { name: 'Search Library', exact: true });
  const item = (name: string) => drawer.getByRole('option', { name, exact: true });
  await expect(drawer.getByRole('button', { name: /^Add/ })).toHaveCount(0);
  await search.fill('velocity');
  await item('Aligned velocity').click();
  if (!await inspector.isVisible()) await page.getByRole('button', { name: 'Show Inspector', exact: true }).click();
  await expect(inspector.getByText('Aligned velocity', { exact: true })).toBeVisible();
  // Each edit asks for its own review and, once it is saved, for the catalog once.
  const asked: Request[] = [];
  const ask = (sent: Request) => { if (new URL(sent.url()).pathname === reviewPath) asked.push(sent); };
  const kinds = () => asked.map((sent) => sent.postDataJSON()?.change?.kind ?? 'read');
  page.on('request', ask);
  await edit(() => page.keyboard.press('Enter'));
  await expect.poll(kinds).toEqual(['edit', 'read']);
  await (await asked[1].response())!.finished();
  await expect(search).toHaveValue('velocity');
  await expect(item('Aligned velocity')).toBeFocused();
  await search.fill('summarize');
  await tabTo(page, item('Summarize'));
  await edit(() => page.keyboard.press('Enter'));
  await expect.poll(kinds).toEqual(['edit', 'read', 'edit', 'read']);
  await (await asked[3].response())!.finished();
  await expect(item('Summarize')).toBeFocused();
  await analysis.getByRole('group', { name: 'Select Aligned velocity', exact: true }).click();
  // A new operation's unset choice reads empty, not as a mixed selection.
  await expect(inspector.getByRole('combobox', { name: 'Position', exact: true })).toHaveText('');
  // Catches an extra read made once the last one is answered and drawn.
  page.off('request', ask);
  expect(kinds()).toEqual(['edit', 'read', 'edit', 'read']);
  const role = (name: string) => inspector.getByRole('combobox', { name, exact: true });
  // The settings offer the variables of the states the element reads, so the states come first.
  await edit(() => pick(role('States'), 'Baseline'));
  for (const [field, label] of [
    ['Position', / · effector position$/], ['Velocity', / · effector velocity$/], ['Target', /^target.pos$/i],
  ] as const) {
    await edit(() => pick(role(field), label));
  }

  await analysis.getByRole('group', { name: 'Select Summarize', exact: true }).click();
  await edit(() => pick(role('Dataset'), 'Aligned velocity · Aligned velocity'));
  await edit(() => pick(role('Variable'), 'Parallel velocity'));
  await edit(() => pick(role('Add Over'), 'Trial'));
  await edit(() => enter(inspector.getByRole('textbox', { name: 'Bounds Scale', exact: true }), '1.5'));
  await edit(() => enter(inspector.getByRole('textbox', { name: 'Ddof', exact: true }), '0'));

  await search.fill('velocity');
  const pane = analysis.locator('.react-flow__pane');
  await analysis.getByRole('button', { name: 'Zoom Out', exact: true }).click();
  const [paneBox, summaryBox] = await Promise.all([
    pane.boundingBox(), analysis.getByRole('group', { name: 'Select Summarize', exact: true }).boundingBox(),
  ]);
  await edit(() => item('Velocity Summary').dragTo(pane, { targetPosition: {
    x: summaryBox!.x - paneBox!.x + summaryBox!.width + 100, y: summaryBox!.y - paneBox!.y,
  } }));
  await analysis.getByRole('group', { name: 'Select Velocity Summary', exact: true }).click();
  // A role offers only the sources that fit it: the saved states are no summary the figure draws.
  await role('Data').click();
  await expect(popupListbox(page).getByRole('option', { name: 'Summarize · Summary', exact: true })).toBeVisible();
  await expect(popupListbox(page).getByRole('option', { name: 'Baseline', exact: true })).toHaveCount(0);
  await page.keyboard.press('Escape');
  const wired = await edit(() => pick(role('Data'), 'Summarize · Summary'));
  await expect(analysis.locator('.react-flow__edge')).toHaveCount(3);
  const original = await plan(wired.revision);
  const requests = (projection: typeof original) => Object.fromEntries(
    projection.analysis_elements!.filter(({ key }) => key.step === 'analyze')
      .map(({ name, requests: [{ request_id }] }) => [name, request_id]),
  );
  expect(Object.keys(requests(original)).sort()).toEqual(['aligned-velocity', 'summarize', 'velocity-summary']);
  expect(original.problems.filter(({ step }) => step === 'analyze')).toEqual([]);
  expect(original.edges).toContainEqual(expect.objectContaining({ from_key: upstream.key, to_key: expect.objectContaining({ step: 'analyze' }) }));

  await analysis.getByRole('group', { name: 'Select Summarize', exact: true }).click();
  const revised = await edit(() => enter(inspector.getByRole('textbox', { name: 'Bounds Scale', exact: true }), '2'));
  const changed = requests(await plan(revised.revision));
  expect(changed['aligned-velocity']).toBe(requests(original)['aligned-velocity']);
  expect(changed.summarize).not.toBe(requests(original).summarize);
  expect(changed['velocity-summary']).not.toBe(requests(original)['velocity-summary']);
  await analysis.focus();
  const undone = await edit(() => page.keyboard.press('Meta+Z'));
  expect(requests(await plan(undone.revision))).toEqual(requests(original));
  const redone = await edit(() => page.keyboard.press('Meta+Shift+Z'));
  expect(requests(await plan(redone.revision))).toEqual(changed);

  await tab(page, 'Figures').click();
  await figures.getByRole('button', { name: 'Velocity Summary', exact: true }).click();
  await expect(figures.getByText('Waiting', { exact: true })).toBeVisible();
  await expect(inspector.getByRole('status')).toHaveText('Waiting');
  const caption = inspector.getByRole('textbox', { name: 'Caption', exact: true });
  const captioned = await edit(async () => { await caption.fill('Velocity by condition'); await caption.press('Enter'); });
  expect(summary(captioned)).toMatchObject({ caption: 'Velocity by condition' });

  // Catches marks that are added in the inspector but not saved, drawn, or redrawn after a reopen.
  await tab(page, 'Analysis').click();
  await search.fill('peak');
  await item('Peak').click();
  await edit(() => page.keyboard.press('Enter'));
  await analysis.getByRole('group', { name: 'Select Peak', exact: true }).click();
  await edit(() => pick(role('Dataset'), 'Aligned velocity · Aligned velocity'));
  await edit(() => pick(role('Variable'), 'Parallel velocity'));
  await edit(() => pick(role('Over'), 'Time'));
  await tab(page, 'Figures').click();
  await figures.getByRole('button', { name: 'Velocity Summary', exact: true }).click();
  const addMark = async (name: string) => {
    await inspector.getByRole('button', { name: 'Add Mark', exact: true }).click();
    await edit(() => page.getByRole('menuitem', { name, exact: true }).click());
  };
  await addMark('Data');
  await edit(() => pick(role('Data 2'), 'Peak · Peak'));
  await addMark('Points');
  await edit(() => pick(inspector.getByRole('region', { name: 'Data field', exact: true }).getByRole('combobox'), 'Data 2'));
  const { position } = (await analyzeCatalog(request, path, 'analyze')).figure_outputs!.peak.peak;
  await edit(() => pick(role('X'), choiceLabel(position, 'peak_at')));
  const bounded = await edit(() => pick(role('Y'), choiceLabel(position, 'peak')));
  // A new points layer takes the band's bounds, which a peak has none of.
  expect(Object.values(summary(bounded).layers)[1]).toMatchObject({
    mark: 'points', encode: { error_y: { lower: 'lower', upper: 'upper' } },
  });
  await expect(role('Lower')).toHaveText('Absent');
  await edit(() => pick(role('Lower'), 'None'));
  await addMark('Rule');
  const number = (name: string) => inspector.getByRole('textbox', { name: new RegExp(`^${name}\\b.*\\bValue$`) });
  await edit(() => enter(number('At'), '0.05'));
  await addMark('Span');
  await edit(() => enter(number('Start'), '0.1'));
  const marked = await edit(() => enter(number('End'), '0.3'));
  expect(Object.values(summary(marked).layers)).toMatchObject([
    { mark: 'band' },
    { mark: 'points', encode: { x: 'peak_at', y: 'peak' } },
    { mark: 'rule', encode: { at: 0.05 } },
    { mark: 'span', encode: { start: 0.1, end: 0.3 } },
  ]);
  expect((await plan(marked.revision)).problems.filter(({ step }) => step === 'analyze')).toEqual([]);

  await page.reload();
  await mapStep(page, 'analyze').click();
  await tab(page, 'Figures').click();
  await expect(figures.getByText('Velocity by condition', { exact: true })).toBeVisible();
  const restored = await snapshot();
  expect(graph(restored)).toEqual(graph(marked));
  expect(restored.revision).toBe(marked.revision);
  await figures.getByRole('button', { name: 'Velocity Summary', exact: true }).click();
  await expect(inspector.getByRole('tree', { name: 'Layers', exact: true }).getByRole('treeitem')).toHaveCount(5);
  expect(await attempts()).toEqual(admittedJobs);
});
