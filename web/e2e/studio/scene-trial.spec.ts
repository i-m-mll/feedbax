import { expect, test, jobTimeout } from './fixtures/studio';
import type { Locator, Page, Request, Response } from '@playwright/test';
import type {
  StudioJobSubmission, StudioProjectSnapshot, StudioSavedEvaluationReplayRequest, StudioSavedTrainRuns, TrialMean,
} from '../../src/generated/studioContracts';
import type { TrialReplay } from '../../src/api/jobs';
import { replayOf } from './fixtures/replay';
import { fixture, mapStep, runProjectFixture, seedManagedProject } from './fixtures/canonicalTrain';
import { sceneTrialBatch } from './fixtures/seeds/sceneTrial';
import { alignMean, pick, showTrials, trialPicker, trialPopup } from './fixtures/controls';
import { submittedFor, taskMemberLabels } from './fixtures/stored';
import { elementKey } from '../../src/features/projectWindow/elementSelection';

test.use({ viewport: { width: 1440, height: 900 } });

const footer = (page: Page) => page.locator('[data-studio-focus-region="bottom"]');
const scene = (page: Page) => page.getByRole('tabpanel', { name: 'Scene', exact: true });
const element = (page: Page, name: string) => scene(page).getByRole('button', { name: `Select ${name}`, exact: true });
const tab = (page: Page, name: string) => page.getByRole('tablist', { name: 'Details' }).getByRole('tab', { name, exact: true });

async function openScene(page: Page, projectId: string, step: string) {
  await page.goto(`/?project=${projectId}`);
  await mapStep(page, step).click();
  await tab(page, 'Scene').click();
  await expect(scene(page).getByRole('group', { name: 'Scene', exact: true })).toBeVisible();
}

/** Where the shown trial's mark is drawn, in the canvas's coordinates. */
const shown = (mark: Locator) => mark.locator('[data-scene-shown]').evaluate((drawn: SVGGraphicsElement) => {
  const box = drawn.getBBox();
  return [box.x + box.width / 2, box.y + box.height / 2].map((coordinate) => Math.round(coordinate * 100) / 100);
});

// Catches a Scene that draws only the mechanism before a run, a task Point placed by name rather than by type, a
// mechanism not posed by the trial's initial values (the point mass apart from the linked start), the start and goal
// drawn alike, and hollow marks that are not one per sample of the picker's count.
test('with nothing run, the Scene draws the nominal trial\'s start and goal and each sample hollow', async ({ page, request }) => {
  const { snapshot } = await seedManagedProject(request, await sceneTrialBatch(8));
  await openScene(page, snapshot.project_id, 'train');
  await expect(trialPicker(page)).toHaveText('nominal');
  const start = element(page, 'start');
  const target = element(page, 'target');
  await expect(start.locator('[data-scene-shown]')).toHaveCount(1);
  await expect(target.locator('[data-scene-shown]')).toHaveCount(1);
  await expect(start.locator('[data-scene-shown]')).toHaveAttribute('stroke', 'var(--studio-scene-start)');
  await expect(target.locator('[data-scene-shown]')).toHaveAttribute('stroke', 'var(--studio-scene-goal)');
  await expect(target.locator('[data-scene-possible]')).toHaveCount(8);
  const plant = element(page, 'Point mass');
  await expect.poll(() => shown(plant)).toEqual(await shown(start));
  await page.getByRole('complementary', { name: 'Details Drawer', exact: true }).getByRole('tree', { name: 'Outline', exact: true })
    .getByRole('treeitem', { name: 'target Marker', exact: true }).click();
  await expect(target).toHaveAttribute('aria-pressed', 'true');
});

// Catches a Scene that refits to its slot when the Inspector opens or closes on a selection, so that what is drawn moves.
test('selecting and deselecting leave the drawing where it is', async ({ page, request }) => {
  const { snapshot } = await seedManagedProject(request, await sceneTrialBatch(2));
  await openScene(page, snapshot.project_id, 'train');
  const inspector = page.getByRole('complementary', { name: 'Inspector', exact: true });
  const box = () => element(page, 'target').locator('[data-scene-shown]').boundingBox();
  await expect(element(page, 'target').locator('[data-scene-shown]')).toHaveCount(1);
  await expect(inspector).toHaveCount(0);
  const before = await box();
  const slot = (await scene(page).getByRole('group', { name: 'Scene', exact: true }).boundingBox())!;

  await element(page, 'start').locator('[data-scene-shown]').click();
  await expect(inspector).toBeVisible();
  await expect.poll(async () => (await scene(page).getByRole('group', { name: 'Scene', exact: true }).boundingBox())!.width)
    .toBeLessThan(slot.width);
  expect(await box()).toEqual(before);

  await page.mouse.click(slot.x + 4, slot.y + 4);
  await expect(inspector).toHaveCount(0);
  await expect.poll(async () => (await scene(page).getByRole('group', { name: 'Scene', exact: true }).boundingBox())!.width)
    .toBe(slot.width);
  expect(await box()).toEqual(before);
});

// Catches an element under another that no click on the canvas can select, a second click that does not go down the
// stack, and a cycle that does not return to the top element.
test('clicking the selected element where another lies under it selects that one, then the top again', async ({ page, request }) => {
  const { snapshot } = await seedManagedProject(request, await sceneTrialBatch(2));
  await openScene(page, snapshot.project_id, 'train');
  const start = element(page, 'start');
  await expect(start.locator('[data-scene-shown]')).toHaveCount(1);
  const mark = (await start.locator('[data-scene-shown]').boundingBox())!;
  const pressed = () => scene(page).locator('[data-scene-element][aria-pressed="true"]').getAttribute('data-scene-element');
  const click = () => page.mouse.click(mark.x + mark.width / 2, mark.y + mark.height / 2);
  const startKey = elementKey({ document: 'simple-reaches-task', element: { kind: 'named', id: 'variable:start' } });
  const plantKey = elementKey({ document: 'point-mass', address: { composites: [], element: {
    kind: 'field', parent: { kind: 'component', id: 'plant' }, path: ['geometry', 'point'] } } });

  await click();
  await expect.poll(pressed).toBe(startKey);
  await click();
  await expect.poll(pressed).toBe(plantKey);
  await click();
  await expect.poll(pressed).toBe(startKey);
});

// Catches a Scene without axes by default, a rail toggle that does not hide them, and a choice the window forgets.
test('the rail\'s Axes toggle hides the Scene\'s axes, and the window remembers it', async ({ page, request }) => {
  const { snapshot } = await seedManagedProject(request, await sceneTrialBatch(2));
  await openScene(page, snapshot.project_id, 'train');
  const axes = scene(page).locator('[data-scene-axis]');
  const control = scene(page).getByRole('toolbar').getByRole('button', { name: 'Axes', exact: true });
  await expect(axes).toHaveCount(2);
  await expect(control).toHaveAttribute('aria-pressed', 'true');
  await control.click();
  await expect(axes).toHaveCount(0);
  await page.evaluate(() => window.__FEEDBAX_FLUSH_WINDOW_PREFERENCES__?.());
  await openScene(page, snapshot.project_id, 'train');
  await expect(control).toHaveAttribute('aria-pressed', 'false');
  await expect(axes).toHaveCount(0);
});

// Catches a signal drawn whether or not it is present at the playhead, and a Scene that does not follow the clock.
test('a Point signal appears in the Scene once the playhead passes its start', async ({ page, request }) => {
  const { snapshot } = await seedManagedProject(request, await fixture('delayed-reaches-files'));
  await openScene(page, snapshot.project_id, 'train');
  await expect(trialPicker(page)).toHaveText('nominal');
  const target = element(page, 'target position');
  await expect(element(page, 'start').locator('[data-scene-shown]')).toHaveCount(1);
  await expect(target).toHaveCount(0);
  await footer(page).getByRole('slider', { name: 'Playback Position' }).press('End');
  await expect(target.locator('[data-scene-shown]')).toHaveCount(1);
});

/**
 * Runs the evaluation fixture's Train, its baseline Evaluate and then each of `after`, and opens the Scene of the
 * baseline's Done run.
 */
async function doneEvaluationScene(page: Page, home: string, seed: string, scenario: string, after: readonly string[] = []) {
  const projectId = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.canonical_evaluate', seed, home, scenario));
  const runs = `/api/projects/${projectId}/train-runs`;
  const plans = page.getByRole('table', { name: 'Runs', exact: true });
  const run = async (step: string) => {
    await mapStep(page, step).click();
    await tab(page, 'Runs').click();
    const accepted = page.waitForResponse((response) => response.request().method() === 'POST' && new URL(response.url()).pathname === runs);
    await page.getByRole('button', { name: 'Run', exact: true }).click();
    const response = await accepted;
    expect(response.status(), await response.text()).toBe(202);
    const submitted = submittedFor((await response.json() as StudioJobSubmission).items, step);
    expect(submitted.length).toBeGreaterThan(0);
    expect(submitted.every(({ disposition }) => disposition === 'admitted'), JSON.stringify(submitted)).toBe(true);
    await expect(plans.getByText('Done', { exact: true }).first()).toBeVisible({ timeout: jobTimeout });
  };
  await page.goto(`/?project=${encodeURIComponent(projectId)}`);
  await run('train');
  await run('baseline');
  for (const step of after) await run(step);
  if (after.length) await mapStep(page, 'baseline').click();
  await plans.getByRole('button', { name: /^\d+ Baseline$/ }).click();
  await tab(page, 'Scene').click();
  return projectId;
}

/** The labels project `projectId`'s Task documents give their `members`, by key. */
async function taskLabels(page: Page, projectId: string, members: 'epochs' | 'variables') {
  const response = await page.request.get(`/api/projects/${encodeURIComponent(projectId)}`);
  expect(response.ok(), await response.text()).toBe(true);
  return taskMemberLabels(await response.json() as StudioProjectSnapshot, members);
}

// Catches a recorded trial drawn at its initial pose rather than at the playhead's recorded state, a recorded pose
// drawn without the rest pose beneath it, and a swept Evaluate whose clock offers no recorded trial until one of its
// runs is picked.
test('with a Done evaluation the mechanism at the last step is at its path\'s end', { tag: '@round' }, async ({ page, studio }) => {
  await doneEvaluationScene(page, studio.home, 'seed', 'scene-trial', ['conditions']);
  await expect(trialPicker(page)).toHaveText(/^trial 1 of \d+$/);
  const track = scene(page).locator('[data-scene-track]');
  await expect(track).toHaveCount(1);
  await footer(page).getByRole('slider', { name: 'Playback Position' }).press('End');
  const end = await track.evaluate((line: SVGPolylineElement) => {
    const last = line.points.getItem(line.points.numberOfItems - 1);
    return [last.x, last.y];
  });
  const plant = scene(page).locator('[data-scene-layer="bodies"]').first();
  await expect.poll(async () => {
    const [x, y] = await shown(plant);
    return Math.hypot(x - end[0], y - end[1]);
  }).toBeLessThan(0.5);
  await expect(scene(page).locator('[data-scene-rest] > *')).not.toHaveCount(0);

  await mapStep(page, 'conditions').click();
  await expect(trialPicker(page)).toHaveText(/^trial 1 of \d+$/);
  await trialPicker(page).click();
  await expect(trialPopup(page).getByRole('group', { name: 'Trials', exact: true }).getByRole('button', { name: 'All', exact: true })).toBeEnabled();
  await page.keyboard.press('Escape');
});

// Catches the Scene of a multi-replicate subject never playing (a replay sent without a replicate is refused), and a
// Scene that plays another replicate than the one picked.
test('an Evaluate of a two-replicate Train plays in the Scene, and picking replicate 2 draws that replicate', { tag: '@round' }, async ({ page, request, studio }) => {
  const replays: { replicate?: number | null; ok: boolean }[] = [];
  page.on('response', (response) => {
    if (response.request().method() === 'POST' && new URL(response.url()).pathname.endsWith('/evaluate-replay')) {
      replays.push({ replicate: response.request().postDataJSON().replicate, ok: response.ok() });
    }
  });
  const projectId = await doneEvaluationScene(page, studio.home, 'seed-two-replicates', 'scene-replicates');
  const { revision } = await (await request.get(`/api/projects/${projectId}`)).json() as StudioProjectSnapshot;
  const plan = await request.get(`/api/projects/${projectId}/train-runs`, { params: { revision, window_map: 'true' } });
  const recorded = (await plan.json() as StudioSavedTrainRuns).window_map!.evaluations!.find(({ key }) => key.step === 'baseline')!.trials;
  expect(recorded.length).toBeGreaterThan(0);
  expect(recorded.every(({ name }) => name)).toBe(true);
  await trialPicker(page).click();
  const entries = await trialPopup(page).getByRole('radio').allInnerTexts();
  await page.keyboard.press('Escape');
  expect(recorded.filter(({ name }) => !entries.some((text) => text.includes(name!))), 'The picker names every recorded trial').toEqual([]);
  const replicate = footer(page).getByRole('combobox', { name: 'Replicate', exact: true });
  await expect(replicate).toHaveText('replicate 1 of 2');
  const track = scene(page).locator('[data-scene-track]');
  await expect(track).toHaveCount(1);
  await expect(page.getByRole('button', { name: 'Retry', exact: true })).toHaveCount(0);
  const points = () => track.getAttribute('points');
  const first = await points();
  await pick(replicate, 'replicate 2 of 2');
  await expect.poll(points).not.toBe(first);
  await expect(page.getByRole('button', { name: 'Retry', exact: true })).toHaveCount(0);
  expect(replays.length).toBeGreaterThan(1);
  expect(replays.every(({ ok }) => ok)).toBe(true);
  expect(new Set(replays.map(({ replicate }) => replicate))).toEqual(new Set([0, 1]));
});

// Catches All that does not reach recorded trials, a Scene that draws only the picked trial's path under All or draws
// every path alike, and Trails that leave a path drawn past the playhead.
test('All on a Done evaluation draws every trial\'s path, the picked one heavier, and Trails end them at the playhead', { tag: '@round' }, async ({ page, studio }) => {
  await doneEvaluationScene(page, studio.home, 'seed-eight-trials', 'scene-trials');
  await expect(trialPicker(page)).toHaveText('trial 1 of 8');
  await footer(page).getByRole('button', { name: 'Shelf', exact: true }).click();
  const shelf = page.getByRole('region', { name: 'Shelf', exact: true });
  await showTrials(page, 'All');
  await expect(trialPicker(page)).toHaveText('8 trials');
  const tracks = scene(page).locator('[data-scene-track]');
  await expect(tracks).toHaveCount(8);
  const widths = await tracks.evaluateAll((lines) => lines.map((line) => Number(line.getAttribute('stroke-width'))));
  expect(widths.filter((width) => width === Math.max(...widths))).toHaveLength(1);
  await shelf.getByRole('button', { name: 'Trails', exact: true }).click();
  await expect.poll(() => tracks.evaluateAll((lines) => (lines as SVGPolylineElement[]).map((line) => line.points.numberOfItems)))
    .toEqual(Array(8).fill(1));
});

type Shown = StudioSavedEvaluationReplayRequest['show'];

const isReplay = (response: Response | Request) => new URL(response.url()).pathname.split('/').at(-1) === 'evaluate-replay';
const shownBy = (request: Request) => (request.postDataJSON() as StudioSavedEvaluationReplayRequest).show;

/** The next evaluate-replay reply that answers a Mean request for `align`, with its request. */
const meanReply = (page: Page, align: string | null) => page.waitForResponse((response) => {
  if (!isReplay(response)) return false;
  const show = shownBy(response.request());
  return show.kind === 'mean' && (show.align ?? null) === align;
}).then(async (response) => ({ request: response.request().postDataJSON(), reply: await replayOf(response) }));

/** The next evaluate-replay reply that answers a request for every trial. */
const trialsReply = (page: Page) => page.waitForResponse((response) => isReplay(response) && shownBy(response.request()).kind === 'trials')
  .then(replayOf);

/** The Mean a reply holds. */
function meanOf(reply: TrialReplay): TrialMean {
  if (reply.drawn.kind !== 'mean') throw new Error(`Mean answered ${reply.drawn.kind}.`);
  return reply.drawn.mean;
}

/** Each condition's distinct world-frame mean paths, as the Scene draws them once each. */
const meanPathCount = (mean: TrialMean) => mean.conditions
  .reduce((count, condition) => count + new Set(Object.values(condition.states).map(({ mean }) => JSON.stringify(mean))).size, 0);

// Catches Mean that does not reach the Service's Mean, a Scene that draws no mean path or spread per condition or
// still poses the mechanism, a clock that stays on the trial's own time rather than Align's or does not reach the
// earliest aligned trial, a mean path that is not the mean of the trials aligned to Align's epoch, a shelf under Mean
// that lists fewer Task rows than one trial's or draws a row empty, By that does not change the conditions, By and
// Align that Escape leaves open, an Align control left on the bar, a clock that overflows the bottom bar of a narrow
// window, and an Evaluate bar whose buttons share the scrubber's line.
test('Mean by condition aligned to an epoch draws one mean path with its spread per condition, on time from that epoch', { tag: '@round' }, async ({ page, studio }) => {
  const projectId = await doneEvaluationScene(page, studio.home, 'seed-mean-conditions', 'scene-mean');
  const epochLabels = await taskLabels(page, projectId, 'epochs');
  const variableLabels = await taskLabels(page, projectId, 'variables');
  const clock = footer(page).getByRole('group', { name: 'Clock', exact: true });
  await footer(page).getByRole('button', { name: 'Shelf', exact: true }).click();
  const shelf = page.getByRole('region', { name: 'Shelf', exact: true });
  const rows = shelf.locator('[data-shelf-rows] > [role="group"]');
  await expect(rows).not.toHaveCount(0);
  const oneTrialRows = await rows.evaluateAll((groups) => groups.map((group) => group.getAttribute('aria-label')));
  expect(oneTrialRows.length).toBeGreaterThan(1);
  const opened = meanReply(page, null);
  const read = trialsReply(page);
  await showTrials(page, 'Mean');
  const { reply: first } = await opened;
  const trials = await read;
  if (trials.drawn.kind !== 'trials') throw new Error('All trials answered without their records.');
  expect(first.drawn.kind).toBe('mean');
  const options = first.mean_options;
  const epoch = options.align.at(-1)!;
  const aligned = meanReply(page, epoch.id);
  await alignMean(page, epochLabels.get(epoch.id)!);
  const { reply } = await aligned;
  const mean = meanOf(reply);
  expect(mean.conditions.length).toBeGreaterThan(1);
  await expect(scene(page).locator('[data-scene-track]')).toHaveCount(trials.drawn.trials.length);
  await expect(scene(page).locator('[data-scene-mean]')).toHaveCount(meanPathCount(mean));
  await expect(scene(page).locator('[data-scene-spread]')).toHaveCount(meanPathCount(mean));
  await expect(scene(page).locator('[data-scene-layer="bodies"]')).toHaveCount(0);
  await expect(scene(page).locator('[data-scene-rest] > *')).not.toHaveCount(0);
  const start = Math.min(...mean.conditions.flatMap(({ trials }) => Object.values(trials).map(({ span }) => span.start)));
  expect(start).toBeLessThan(0);
  await expect(footer(page).getByRole('slider', { name: 'Playback Position' })).toHaveAttribute('min', String(start));
  const epochs = shelf.getByRole('group', { name: 'Epochs', exact: true });
  await expect(epochs.getByRole('button', { name: epochLabels.get(epoch.id)!, exact: true })).toHaveAttribute('data-start', '0');
  await expect.poll(() => rows.evaluateAll((groups) => groups.map((group) => group.getAttribute('aria-label')))).toEqual(oneTrialRows);
  for (const name of oneTrialRows.slice(1)) await expect(shelf.getByRole('group', { name: name!, exact: true }).locator('[data-share]')).not.toHaveCount(0);

  const records = new Map(trials.drawn.trials.map((record) => [record.id, record]));
  const [address, summary] = Object.entries(mean.conditions[0].states)[0];
  const at = mean.conditions[0].time.findIndex((time) => Math.abs(time) < 1e-9);
  const samples = Object.entries(mean.conditions[0].trials).map(([id, { origin }]) => {
    const frame = trials.state_time.findIndex((time) => Math.abs(time - origin) < 1e-9);
    return records.get(id)!.states![address].samples[frame] as number[];
  });
  const reference = [0, 1].map((axis) => samples.reduce((sum, sample) => sum + sample[axis], 0) / samples.length);
  expect(summary.mean[at][0]).toBeCloseTo(reference[0], 9);
  expect(summary.mean[at][1]).toBeCloseTo(reference[1], 9);

  const shown: Shown[] = [];
  page.on('request', (request) => { if (isReplay(request)) shown.push(shownBy(request)); });
  const pooled = page.waitForResponse((response) => {
    if (!isReplay(response)) return false;
    const show = shownBy(response.request());
    return show.kind === 'mean' && show.by?.length === 0;
  });
  const byMenu = trialPopup(page).getByRole('group', { name: 'By', exact: true });
  await trialPicker(page).click();
  for (const { id } of options.by) await byMenu.getByRole('checkbox', { name: variableLabels.get(id)!, exact: true }).click();
  const pooledMean = meanOf(await replayOf(await pooled));
  expect(shown.map(({ kind }) => kind), 'Each By change reads only the Mean').toEqual(options.by.map(() => 'mean'));
  expect(pooledMean.conditions).toHaveLength(1);
  await expect(scene(page).locator('[data-scene-mean]')).toHaveCount(meanPathCount(pooledMean));

  await expect(byMenu).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(byMenu).toBeHidden();
  await expect(footer(page).getByRole('combobox', { name: 'Align', exact: true })).toHaveCount(0);
  await page.setViewportSize({ width: 900, height: 800 });
  await expect.poll(() => clock.evaluate((group) => [...group.querySelectorAll('*')]
    .filter((node) => node.getBoundingClientRect().right > group.closest('footer')!.getBoundingClientRect().right + 0.5).length)).toBe(0);
  const track = (await clock.locator('[data-clock-track]').boundingBox())!;
  const middle = track.y + track.height / 2;
  for (const button of await footer(page).getByRole('button').all()) {
    const { y, height } = (await button.boundingBox())!;
    expect(middle).toBeGreaterThan(y);
    expect(middle).toBeLessThan(y + height);
  }
});

// Catches a figure pane that draws its saved product under Mean, or asks for a Mean other than the clock's, a By menu
// that closes, or that Escape leaves open, while the figure is drawn again, a clock whose span is not the figure's
// aligned data, and a hover label whose text is hard to read on its box.
test('under Mean a figure draws the Service\'s Mean rendering for the clock\'s By and Align', { tag: '@round' }, async ({ page, studio }) => {
  const projectId = await doneEvaluationScene(page, studio.home, 'seed-mean-figure', 'figure-mean', ['analyze']);
  const epochLabels = await taskLabels(page, projectId, 'epochs');
  await footer(page).getByRole('button', { name: 'Shelf', exact: true }).click();
  const shelf = page.getByRole('region', { name: 'Shelf', exact: true });
  const rows = shelf.locator('[data-shelf-rows] > [role="group"]');
  await expect(rows).not.toHaveCount(0);
  const oneTrialRows = await rows.evaluateAll((groups) => groups.map((group) => group.getAttribute('aria-label')));
  expect(oneTrialRows.length).toBeGreaterThan(1);
  const opened = meanReply(page, null);
  await showTrials(page, 'Mean');
  const epoch = (await opened).reply.mean_options.align.at(-1)!;
  const aligned = meanReply(page, epoch.id);
  await alignMean(page, epochLabels.get(epoch.id)!);
  await aligned;

  const meanFigure = page.waitForResponse((response) => new URL(response.url()).pathname.endsWith('/figures/mean'));
  await mapStep(page, 'analyze').click();
  await tab(page, 'Figures').click();
  const figures = page.getByRole('tabpanel', { name: 'Figures', exact: true });
  await figures.getByRole('button', { name: 'By trial', exact: true }).click();
  const response = await meanFigure;
  expect(response.status(), await response.text()).toBe(200);
  expect(response.request().postDataJSON()).toMatchObject({ mean: { by: null, align: epoch.id } });
  const product = await response.json() as { data: unknown[] };
  await expect(figures.locator('g.scatterlayer g.trace')).toHaveCount(product.data.length);

  // Pooled, the trials whose epochs start at different times share one condition, whose mean covers only their
  // common time; the clock still spans every trial the figure draws.
  const byMenu = trialPopup(page).getByRole('group', { name: 'By', exact: true });
  await trialPicker(page).click();
  await expect(byMenu.getByRole('checkbox').first()).toBeVisible();
  let pooled: Awaited<typeof meanFigure> | undefined;
  for (const item of await byMenu.getByRole('checkbox').all()) {
    const redrawn = page.waitForResponse((response) => new URL(response.url()).pathname.endsWith('/figures/mean'));
    await item.click();
    pooled = await redrawn;
  }
  expect(pooled!.request().postDataJSON()).toMatchObject({ mean: { by: [], align: epoch.id } });
  await expect(byMenu).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(byMenu).toBeHidden();
  const times = (await pooled!.json() as { data: { x: number[] }[] }).data.flatMap(({ x }) => x);
  const slider = footer(page).getByRole('slider', { name: 'Playback Position' });
  await expect.poll(async () => Number(await slider.getAttribute('min'))).toBeCloseTo(Math.min(...times), 6);
  expect(Number(await slider.getAttribute('max'))).toBeCloseTo(Math.max(...times), 6);

  const plot = figures.locator('.js-plotly-plot');
  const centre = await plot.evaluate((node) => {
    const layout = (node as Element & { _fullLayout?: Record<'xaxis' | 'yaxis', { _offset: number; _length: number }> })._fullLayout;
    if (!layout) throw new Error('The plot has no layout');
    const { xaxis, yaxis } = layout;
    const box = node.getBoundingClientRect();
    return { x: box.left + xaxis._offset + xaxis._length / 2, y: box.top + yaxis._offset + yaxis._length / 2 };
  });
  await page.mouse.move(centre.x, centre.y);
  await page.mouse.move(centre.x + 4, centre.y);
  const label = plot.locator('.hoverlayer g.hovertext, .hoverlayer g.legend').first();
  await expect(label).toBeVisible();
  const contrast = await label.evaluate((node) => {
    const luminance = (color: string) => {
      const [r, g, b] = color.match(/[\d.]+/g)!.slice(0, 3).map((value) => {
        const channel = Number(value) / 255;
        return channel <= 0.03928 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4;
      });
      return 0.2126 * r + 0.7152 * g + 0.0722 * b;
    };
    const box = node.querySelector('path, rect')!;
    const text = node.querySelector('text')!;
    const [light, dark] = [luminance(getComputedStyle(text).fill), luminance(getComputedStyle(box).fill)].sort((a, b) => b - a);
    return (light + 0.05) / (dark + 0.05);
  });
  expect(contrast).toBeGreaterThan(4.5);
});
