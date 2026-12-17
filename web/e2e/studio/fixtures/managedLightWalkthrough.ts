import { expect, type APIRequestContext, type Page } from '@playwright/test';
import type {
  StudioJobSubmission, StudioProjectMembers, StudioProjectSnapshot,
  StudioSavedTrainKey, StudioSavedTrainRuns,
} from '../../../src/generated/studioContracts';
import { authorLearningRateSweep, chooseSweepValue, mapStep, runName, shownRunLabel, mapCard } from './canonicalTrain';
import { openView, palette } from './page';
import { activate, activateMenuItem, chooseOutlineRow, chooseStepKind, createdFiles, number, submitOption } from './studioKeyboard';
import { applyTo, outlineRow, pick } from './controls';
import { mapName } from './members';
import { baseOf, differencesOf, documentKeys, storedStep, submittedFor, trainField, trainPlan } from './stored';
import { metricPlot } from './metricPlot';
import { studioName, studioRunStatus } from '../../../src/components/activity/studioVocabulary';

type Walkthrough = {
  page: Page;
  request: APIRequestContext;
  projectPath: string;
  attempts(): Promise<string[]>;
};

async function snapshot({ request, projectPath }: Walkthrough) {
  const response = await request.post(projectPath + '/op/readProject', { data: {} });
  expect(response.ok(), await response.text()).toBe(true);
  return await response.json() as StudioProjectSnapshot;
}

async function plan(context: Walkthrough) {
  const { request, projectPath } = context;
  const { revision } = await snapshot(context);
  return await trainPlan(request, projectPath, revision);
}

const pane = (page: Page) => page.getByRole('tabpanel', { name: studioName('runs'), exact: true });
const table = (page: Page) => pane(page).getByRole('table', { name: studioName('runs'), exact: true });
const drawer = (page: Page) => page.getByRole('complementary', { name: studioName('detailsDrawer'), exact: true });
const stepInspector = (page: Page) => page.getByRole('complementary', { name: studioName('windowInspector'), exact: true });
const train = (page: Page) => mapCard(page, 'train');
const variant = (page: Page) => page.getByRole('combobox', { name: studioName('variant'), exact: true });

async function openRuns(page: Page, step: string) {
  await activate(page, mapStep(page, step));
  await openView(page, 'runs');
}

export async function selectModelComponent(page: Page, componentId: string) {
  const model = page.getByRole('tabpanel', { name: studioName('model'), exact: true });
  const component = model.locator(`[data-id=${JSON.stringify(componentId)}]`);
  await expect(component).toHaveAttribute('aria-label', /.+/);
  const name = (await component.getAttribute('aria-label'))!;
  if (!await drawer(page).isVisible()) await palette(page, 'showDrawer');
  await chooseOutlineRow(page, outlineRow(page, name), name);
}

function mutation({ page, projectPath }: Walkthrough, method: string, suffix = '') {
  return page.waitForResponse((response) => response.request().method() === method &&
    new URL(response.url()).pathname === projectPath + suffix);
}

export async function authorWalkthroughSweep(context: Walkthrough) {
  const { page } = context;
  await expect(variant(page)).toHaveText('Baseline');
  await openRuns(page, 'train');
  await authorLearningRateSweep(stepInspector(page).getByRole('region', { name: 'Learning Rate field', exact: true }), 'Whole Step');
  const sweepRows = (value: StudioSavedTrainRuns) =>
    value.window_map!.rows.filter(({ key }) => key.variant === 'base' && key.step === 'train');
  await expect.poll(async () => sweepRows(await plan(context)).map(({ coordinates }) => coordinates['learning-rate']?.value))
    .toEqual([0.001, 0.002, 0.003]);
  return (await plan(context)).rows.filter(({ key }) => key.variant === 'base' && key.step === 'train');
}

export async function verifyWalkthroughVariant(context: Walkthrough, plantId: string) {
  const { page, attempts } = context;
  const scoped = (value: StudioSavedTrainRuns, name: string) => {
    const window = value.window_map!;
    const requests = window.requests!.filter(({ key }) => key.variant === name);
    const current = [
      ...value.rows.filter(({ key }) => key.variant === name).map(({ result }) => result),
      ...window.evaluations!.filter(({ key }) => key.variant === name).map(({ result }) => result),
      ...window.analysis_elements!.filter(({ key }) => key.variant === name)
        .flatMap(({ requests }) => requests.map(({ result }) => result)),
      ...window.rows.filter(({ key }) => key.variant === name && key.step === 'report').map(({ light }) => light?.result),
    ];
    return {
      requests: requests.map(({ key, element, request_id }) => [key.step, key.row, element, request_id]),
      receipts: current.map((result) => result && [result.job_id, result.receipt.manifest_sha256]),
      edges: window.edges.filter(({ to_key }) => to_key.variant === name),
    };
  };
  const original = await plan(context);
  const base = scoped(original, 'base');
  const compare = scoped(original, 'compare');
  expect(compare.receipts).toEqual(base.receipts);
  expect(compare.requests).toEqual(base.requests);
  expect(base.receipts).toHaveLength(9);
  expect(base.receipts.every(Boolean)).toBe(true);
  expect(compare.edges.length).toBeGreaterThan(0);
  expect(compare.edges.every(({ from_key }) => from_key.variant === 'compare')).toBe(true);
  const originalAttempts = await attempts();

  await pick(variant(page), 'Comparison');
  await activate(page, mapStep(page, 'train'));
  await openView(page, 'model');
  await selectModelComponent(page, plantId);
  const mass = page.getByRole('complementary', { name: studioName('windowInspector'), exact: true })
    .getByRole('textbox', { name: 'Mass', exact: true });
  await expect(mass).toBeEditable();
  const saved = mutation(context, 'PATCH');
  await number(page, mass, '3');
  const response = await saved;
  expect(response.ok(), await response.text()).toBe(true);
  expect(response.request().postDataJSON().address).toEqual({ kind: 'variant', id: 'compare' });
  const changed = await plan(context);
  expect(scoped(changed, 'base')).toEqual(base);
  const delta = scoped(changed, 'compare');
  expect(delta.edges).toEqual(compare.edges);
  expect(delta.requests.map((entry) => entry.slice(0, 3))).toEqual(compare.requests.map((entry) => entry.slice(0, 3)));
  for (const [index, request] of delta.requests.entries()) expect(request[3]).not.toBe(compare.requests[index][3]);
  expect(delta.receipts.every((receipt) => receipt == null)).toBe(true);
  expect(await attempts()).toEqual(originalAttempts);
  await page.reload();
  await expect(variant(page)).toHaveText('Baseline');
  expect(scoped(await plan(context), 'compare')).toEqual(delta);
}

export async function verifyWalkthroughSuccessors(context: Walkthrough, pairedStep: string) {
  const { page, attempts } = context;
  const stepRows = (value: StudioSavedTrainRuns, step: string) =>
    value.rows.filter(({ key }) => key.variant === 'base' && key.step === step);
  const evaluationRows = (value: StudioSavedTrainRuns, step: string) =>
    value.window_map!.evaluations!.filter(({ key }) => key.variant === 'base' && key.step === step);
  const prefix = stepRows(await plan(context), 'train');
  const sourceUpdates = prefix[0].result!.progress!.completed;
  expect(prefix.slice(0, 2).map(({ result }) => result?.progress?.completed)).toEqual([sourceUpdates, sourceUpdates]);
  const additionalUpdates = 4;
  const childUpdates = sourceUpdates + additionalUpdates;
  const subsetStep = pairedStep === 'evaluate' ? 'evaluate-2' : 'evaluate';
  const outline = page.getByRole('complementary', { name: studioName('mapDrawer'), exact: true });
  const inspector = stepInspector(page);
  const used = inspector.getByRole('button', { name: /^Select Used By / });
  const sourceRow = (index: number) => table(page).getByRole('button', { name: runName(shownRunLabel(prefix[index])) });

  async function selectTwo() {
    await openRuns(page, 'train');
    await activate(page, sourceRow(0));
    await activate(page, sourceRow(1), 'Shift+Enter');
    await expect(train(page).locator('[data-result-run][aria-pressed="true"]')).toHaveCount(2);
  }

  async function addSuccessor(kind: 'Train' | 'Evaluate', id: string, producer = 'train') {
    const saved = page.waitForResponse((response) => response.request().method() === 'POST' &&
      new URL(response.url()).pathname === context.projectPath + '/op/createProjectFiles' && createdFiles(response.request()).some((file) => file.id === id));
    const card = mapCard(page, producer);
    await activate(page, card.locator('button[data-command-id="newStep"]'));
    await chooseStepKind(page, kind, true);
    const response = await saved;
    expect(response.status(), await response.text()).toBe(201);
    await expect(mapStep(page, id)).toHaveAttribute('aria-pressed', 'true');
    return await response.json() as StudioProjectMembers;
  }

  async function runSelected(keys: StudioSavedTrainKey[], done: StudioSavedTrainKey[] = []) {
    const admitted = mutation(context, 'POST', '/train-runs');
    await palette(page, 'run');
    const response = await admitted;
    expect(response.status(), await response.text()).toBe(202);
    expect(response.request().postDataJSON().run_keys).toEqual([...done, ...keys]);
    const items = submittedFor((await response.json() as StudioJobSubmission).items, keys[0].step);
    expect(items.map(({ disposition }) => disposition)).toEqual([
      ...done.map(() => 'reused'), ...keys.map(() => 'admitted'),
    ]);
    return items.filter(({ disposition }) => disposition === 'admitted').map(({ job_id }) => job_id!);
  }

  await openRuns(page, 'train');
  if (!await outline.isVisible()) await palette(page, 'showSteps');
  await activate(page, sourceRow(2));
  await expect(used).toHaveCount(0);
  await expect(mapCard(page, 'report')).not.toHaveAttribute('data-map-related', /.+/);
  await activate(page, sourceRow(0));
  if (!await inspector.isVisible()) await palette(page, 'showInspector');
  // The inspector is titled by the run's step and its sweep values.
  expect(prefix[0].label).toBe('Learning Rate 0.001');
  await expect(inspector.getByRole('heading', { name: 'Train · Learning Rate 0.001', exact: true })).toBeVisible();
  for (const [step, count] of [[pairedStep, '2 of 2'], ['analyze', '1 of 1'], ['report', '1 of 1']]) {
    const name = await mapName(page, step);
    await expect(used.filter({ hasText: name })).toHaveCount(1);
    const row = outline.getByRole('treeitem').and(outline.locator(`[data-node="${step}"]`));
    await expect(row).toContainText(name);
    await expect(row).toHaveAccessibleDescription(count);
    await expect(mapStep(page, step)).toHaveAccessibleDescription(new RegExp(count));
  }

  await selectTwo();
  await addSuccessor('Evaluate', subsetStep);
  const rule = stepInspector(page).getByRole('combobox', { name: studioName('runs'), exact: true });
  const ruleRow = rule.locator('..');
  await expect(ruleRow).toContainText('2/3');
  const subsetPlan = await plan(context);
  const partial = evaluationRows(subsetPlan, subsetStep);
  const nominal = evaluationRows(subsetPlan, pairedStep)[0];
  expect(partial.map(({ status }) => status)).toEqual(['succeeded', 'not_run']);
  expect(nominal.result?.job_id).toBeDefined();
  expect(partial[0].request_id).toBe(nominal.request_id);
  expect(partial[0].result).toEqual(nominal.result);
  const beforeSubset = await attempts();
  const admitted = await runSelected([partial[1].key], [partial[0].key]);
  await expect(table(page).getByText(studioRunStatus('succeeded'), { exact: true })).toHaveCount(2, { timeout: 24_000 });
  const settled = evaluationRows(await plan(context), subsetStep);
  const beforeWidening = await attempts();
  expect(beforeWidening).toEqual([...beforeSubset, ...admitted].sort());
  await rule.click({ button: 'right' });
  await page.getByRole('menuitem', { name: studioName('pickRuns'), exact: true }).click();
  for (const value of ['0.001', '0.002', '0.003']) await chooseSweepValue(mapCard(page, 'train'), 'Learning Rate', value);
  await expect(ruleRow).toContainText('3/3');
  const edited = mutation(context, 'PATCH');
  await page.keyboard.press('Enter');
  expect((await edited).ok()).toBe(true);
  await expect(rule).toHaveValue('');
  const widened = evaluationRows(await plan(context), subsetStep);
  expect(widened.slice(0, 2)).toEqual(settled);
  expect(widened).toHaveLength(3);
  const extra = await runSelected([widened[2].key], settled.map(({ key }) => key));
  await expect(table(page).getByText(studioRunStatus('succeeded'), { exact: true })).toHaveCount(3, { timeout: 24_000 });
  expect(await attempts()).toEqual([...beforeWidening, ...extra].sort());

  await selectTwo();
  const child = 'train-2';
  const continued = await addSuccessor('Train', child);
  expect(storedStep(continued, child)?.kind).toBe('train');

  async function saveWholeStep() {
    const option = applyTo(page).getByRole('menuitem', { name: 'Whole Step', exact: true });
    await expect(option).toBeEnabled();
    const [saved] = await Promise.all([mutation(context, 'PATCH'), activateMenuItem(page, option)]);
    expect(saved.ok(), await saved.text()).toBe(true);
    return saved;
  }

  const carryover = stepInspector(page).getByRole('combobox', { name: 'Checkpoint carryover', exact: true });
  await submitOption(page, carryover, 'Carry training state');
  const carried = await saveWholeStep();
  expect(carried.request().postDataJSON().address).toEqual({ kind: 'step', id: child });
  await expect(carryover).toHaveText('Carry training state');
  const batchCount = stepInspector(page).getByRole('textbox', { name: studioName('batches'), exact: true });
  await expect(batchCount).toBeEditable();
  await number(page, batchCount, String(additionalUpdates));
  const changed = await saveWholeStep();
  // The child reads its parent's training document, so its own Batches is a document based on that one.
  const batched = await changed.json() as StudioProjectSnapshot;
  const based = documentKeys(batched).filter((key) => baseOf(batched, key) === 'training');
  expect(based).toHaveLength(1);
  expect(differencesOf(batched, based[0]!)).toHaveLength(1);
  expect(String(await trainField(context.request, context.projectPath, child, 'Batches'))).toBe(String(additionalUpdates));
  const beforeChildren = await attempts();
  const planned = stepRows(await plan(context), child);
  expect(planned.map(({ key }) => key.row)).toEqual(prefix.slice(0, 2).map(({ key }) => key.row));
  const successors = await runSelected(planned.map(({ key }) => key));
  await expect(table(page).getByText(studioRunStatus('succeeded'), { exact: true })).toHaveCount(2, { timeout: 28_000 });
  expect(await attempts()).toEqual([...beforeChildren, ...successors].sort());
  await page.reload();
  await openRuns(page, child);
  const after = await plan(context);
  expect(stepRows(after, 'train')).toEqual(prefix);
  expect(evaluationRows(after, subsetStep).slice(0, 2)).toEqual(settled);
  const children = stepRows(after, child);
  for (const [index, row] of children.entries()) {
    const producer = prefix[index];
    expect(after.window_map?.edges).toContainEqual({ from_key: producer.key, to_key: row.key });
    expect(row.attempts).toEqual([expect.objectContaining({
      job_id: successors[index],
      checkpoint_source: {
        job_id: producer.result?.job_id, request_id: producer.request_id, completed_updates: sourceUpdates,
      },
      progress: { fraction: 1, completed: childUpdates, total: childUpdates },
    })]);
    await activate(page, table(page).getByRole('button', { name: runName(shownRunLabel(producer)) }));
    if (index === 0) {
      await palette(page, 'splitDetails');
      await openView(page, 'results');
    }
    const results = page.locator('[data-slot="secondary"]').getByRole('region', { name: studioName('results'), exact: true }).last();
    await expect(metricPlot(results, 'train_loss').getByRole('img').locator('polyline')).toHaveCount(1);
    await expect(results.getByRole('list', { name: studioName('trainSteps') }).getByRole('listitem')).toHaveText([
      `${await mapName(page, 'train')} 1–${sourceUpdates}`, `${await mapName(page, child)} ${sourceUpdates + 1}–${childUpdates}`,
    ]);
  }

  async function openFocusedRuns(step: string) {
    await activate(page, mapStep(page, step));
    await palette(page, 'runs');
    const focusedTable = pane(page).and(page.locator('[data-focused]')).getByRole('table', { name: studioName('runs'), exact: true });
    await expect(focusedTable).toBeVisible();
    return focusedTable;
  }

  const producer = children[0];
  const producerTable = await openFocusedRuns(child);
  await activate(page, producerTable.getByRole('rowheader', { name: runName(shownRunLabel(producer)) }).getByRole('button'));
  const nested = 'train-3';
  await addSuccessor('Train', nested, child);
  const nestedTable = await openFocusedRuns(nested);
  const targets = stepRows(await plan(context), nested);
  expect(targets).toHaveLength(1);
  const [target] = targets;
  const [initialized] = await runSelected([target.key]);
  await expect(nestedTable.getByText(studioRunStatus('succeeded'), { exact: true })).toHaveCount(1, { timeout: 24_000 });
  const [{ result, attempts: nestedAttempts }] = stepRows(await plan(context), nested);
  expect(result?.job_id).toBe(initialized);
  expect(result?.request_id).toBe(target.request_id);
  expect(result?.progress).toEqual({ fraction: 1, completed: additionalUpdates, total: additionalUpdates });
  const attempt = nestedAttempts.find(({ job_id }) => job_id === initialized);
  expect(attempt?.successful_receipt).toBeTruthy();
  expect(attempt?.successful_receipt).toEqual(result?.receipt);
  expect(attempt?.checkpoint_source).toEqual({
    job_id: producer.result!.job_id, request_id: producer.request_id, completed_updates: childUpdates,
  });
}
