import { expect, jobTimeout, test } from './fixtures/studio';
import { type Page } from '@playwright/test';
import { modelDocumentSchemaId, objectiveDocumentSchemaId, taskDocumentSchemaId, firstTrainTask, type StudioTrainAuthoring, type StudioActivityJob, type StudioJobSubmission, type StudioProjectMembers, type StudioProjectSnapshot, type StudioSavedTrainKey, type StudioSavedTrainRuns, type StoredTaskDocument } from '../../src/generated/studioContracts';
import { replayOf } from './fixtures/replay';
import { drawnRunLabel, fixture, mapStep, runName, runProjectFixture, seedManagedProject, sweepLabel, mapCard, stepTrials } from './fixtures/canonicalTrain';
import { runPythonProcess } from './fixtures/python';
import { authorFirstTrain } from './fixtures/firstTrainAuthoring';
import { palette, post, readSaved, runsPanel, runsTable, tab, windowInspector } from './fixtures/page';
import { activate, activateMenuItem, chooseOutlineRow, chooseStepKind, number, tabTo } from './fixtures/studioKeyboard';
import { expectVisibleFocus, scanStudio } from './fixtures/studioAccessibility';
import { outlineRow } from './fixtures/controls';
import { thirdModel } from './fixtures/seeds/projectWindowKeyboard';
import { documentKeys, mappedStep, payloadOf, stepDocuments, stepKeys, submittedFor, trainPlan } from './fixtures/stored';
import { metricPlot } from './fixtures/metricPlot';
import { activityJob } from './fixtures/members';
import { studioName, studioRunStatus } from '../../src/components/activity/studioVocabulary';

/** A Task payload without its links, as a new step seeds it. */
const unlinked = ({ links: _links, ...rest }: StoredTaskDocument) => rest;

/** The Task a new first Train step seeds. */
const firstTask = () => {
  if (!('payload' in firstTrainTask)) throw new Error('The first Train Task is based');
  return firstTrainTask.payload as StoredTaskDocument;
};

const region = (page: Page, id: string) => page.locator(`[data-studio-focus-region="${id}"]:visible`);
const command = (page: Page, id: string) => page.locator(`button[data-command-id="${id}"]:visible`).first();

test('an empty saved project starts its first Train by pointer', async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, []);
  expect(stepKeys(snapshot)).toEqual([]);
  expect(documentKeys(snapshot)).toEqual([]);
  await page.goto(`/?project=${snapshot.project_id}`);

  const add = page.getByRole('button', { name: studioName('newStep'), exact: true });
  await expect(add).toBeEnabled();
  await add.click();
  const chooser = page.getByRole('menu');
  const train = chooser.getByRole('menuitem', { name: studioName('train'), exact: true });
  await expect(chooser.getByRole('menuitem')).toHaveText(['Train', 'Synthesize', 'Evaluate', 'Analyze', 'Report']);
  await expect(chooser.getByRole('menuitem', { name: studioName('evaluate'), exact: true })).toHaveAttribute('aria-disabled', 'true');
  const replayPath = `${projectPath}/op/replayProject`;
  const creation = post(page, `${projectPath}/op/createProjectFiles`);
  await train.click();
  const created = await creation;
  expect(created.ok(), await created.text()).toBe(true);
  const saved = await readSaved(request, projectPath);
  expect(stepKeys(saved)).toEqual(['train']);
  expect(await stepDocuments(request, projectPath, saved.revision, 'train')).toMatchObject({
    model: 'model', task: 'simple-reaches', objective: 'objective', training_config: 'training',
  });
  expect(documentKeys(saved).sort()).toEqual(['model', 'objective', 'simple-reaches', 'training']);
  payloadOf(saved, 'model', modelDocumentSchemaId);
  payloadOf(saved, 'objective', objectiveDocumentSchemaId);
  const task = payloadOf(saved, 'simple-reaches', taskDocumentSchemaId);
  expect(task).toMatchObject(unlinked(firstTask()));
  expect(task.links ?? {}).toEqual({});

  const model = page.getByRole('tabpanel', { name: studioName('model'), exact: true });
  await expect(chooser).toBeHidden();
  await expect(model).toBeFocused();
  await expect(model.locator('.react-flow')).toBeVisible();
  await expect(model.locator('[data-boundary="true"]')).toHaveCount(2);
  await expect(model.getByRole('button', { name: 'Model Document Model', exact: true })).toBeVisible();
  const card = mapCard(page, 'train');
  await expect(card.locator('[data-status-mark="cannot_run"]').first()).toBeVisible();

  const undo = post(page, replayPath);
  await page.keyboard.press('Meta+Z');
  const undone = await undo;
  expect(undone.ok(), await undone.text()).toBe(true);
  expect((await readSaved(request, projectPath)).file_revisions).toEqual(snapshot.file_revisions);
  await expect(mapStep(page, 'train')).toHaveCount(0);
  await expect(add).toBeEnabled();

  const redo = post(page, replayPath);
  await page.keyboard.press('Meta+Shift+Z');
  const redone = await redo;
  expect(redone.ok(), await redone.text()).toBe(true);
  expect((await readSaved(request, projectPath)).file_revisions).toEqual(saved.file_revisions);
  await mapStep(page, 'train').click();

  async function readPlan(revision: string) {
    return await trainPlan(request, projectPath, revision);
  }
  const plan = await readPlan(saved.revision);
  expect(plan.rows).toHaveLength(1);
  const [run] = plan.rows;
  expect(run).toMatchObject({ key: { step: 'train', row: 'default' }, status: 'cannot_run', attempts: [] });
  expect(plan.window_map?.rows.map(({ key }) => key)).toEqual([run.key]);
  expect(plan.window_map?.problems).toMatchObject([
    { code: 'model_has_no_components', at: { path: '/trial_documents/model/interior/components', part: { document: 'model' } } },
  ]);
  const refused = await request.post(`${projectPath}/train-runs`, {
    data: { revision: saved.revision, run_keys: [run.key], token: crypto.randomUUID() },
  });
  expect(refused.status(), await refused.text()).toBe(202);
  expect((await refused.json() as StudioJobSubmission).items).toMatchObject([{ disposition: 'rejected' }]);

  await tab(page, 'runs').click();
  await expect(windowInspector(page)
    .getByRole('textbox', { name: studioName('batches'), exact: true })).toBeEnabled();
  const current = await readSaved(request, projectPath);

  await page.reload();
  await expect(page).toHaveURL(new RegExp(`[?&]project=${snapshot.project_id}(?:&|$)`));
  await mapStep(page, 'train').click();
  await tab(page, 'model').click();
  await expect(model.locator('.react-flow')).toBeVisible();
  await expect(model.getByRole('button', { name: 'Model Document Model', exact: true })).toBeVisible();
  await expect(card.locator('[data-status-mark="cannot_run"]').first()).toBeVisible();
  const persisted = await readSaved(request, projectPath);
  expect(persisted).toMatchObject({ project_id: snapshot.project_id, revision: current.revision, project: current.project });
  const reopened = await readPlan(persisted.revision);
  expect(reopened.rows).toMatchObject([{ key: run.key, status: 'cannot_run', attempts: [] }]);
  expect(reopened.window_map?.problems).toMatchObject([
    { code: 'model_has_no_components', at: { path: '/trial_documents/model/interior/components', part: { document: 'model' } } },
  ]);
});

test('authors, checkpoint-resumes and evaluates a subset from one fresh managed project', { tag: '@jobs' }, async ({ page, request, studio }, info) => {
  const totalUpdates = 2400;
  const home = studio.home;
  const { saved, projectPath, savedProject, plan } = await authorFirstTrain(page, request, totalUpdates);
  const runsPath = projectPath + '/train-runs';
  const runs = runsPanel(page);
  const train = mapCard(page, 'train');
  const rate = page.getByRole('region', { name: 'Learning Rate field', exact: true });
  await activate(page, rate.getByRole('button', { name: 'Learning Rate kind: Value', exact: true }));
  await activateMenuItem(page, page.getByRole('menuitemradio', { name: studioName('sweep'), exact: true }));
  const rateText = rate.getByRole('textbox', { name: 'Learning Rate Value', exact: true });
  await expect(rateText).toBeFocused();
  await number(page, rateText, '0.001, 0.002, 0.003');
  await expect(rate.getByText('0.003', { exact: true })).toBeVisible();
  const swept = await savedProject();
  const sourceRows = (await plan(swept.revision)).window_map!.rows.filter(({ key }) => key.step === 'train');
  expect(sourceRows.map(({ coordinates }) => coordinates['learning-rate'].value)).toEqual([0.001, 0.002, 0.003]);
  const [selected] = sourceRows;
  await page.keyboard.press('Control+Meta+2');
  await activate(page, sweepLabel(train, 'Learning Rate'));
  const slow = page.getByRole('menuitem', { name: '0.001', exact: true });
  await activateMenuItem(page, slow);
  await expect(train.locator('.studio-map-run-mark[aria-pressed="true"]')).toHaveCount(1);

  async function submit(keys: StudioSavedTrainKey[], revision: string) {
    const response = post(page, runsPath);
    await palette(page, 'run');
    const admitted = await response;
    expect(admitted.status(), await admitted.text()).toBe(202);
    expect(admitted.request().postDataJSON()).toMatchObject({ revision, run_keys: keys });
    const submission: StudioJobSubmission = await admitted.json();
    expect(submission.project_id).toBe(saved.project_id);
    const [{ step }] = keys;
    const items = submittedFor(submission.items, step);
    expect(items).toMatchObject(keys.map(() => ({ disposition: 'admitted', job_id: expect.any(String) })));
    return items;
  }

  const results = page.getByRole('tabpanel', { name: studioName('results'), exact: true });
  await page.keyboard.press('Meta+1');
  const trainTable = runs.getByRole('table', { name: studioName('runs'), exact: true });
  const producerButton = trainTable.getByRole('row').filter({
    has: page.getByRole('cell', { name: '0.001', exact: true }),
  }).getByRole('button');
  await activate(page, producerButton);
  const [initial] = await submit([selected.key], swept.revision);
  await expect(runs.getByRole('button', { name: studioName('openRun'), exact: true })).toBeEnabled();
  await palette(page, 'openRun');
  const loss = metricPlot(results, 'train_loss').getByRole('img');
  await expect(loss.locator(`path[data-attempt="${initial.job_id}"]`)).toBeAttached({ timeout: jobTimeout });
  const stopping = post(page, '/api/jobs/stop');
  await page.keyboard.press('Meta+Period');
  const stop = await stopping;
  expect(stop.status(), await stop.text()).toBe(202);
  expect(stop.request().postDataJSON()).toEqual({ job_ids: [initial.job_id], mode: 'checkpoint' });

  async function readSelected(revision: string) {
    const rows = (await plan(revision)).rows;
    return rows.find(({ key }) => key.step === selected.key.step && key.row === selected.key.row)!;
  }
  await expect.poll(async () => (await readSelected(swept.revision)).status, { timeout: jobTimeout }).toBe('stopped');
  const witness = { module: 'web.e2e.studio.fixtures.managed_lifecycle' };
  const witnessArgs = (action: string, ...args: string[]) => [action, home, saved.project_id, initial.job_id!, ...args];
  const observe = async (action: string, ...args: string[]) =>
    JSON.parse(await runProjectFixture(witness.module, ...witnessArgs(action, ...args)));
  // Restart kills the Host and pings until a replacement answers, and that ping can start the
  // replacement, which must not become a child of the worker's shared fixture runner.
  const paused = JSON.parse(await runPythonProcess(witness, witnessArgs('restart')));
  expect(paused.checkpoint.completed_updates).toBeGreaterThan(0);
  expect(paused.checkpoint.completed_updates).toBeLessThan(totalUpdates);
  expect(paused.new_host).not.toBe(paused.old_host);

  await page.reload();
  await expect(mapStep(page, 'train')).toBeVisible();
  await page.getByRole('button', { name: /^Activity( \d+)?$/ }).click();
  const activity = page.getByRole('region', { name: studioName('activity'), exact: true });
  const resumed = post(page, `/api/projects/${saved.project_id}/jobs/${initial.job_id}/resume`);
  await activityJob(activity, initial.job_id!).getByRole('button', { name: studioName('resume'), exact: true }).click();
  const response = await resumed;
  expect(response.status(), await response.text()).toBe(202);
  const continued: StudioActivityJob = await response.json();
  const producer = (await readSelected(swept.revision)).request_id;
  expect(continued).toMatchObject({ project_id: saved.project_id, request_id: producer, continues: initial.job_id, run_key: initial.run_key });
  expect(continued.job_id).not.toBe(initial.job_id);
  const binding = await observe('resume', continued.job_id);
  expect(binding).toEqual({ host: paused.new_host, checkpoint: paused.checkpoint });
  await expect.poll(async () => (await readSelected(swept.revision)).status, { timeout: jobTimeout }).toBe('succeeded');
  const trained = await readSelected(swept.revision);
  expect(trained.result).toMatchObject({
    job_id: continued.job_id,
    request_id: producer,
    progress: { fraction: 1, completed: totalUpdates, total: totalUpdates },
    receipt: { manifest_sha256: expect.stringMatching(/^[a-f0-9]{64}$/) },
  });
  expect(trained.attempts.map(({ job_id }) => job_id)).toEqual([initial.job_id, continued.job_id]);

  await page.getByRole('button', { name: /^Activity( \d+)?$/ }).click();
  await page.keyboard.press('Control+Meta+2');
  await activate(page, mapStep(page, 'train'));
  await activate(page, sweepLabel(train, 'Learning Rate'));
  await activateMenuItem(page, slow);
  await expect(train.locator('.studio-map-run-mark[aria-pressed="true"]')).toHaveCount(1);
  const creating = post(page, projectPath + '/op/createProjectFiles');
  await activate(page, train.getByRole('button', { name: 'New Step Train', exact: true }));
  await chooseStepKind(page, 'Evaluate', true);
  const createdEvaluate = await creating;
  expect(createdEvaluate.status(), await createdEvaluate.text()).toBe(200);
  const evaluated: StudioProjectMembers = await createdEvaluate.json();
  expect((await mappedStep(request, projectPath, evaluated.revision, 'evaluate')).inputs)
    .toEqual([expect.objectContaining({ id: 'subject', source_step_id: 'train' })]);
  const subject = windowInspector(page).getByRole('list', { name: studioName('subject'), exact: true });
  await expect(subject.getByRole('combobox', { name: studioName('runs'), exact: true })).toHaveValue('');
  await expect(subject).toContainText('1/3');
  const projection = await plan(evaluated.revision);
  const [pending] = projection.window_map!.evaluations!;
  expect(projection.window_map?.evaluations).toHaveLength(1);
  const [evaluation] = await submit([pending.key], evaluated.revision);
  const evaluatedRow = async () => (await plan(evaluated.revision)).window_map!.evaluations![0];
  await expect.poll(async () => (await evaluatedRow()).status, { timeout: jobTimeout }).toBe('succeeded');
  const result = await evaluatedRow();
  expect(result.result).toMatchObject({
    job_id: evaluation.job_id,
    receipt: { manifest_sha256: expect.stringMatching(/^[a-f0-9]{64}$/) },
    checkpoint_source: { job_id: continued.job_id, request_id: producer, completed_updates: totalUpdates },
  });
  const read = await stepTrials(request, projectPath, evaluated.revision, result.key);
  const trials = read.recorded[read.results[result.result!.job_id]];
  const trial = trials[0]?.id;
  expect(trial).toBeTruthy();
  expect(trials).toHaveLength(Object.keys(firstTask().validation_trials ?? {}).length);

  const replaying = post(page, projectPath + '/evaluate-replay');
  await page.reload();
  await activate(page, mapStep(page, 'evaluate'));
  await page.keyboard.press('Meta+1');
    await activate(page, runs.getByRole('table', { name: studioName('runs'), exact: true }).getByRole('button', { name: runName(drawnRunLabel(projection.window_map!, pending.key)) }));
  await expect(runs.getByText(studioRunStatus('succeeded'), { exact: true })).toBeVisible();
  await expect(windowInspector(page)
    .getByRole('button', { name: /^Select Made From / })).toContainText('1 of 3');
  expect(await evaluatedRow()).toEqual(result);
  await info.attach('managed-checkpoint-and-evaluate', {
    body: JSON.stringify({ project: saved.project_id, paused, continued, result }),
    contentType: 'application/json',
  });
  const sceneTab = tab(page, 'scene');
  await expect(sceneTab).toHaveAttribute('aria-keyshortcuts', 'Meta+7');
  await page.keyboard.press('Meta+7');
  const replayed = await replaying;
  await expect(sceneTab).toHaveAttribute('aria-selected', 'true');
  expect(replayed.ok(), await replayed.text()).toBe(true);
  expect(replayed.request().postDataJSON()).toMatchObject({ revision: evaluated.revision, key: result.key, job_id: evaluation.job_id, show: { kind: 'trial', id: trial } });
  const replay = await replayOf(replayed);
  const observed = await observe('result', continued.job_id, evaluated.revision, evaluation.job_id!, trial);
  expect(observed.receipt).toEqual(result.result!.receipt);
  expect(replay.receipt).toEqual(observed.receipt);
  expect(replay.drawn).toMatchObject({ kind: 'trials', trials: [{ id: trial }] });
  expect(replay.drawn).toMatchObject({ trials: [{ states: { [replay.position!]: { samples: observed.samples } } }] });
  expect(observed.samples.length).toBeGreaterThan(1);
  expect(observed.samples.every((sample: number[]) => sample.length === 2 && sample.every(Number.isFinite))).toBe(true);
  await expect(page.getByRole('slider', { name: studioName('playbackPosition') })).toBeVisible();
  await info.attach('authenticated-scene-replay', {
    body: JSON.stringify({ replay, observed }),
    contentType: 'application/json',
  });
});

test('the window commands, tab rail and selection history work without a pointer', { tag: '@slow' }, async ({ page, request }, info) => {
  const { snapshot } = await seedManagedProject(request, await thirdModel());
  await page.goto(`/?project=${snapshot.project_id}`);
  await expect(mapStep(page, 'train')).toBeVisible();
  await page.keyboard.press('F6');
  await expect(region(page, 'top')).toBeFocused();
  await page.keyboard.press('F6');
  await expect(region(page, 'map')).toBeFocused();
  await activate(page, mapStep(page, 'train'));
  await expect(runsTable(page)).toBeVisible();
  await scanStudio(page, info, 'train-runs');
  await activate(page, mapStep(page, 'successor'));
  await activate(page, mapStep(page, 'third'));

  await page.keyboard.press('Meta+BracketLeft');
  await expect(mapStep(page, 'successor')).toHaveAttribute('aria-pressed', 'true');
  await palette(page, 'back');
  await expect(mapStep(page, 'train')).toHaveAttribute('aria-pressed', 'true');
  await page.keyboard.press('Meta+BracketRight');
  await expect(mapStep(page, 'successor')).toHaveAttribute('aria-pressed', 'true');
  await palette(page, 'forward');
  await expect(mapStep(page, 'third')).toHaveAttribute('aria-pressed', 'true');

  await page.keyboard.press('Control+Meta+1');
  await expect(command(page, 'showMap')).toHaveAttribute('aria-pressed', 'true');
  await expect(region(page, 'primary')).toHaveCount(0);
  await palette(page, 'showBoth');
  await expect(command(page, 'showBoth')).toHaveAttribute('aria-pressed', 'true');
  await expect(region(page, 'map')).toBeFocused();
  await page.keyboard.press('Control+Meta+3');
  await expect(command(page, 'showDetails')).toHaveAttribute('aria-pressed', 'true');
  await expect(region(page, 'primary')).toBeFocused();
  await expect(mapStep(page, 'third')).toBeHidden();
  await page.keyboard.press('Control+Meta+2');

  await page.keyboard.press('Control+Meta+S');
  await expect(command(page, 'showSteps')).toHaveAccessibleName(studioName('showSteps'));
  await expect(region(page, 'steps')).toHaveCount(0);
  await page.keyboard.press('Control+Meta+S');
  await expect(command(page, 'showSteps')).toHaveAccessibleName(studioName('hideSteps'));
  await expect(region(page, 'steps')).toBeFocused();

  await page.keyboard.press('F6');
  const tabs = page.getByRole('tablist', { name: studioName('details') });
  await expect(tabs).toHaveAttribute('aria-orientation', 'vertical');
  await expect(tabs.getByRole('tab', { name: studioName('runs'), exact: true })).toBeFocused();
  await page.keyboard.press('ArrowDown');
  const modelTab = tabs.getByRole('tab', { name: studioName('model'), exact: true });
  await expectVisibleFocus(modelTab);
  await expect(modelTab).toHaveAttribute('tabindex', '0');
  await expect(tabs.getByRole('tab', { name: studioName('runs'), exact: true })).toHaveAttribute('tabindex', '-1');
  await expect(page.getByRole('tooltip').locator('.app-hover-tip__name')).toHaveText('Model · ⌘2');
  await expect(modelTab).not.toHaveAttribute('title', /.+/);
  await page.keyboard.press('Enter');
  await expect(modelTab).toHaveAttribute('aria-selected', 'true');
  const modelPanel = page.getByRole('tabpanel', { name: studioName('model'), exact: true });
  await expect(modelPanel).toBeFocused();
  await expect(modelTab).toHaveAttribute('aria-controls', (await modelPanel.getAttribute('id'))!);
  await expect(tabs.getByRole('tab', { name: studioName('runs'), exact: true })).not.toHaveAttribute('aria-controls');

  await page.keyboard.press('Meta+0');
  await expect(region(page, 'drawer')).toHaveCount(0);
  await palette(page, 'showDrawer');
  await expect(region(page, 'drawer')).toBeFocused();
  await chooseOutlineRow(page, outlineRow(page, 'Point mass'), 'Point mass');
  await expect(region(page, 'inspector').getByRole('textbox', { name: 'Mass', exact: true })).toHaveValue('1');
  await page.keyboard.press('Alt+Meta+0');
  await expect(region(page, 'inspector')).toHaveCount(0);
  await page.keyboard.press('Alt+Meta+0');
  await expect(region(page, 'inspector')).toBeFocused();
  await scanStudio(page, info, 'train-model-inspector');
  const trainTab = (name: string) => page.getByRole('tabpanel', { name, exact: true });
  await page.keyboard.press('Meta+3');
  await expect(trainTab('Task').getByRole('button', { name: /^Task Document / })).toBeVisible();
  await scanStudio(page, info, 'train-task');
  await page.keyboard.press('Meta+4');
  await expect(trainTab('Objective').getByRole('table')).toBeVisible();
  await scanStudio(page, info, 'train-objective');
  await page.keyboard.press('Meta+1');
  await expect(region(page, 'inspector').getByRole('textbox', { name: studioName('batches'), exact: true })).toBeVisible();
  await scanStudio(page, info, 'train-runs-inspector');
  await page.keyboard.press('Meta+2');
  await expect(trainTab('Model')).toBeFocused();
  await page.keyboard.press('F6');
  await expect(region(page, 'inspector')).toBeFocused();
  await page.keyboard.press('F6');
  await expect(region(page, 'bottom')).toBeFocused();
  await page.keyboard.press('Shift+F6');
  await expect(region(page, 'inspector')).toBeFocused();

  await page.keyboard.press('Meta+Backslash');
  await expect(region(page, 'secondary')).toBeFocused();
  await expect(page.locator('[data-slot="secondary"]').getByRole('tabpanel', { name: studioName('scene'), exact: true })).toBeVisible();
  await page.keyboard.press('Alt+Meta+Backslash');
  await expect(region(page, 'primary')).toBeFocused();
  await page.setViewportSize({ width: 620, height: 860 });
  await expect(page.locator('.studio-window-slot__strip')).toBeVisible();
  await palette(page, 'switchSlot');
  await expect(region(page, 'secondary')).toBeFocused();
  await palette(page, 'splitDetails', studioName('closeSlot'));
  await expect(region(page, 'secondary')).toHaveCount(0);
  await expect(region(page, 'primary')).toBeFocused();

  await page.keyboard.press('Meta+K');
  const dialog = page.getByRole('dialog', { name: studioName('commandPalette') });
  await expect(dialog.getByRole('combobox')).toBeFocused();
  await expect(dialog).toHaveJSProperty('open', true);
  await command(page, 'activity').evaluate((button) => button.focus());
  await expect(dialog.getByRole('combobox')).toBeFocused();
  await scanStudio(page, info, 'narrow-command-palette');
  await page.keyboard.press('Shift+Tab');
  await expect(dialog.getByRole('combobox')).toBeFocused();
  await page.keyboard.press('Escape');
  await expect(region(page, 'primary')).toBeFocused();

  await palette(page, 'activity');
  const activity = page.getByRole('region', { name: studioName('activity'), exact: true });
  const closeActivity = activity.getByRole('button', { name: studioName('close'), exact: true });
  await expect(closeActivity).toBeFocused();
  await scanStudio(page, info, 'narrow-activity');
  await page.keyboard.press('Meta+K');
  await expect(dialog.getByRole('combobox')).toBeFocused();
  await expect(dialog.locator('[data-command-id="run"], [data-command-id="stop"]')).toHaveCount(0);
  await page.keyboard.press('Escape');
  await expect(closeActivity).toBeFocused();
  await page.keyboard.press('Escape');
  await expect(activity).toBeHidden();
});

test('the keyboard authors, runs and stops a strict checkpoint continuation and follows Results', { tag: '@jobs' }, async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('ordinary-files', '2'));
  const runsPath = `${projectPath}/train-runs`;
  const card = mapCard(page, 'train');
  await page.goto(`/?project=${snapshot.project_id}`);
  await expect(mapStep(page, 'train')).toBeVisible();
  await page.keyboard.press('Meta+1');
  const rate = page.getByRole('region', { name: 'Learning Rate field', exact: true });
  const rateText = rate.getByRole('textbox', { name: 'Learning Rate Value', exact: true });
  await activate(page, rate.getByRole('button', { name: 'Learning Rate kind: Value', exact: true }));
  await activateMenuItem(page, page.getByRole('menuitemradio', { name: studioName('sweep'), exact: true }));
  await expect(rateText).toBeFocused();
  await number(page, rateText, '0.001, 0.002, 0.003');
  await expect(rate.getByText('0.003', { exact: true })).toBeVisible();
  const swept = await readSaved(request, projectPath);
  expect(swept.revision).not.toBe(snapshot.revision);
  await page.reload();
  await expect(mapStep(page, 'train')).toBeVisible();
  await page.keyboard.press('Control+Meta+2');
  const value = (name: string) => page.getByRole('menuitem', { name, exact: true });
  await activate(page, sweepLabel(card, 'Learning Rate'));
  await activateMenuItem(page, value('0.001'));
  await activate(page, sweepLabel(card, 'Learning Rate'));
  await activateMenuItem(page, value('0.003'), 'Shift+Enter');
  await expect(card.locator('.studio-map-run-mark[aria-pressed="true"]')).toHaveCount(2);
  const marks = card.getByRole('grid', { name: studioName('runs') });
  await tabTo(page, marks.getByRole('gridcell').first().getByRole('button'));
  await page.keyboard.press('ArrowRight');
  await expect(marks.getByRole('gridcell').nth(1).getByRole('button')).toBeFocused();

  const prefix = post(page, runsPath);
  await page.keyboard.press('Meta+R');
  const sourceRun = await prefix;
  expect(sourceRun.status(), await sourceRun.text()).toBe(202);
  const sourceKeys = sourceRun.request().postDataJSON().run_keys as StudioSavedTrainRuns['rows'][number]['key'][];
  expect(sourceKeys).toHaveLength(2);
  const producer = submittedFor((await sourceRun.json() as StudioJobSubmission).items, sourceKeys[0].step)[0].job_id;
  await expect(card.locator('[data-status-mark="succeeded"]')).toHaveCount(2, { timeout: jobTimeout });
  await expect(card.locator('[data-status-mark="not_run"]')).toHaveCount(1);

  await expect(card.getByRole('button', { name: 'New Step Train' })).toHaveAttribute('data-command-id', 'newStep');
  const create = post(page, `${projectPath}/op/createProjectFiles`);
  await palette(page, 'newStep');
  const train = page.getByRole('menu').getByRole('menuitem', { name: studioName('train'), exact: true });
  await expect(train).toBeFocused();
  await page.keyboard.press('Enter');
  const created = await create;
  expect(created.status(), await created.text()).toBe(200);
  const authored = await created.json() as StudioProjectMembers;
  const child = 'train-2';
  const plan = await trainPlan(request, projectPath, authored.revision);
  const selected = plan.window_map!.rows.filter(({ key }) => key.step === 'train' && sourceKeys.some(({ row }) => row === key.row));
  expect(selected.map(({ coordinates }) => coordinates['learning-rate'].value)).toEqual([0.001, 0.003]);
  expect(plan.window_map!.steps.find(({ step_id }) => step_id === child)!.inputs)
    .toEqual([expect.objectContaining({ id: 'checkpoint', source_step_id: 'train' })]);
  expect(plan.rows.filter(({ key }) => key.step === child).map(({ key }) => key.row)).toEqual(sourceKeys.map(({ row }) => row));

  const runs = runsPanel(page);
  const inspector = windowInspector(page);
  await expect(inspector.getByRole('combobox', { name: studioName('method'), exact: true })).toBeFocused();
  const batches = inspector.getByRole('textbox', { name: studioName('batches') });
  const childEdit = page.waitForResponse((response) => response.request().method() === 'PATCH' &&
    new URL(response.url()).pathname === projectPath);
  await number(page, batches, '1200');
  const changed = await childEdit;
  expect(changed.ok(), await changed.text()).toBe(true);
  const reviewed = await changed.json() as StudioProjectSnapshot;
  const authoring = await request.post(`${projectPath}/op/readTrainAuthoring`, { data: { step: child, revision: reviewed.revision } });
  expect(authoring.ok(), await authoring.text()).toBe(true);
  expect((await authoring.json() as StudioTrainAuthoring).fields.find(({ label }) => label === 'Batches')?.value).toBe(1200);
  await page.keyboard.press('Meta+1');
  const table = runs.getByRole('table', { name: studioName('runs') });
  const row = table.getByRole('row').filter({ has: page.getByRole('cell', { name: '0.001', exact: true }) }).getByRole('button');
  await activate(page, row);
  await expect(row).toHaveAttribute('aria-current', 'true');
  await expect(runs.getByRole('button', { name: studioName('run'), exact: true })).toBeEnabled();
  const continuation = post(page, runsPath);
  await palette(page, 'run');
  const admitted = await continuation;
  expect(admitted.status(), await admitted.text()).toBe(202);
  expect(admitted.request().postDataJSON().run_keys).toEqual([{ ...sourceKeys[0], step: child }]);
  const job = submittedFor((await admitted.json() as StudioJobSubmission).items, child)[0].job_id!;
  await expect(runs.getByRole('button', { name: studioName('openRun'), exact: true })).toBeEnabled();
  await palette(page, 'openRun');
  const results = page.getByRole('tabpanel', { name: studioName('results'), exact: true });
  await expect(results).toBeFocused();
  await expect(metricPlot(results, 'train_loss').getByRole('img').locator(`path[data-attempt="${job}"]`)).toBeAttached({ timeout: jobTimeout });
  const stopped = post(page, '/api/jobs/stop');
  await page.keyboard.press('Meta+Period');
  const stop = await stopped;
  expect(stop.status(), await stop.text()).toBe(202);
  expect(stop.request().postDataJSON()).toEqual({ job_ids: [job], mode: 'checkpoint' });
  await page.keyboard.press('Meta+1');
  await expect(table.getByText(studioRunStatus('stopped'), { exact: true })).toBeVisible({ timeout: jobTimeout });
  await expect(table.getByRole('row').filter({ hasText: studioRunStatus('stopped') }).getByText(/^[\d,]+ \/ [\d,]+$/)).toBeVisible();
  await expect(table.getByText(studioRunStatus('not_run'), { exact: true })).toBeVisible();
  await page.keyboard.press('Meta+8');
  await expect(results).toBeFocused();
  await expect(metricPlot(results, 'train_loss').getByRole('img')).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(metricPlot(results, 'train_loss').getByRole('img')).toBeHidden();
  await page.keyboard.press('Meta+BracketLeft');
  await expect(metricPlot(results, 'train_loss').getByRole('img')).toBeVisible();

  const saved = await readSaved(request, projectPath);
  const observed = await trainPlan(request, projectPath, saved.revision);
  const stoppedRow = observed.rows.find(({ key }) => key.step === child && key.row === sourceKeys[0].row);
  expect(stoppedRow?.attempts.at(-1)).toMatchObject({
    job_id: job, status: 'stopped', checkpoint_source: { job_id: producer },
  });
  console.info('Keyboard Train witness', JSON.stringify({
    project: saved.project_id, sourceKeys, continuation: stoppedRow?.key, producer, stoppedJob: job,
  }));
});
