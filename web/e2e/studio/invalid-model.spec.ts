import { expect, test } from './fixtures/studio';
import { objectiveDocumentSchemaId, type StudioProjectSnapshot } from '../../src/generated/studioContracts';
import { enter, mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { pick, reveal } from './fixtures/controls';
import { openView, readSaved, runsTable, tab, windowInspector } from './fixtures/page';
import { mappedStep, payloadOf } from './fixtures/stored';
import { analyzeInputNames } from './fixtures/serviceViews';
import { studioName, studioRunStatus } from '../../src/components/activity/studioVocabulary';

// Catches an invalid Model hiding the steps that read it: the Evaluate's fields and runs vanishing, each bad row's
// problem listed once per row, a listed subject drawing no Checkpoint, an update past a subject's training saved,
// an Objective term's Weight locked while the Model does not build, and an input whose producer cannot run explained by
// a sentence (a raw run key) rather than the Cannot Run mark and its link.
test('keeps the steps that read an invalid Model editable and marks them waiting on it', { tag: '@slow' }, async ({ page, request, studio }) => {
  const project = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.invalid_model', 'seed', studio.home, 'invalid'));
  const path = '/api/projects/' + project;
  const inspector = windowInspector(page);
  const runs = runsTable(page);
  async function edit(action: () => Promise<unknown>) {
    const saving = page.waitForResponse((response) =>
      response.request().method() === 'PATCH' && new URL(response.url()).pathname === path);
    await action();
    const response = await saving;
    expect(response.ok(), await response.text()).toBe(true);
    return await response.json() as StudioProjectSnapshot;
  }
  /** The runs the Evaluate's subject reads, entry by entry, as the window map gives them. */
  const subjects = async ({ revision }: StudioProjectSnapshot) => (await mappedStep(request, path, revision, 'conditions')).inputs
    .filter(({ id }) => id === 'subject' || id.startsWith('subject.'))
    .map(({ source_step_id, checkpoint }) => ({ source_step_id, checkpoint }));

  await page.goto('/?project=' + encodeURIComponent(project), { waitUntil: 'domcontentloaded' });
  await mapStep(page, 'conditions').click();
  await tab(page, 'runs').click();
  await reveal(page, 'inspector');
  await expect(inspector.getByRole('combobox', { name: studioName('runs'), exact: true })).toBeVisible();
  await expect(inspector.getByRole('combobox', { name: studioName('checkpoint'), exact: true })).toHaveText(studioName('lastCheckpoint'));
  await expect(inspector.getByRole('combobox', { name: studioName('trials'), exact: true })).toBeVisible();
  await expect(runs.getByRole('row')).toHaveCount(3);
  await expect(runs.getByText(studioRunStatus('cannot_run'), { exact: true })).toHaveCount(2);
  const subjectRow = inspector.getByRole('list', { name: studioName('subject'), exact: true }).getByRole('listitem');
  await expect(subjectRow.getByRole('img', { name: studioRunStatus('cannot_run'), exact: true })).toBeVisible();
  await expect(subjectRow.getByRole('button', { name: studioName('train'), exact: true })).toBeVisible();
  await expect(inspector.getByRole('alert')).toHaveCount(0);

  await page.getByRole('button', { name: /^Problems/ }).click();
  const problems = page.getByRole('dialog', { name: studioName('problems'), exact: true });
  await expect(problems.getByRole('listitem')).toHaveCount(2);
  await expect(problems.getByRole('heading', { name: 'Reach model', exact: true })).toBeVisible();
  for (const component of ['feedbax.equinox.Linear', 'feedbax.Conv2d']) {
    await expect(problems.getByRole('listitem').filter({ hasText: component })).toContainText('Train · 2 runs');
  }
  await page.keyboard.press('Escape');

  await runs.getByRole('button', { name: /^Train · / }).first().click();
  await expect(mapStep(page, 'train')).toHaveAttribute('aria-pressed', 'true');

  await mapStep(page, 'conditions').click();
  // Add makes an empty row and writes nothing; the step chosen in that row is the write.
  const writes: string[] = [];
  page.on('request', (sent) => { if (sent.method() === 'PATCH' && new URL(sent.url()).pathname === path) writes.push(sent.url()); });
  const before = (await readSaved(request, path)).revision;
  const subject = inspector.getByRole('list', { name: studioName('subject'), exact: true });
  await inspector.getByRole('button', { name: 'Add Subject', exact: true }).click();
  const empty = subject.getByRole('combobox', { name: studioName('subject'), exact: true }).last();
  await expect(subject.getByRole('listitem')).toHaveCount(2);
  await expect(empty).toHaveText('—');
  await expect.poll(async () => (await readSaved(request, path)).revision).toBe(before);
  expect(writes).toEqual([]);
  const listed = await edit(() => pick(empty, 'Train b'));
  expect((await subjects(listed)).map(({ source_step_id }) => source_step_id)).toEqual(['train', 'train_b']);
  const kind = inspector.getByRole('combobox', { name: studioName('checkpoint'), exact: true });
  await expect(kind).toHaveCount(1);
  await pick(kind, 'At');
  const update = inspector.getByRole('textbox', { name: studioName('update'), exact: true });
  const at = await edit(() => enter(update, '5000'));
  expect(await subjects(at)).toEqual([
    { source_step_id: 'train', checkpoint: { at: 5000 } }, { source_step_id: 'train_b', checkpoint: { at: 5000 } },
  ]);
  // A checkpoint outside the range every subject run has saves, with its reason on the field; a fresh Train's range
  // starts at its starting state, update 0.
  for (const [value, reason] of [[9000, 'Train b · 0 to 8000'], [0, undefined]] as const) {
    const saved = await edit(async () => {
      await update.fill(String(value));
      await update.press('Enter');
    });
    expect(await subjects(saved)).toEqual([
      { source_step_id: 'train', checkpoint: { at: value } }, { source_step_id: 'train_b', checkpoint: { at: value } },
    ]);
    const problem = update.locator('..').getByRole('img', { name: studioName('problem'), exact: true });
    if (reason) {
      await expect(update).toHaveAccessibleDescription(new RegExp(reason));
      await expect(problem).toBeVisible();
    } else {
      await expect(problem).toHaveCount(0);
    }
  }

  const inputNames = analyzeInputNames(page);
  await mapStep(page, 'analyze').click();
  await openView(page, 'analysis');
  const { states: statesName } = await inputNames;
  await page.getByRole('tabpanel', { name: studioName('analysis'), exact: true }).getByRole('group', { name: `Select ${statesName}`, exact: true }).click();
  const states = inspector.getByRole('list', { name: 'States', exact: true }).getByRole('listitem');
  await expect(states.getByRole('img', { name: studioRunStatus('cannot_run'), exact: true })).toBeVisible();
  await states.getByRole('button', { name: /^Conditions/ }).click();
  await expect(mapStep(page, 'conditions')).toHaveAttribute('aria-pressed', 'true');

  await mapStep(page, 'train').click();
  await tab(page, 'objective').click();
  const objective = page.getByRole('tabpanel', { name: studioName('objective'), exact: true });
  const weight = objective.getByRole('textbox', { name: studioName('weight'), exact: true }).first();
  const weighted = await edit(async () => {
    await enter(weight, '3');
    await page.getByRole('menu', { name: studioName('applyTo'), exact: true }).getByRole('menuitem', { name: 'All 2 Steps', exact: true }).click();
  });
  expect(Object.values(payloadOf(weighted, 'objective', objectiveDocumentSchemaId).terms ?? {})).toHaveLength(1);
  await page.reload();
  await mapStep(page, 'train').click();
  await tab(page, 'objective').click();
  await expect(objective.getByRole('textbox', { name: studioName('weight'), exact: true }).first()).toHaveValue('3');
});
