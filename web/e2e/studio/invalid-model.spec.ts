import { expect, test } from './fixtures/studio';
import { type Page } from '@playwright/test';
import { objectiveDocumentSchemaId, type StudioProjectSnapshot } from '../../src/generated/studioContracts';
import { enter, mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { pick, reveal } from './fixtures/controls';
import { openView } from './fixtures/studioKeyboard';
import { mappedStep, payloadOf } from './fixtures/stored';
import { analyzeInputNames } from './fixtures/serviceViews';

test.use({ viewport: { width: 1440, height: 900 } });

const tab = (page: Page, name: string) => page.getByRole('tab', { name, exact: true });

// Catches an invalid Model hiding the steps that read it: the Evaluate's fields and runs vanishing, each bad row's
// problem listed once per row, a listed subject drawing no Checkpoint, an update past a subject's training saved,
// an Objective term's Weight locked while the Model does not build, and an input whose producer cannot run explained by
// a sentence (a raw run key) rather than the Cannot Run mark and its link.
test('keeps the steps that read an invalid Model editable and marks them waiting on it', { tag: '@slow' }, async ({ page, request, studio }) => {
  const project = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.invalid_model', 'seed', studio.home, 'invalid'));
  const path = '/api/projects/' + project;
  const inspector = page.getByRole('complementary', { name: 'Inspector', exact: true });
  const runs = page.getByRole('table', { name: 'Runs', exact: true });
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
  await tab(page, 'Runs').click();
  await reveal(page, 'Inspector');
  await expect(inspector.getByRole('combobox', { name: 'Runs', exact: true })).toBeVisible();
  await expect(inspector.getByRole('combobox', { name: 'Checkpoint', exact: true })).toHaveText('Last');
  await expect(inspector.getByRole('combobox', { name: 'Trials', exact: true })).toBeVisible();
  await expect(runs.getByRole('row')).toHaveCount(3);
  await expect(runs.getByText("Can't run", { exact: true })).toHaveCount(2);
  const subjectRow = inspector.getByRole('list', { name: 'Subject', exact: true }).getByRole('listitem');
  await expect(subjectRow.getByRole('img', { name: "Can't run", exact: true })).toBeVisible();
  await expect(subjectRow.getByRole('button', { name: 'Train', exact: true })).toBeVisible();
  await expect(inspector.getByRole('alert')).toHaveCount(0);

  await page.getByRole('button', { name: /^Problems/ }).click();
  const problems = page.getByRole('dialog', { name: 'Problems', exact: true });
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
  const before = (await (await request.get(path)).json() as StudioProjectSnapshot).revision;
  const subject = inspector.getByRole('list', { name: 'Subject', exact: true });
  await inspector.getByRole('button', { name: 'Add Subject', exact: true }).click();
  const empty = subject.getByRole('combobox', { name: 'Subject', exact: true }).last();
  await expect(subject.getByRole('listitem')).toHaveCount(2);
  await expect(empty).toHaveText('—');
  await expect.poll(async () => (await (await request.get(path)).json() as StudioProjectSnapshot).revision).toBe(before);
  expect(writes).toEqual([]);
  const listed = await edit(() => pick(empty, 'Train b'));
  expect((await subjects(listed)).map(({ source_step_id }) => source_step_id)).toEqual(['train', 'train_b']);
  const kind = inspector.getByRole('combobox', { name: 'Checkpoint', exact: true });
  await expect(kind).toHaveCount(1);
  await pick(kind, 'At');
  const update = inspector.getByRole('textbox', { name: 'Update', exact: true });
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
    const problem = update.locator('..').getByRole('img', { name: 'Problem', exact: true });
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
  await page.getByRole('tabpanel', { name: 'Analysis', exact: true }).getByRole('group', { name: `Select ${statesName}`, exact: true }).click();
  const states = inspector.getByRole('list', { name: 'States', exact: true }).getByRole('listitem');
  await expect(states.getByRole('img', { name: "Can't run", exact: true })).toBeVisible();
  await states.getByRole('button', { name: /^Conditions/ }).click();
  await expect(mapStep(page, 'conditions')).toHaveAttribute('aria-pressed', 'true');

  await mapStep(page, 'train').click();
  await tab(page, 'Objective').click();
  const objective = page.getByRole('tabpanel', { name: 'Objective', exact: true });
  const weight = objective.getByRole('textbox', { name: 'Weight', exact: true }).first();
  const weighted = await edit(async () => {
    await enter(weight, '3');
    await page.getByRole('menu', { name: 'Apply To', exact: true }).getByRole('menuitem', { name: 'All 2 Steps', exact: true }).click();
  });
  expect(Object.values(payloadOf(weighted, 'objective', objectiveDocumentSchemaId).terms ?? {})).toHaveLength(1);
  await page.reload();
  await mapStep(page, 'train').click();
  await tab(page, 'Objective').click();
  await expect(objective.getByRole('textbox', { name: 'Weight', exact: true }).first()).toHaveValue('3');
});
