import { expect, test } from './fixtures/studio';
import type { APIRequestContext, Page } from '@playwright/test';
import type { StudioProjectSnapshot, StudioSavedTrainRuns } from '../../src/generated/studioContracts';
import { mapStep, seedManagedProject, mapCard } from './fixtures/canonicalTrain';
import { applyTo } from './fixtures/controls';
import { documentChoice } from './fixtures/members';
import {
  documentMarksAttachment, documentMarksEvaluateTask, documentMarksNarrowed, documentMarksProject, documentMarksThird,
  documentMarksTraining,
} from './fixtures/seeds/documentMarks';
import type { Seed } from './fixtures/seeds/registry';
import { baseOf, differencesOf, documentKeys, documentLabelled, storedDocument, storedMembers } from './fixtures/stored';

test.use({ viewport: { width: 1440, height: 900 } });

const check = { id: 'check', subject: 'train' };

/** A project of `files`, a seed of `fixtures/seeds/documentMarks.ts`. */
async function project(request: APIRequestContext, files: readonly Seed[]) {
  const { snapshot, projectPath } = await seedManagedProject(request, files);
  async function saved() {
    const response = await request.get(projectPath);
    expect(response.ok()).toBe(true);
    return await response.json() as StudioProjectSnapshot;
  }
  /** The plan of the saved revision; a save between the two reads is read again. */
  async function runs(): Promise<StudioSavedTrainRuns> {
    const { revision } = await saved();
    const response = await request.get(`${projectPath}/train-runs?revision=${revision}&window_map=true`);
    if (response.status() === 409) return runs();
    expect(response.ok(), await response.text()).toBe(true);
    return await response.json() as StudioSavedTrainRuns;
  }
  /** Each step's request id. */
  async function requests() {
    const planned = (await runs()).window_map?.requests ?? [];
    return Object.fromEntries(planned.filter(({ element }) => !element).map(({ key, request_id }) => [key.step, request_id]));
  }
  /** The documents step `step` reads, as the plan resolves them. */
  async function reads(step: string) {
    const mapped = (await runs()).window_map?.steps.find(({ step_id }) => step_id === step);
    return Object.values(mapped?.document_ids ?? {});
  }
  return { snapshot, saved, runs, requests, reads };
}

function modelView(page: Page) {
  const primary = page.locator('[data-slot="primary"]').getByRole('tabpanel');
  const picker = primary.locator('.studio-window-slot__header').getByRole('button', { name: /^Model Document / });
  const menu = page.getByRole('menu', { name: 'Model Document', exact: true });
  const inspector = page.getByRole('complementary', { name: 'Inspector', exact: true });
  const mass = inspector.getByRole('textbox', { name: 'Mass', exact: true });
  const card = (kind: string, step: string) => mapCard(page, step);
  async function open(step: string) {
    await mapStep(page, step).click();
    await page.getByRole('tab', { name: 'Model', exact: true }).click();
    await primary.locator('.react-flow__node').filter({ hasText: 'Point mass' }).locator('header').click();
    await expect(mass).toBeEditable();
  }
  async function setMass(value: string, store?: string) {
    await mass.fill(value);
    await mass.press('Enter');
    if (store) await applyTo(page).getByRole('menuitem', { name: store, exact: true }).click();
  }
  return { primary, picker, menu, inspector, mass, card, open, setMass };
}

test('a based document marks the value it changes, and Reset of its only one gives the step its runs on the base', { tag: '@slow' }, async ({ page, request }) => {
  const { snapshot, saved, requests } = await project(request, await documentMarksProject([]));
  const { picker, mass, open, setMass } = modelView(page);

  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await open('train');
  const initial = await requests();
  const base = await mass.inputValue();
  await expect(mass).not.toHaveAccessibleDescription(/Changed/);
  await mapStep(page, 'sibling').click({ modifiers: ['Shift'] });
  await expect(picker).toHaveText('Point mass1 of 2');
  await setMass('2.5', 'Selected Readers');
  await expect(picker).toHaveAttribute('data-document', 'point-mass-2');
  // The view stays on the element it showed when the header changed document.
  await expect(mass).toHaveValue('2.5');
  await expect(mass).toHaveAccessibleDescription('Changed from Point mass');
  expect((await requests()).train).not.toBe(initial.train);

  await page.getByRole('complementary', { name: 'Inspector', exact: true }).getByRole('button', { name: 'Changed', exact: true }).click();
  await page.getByRole('menuitem', { name: 'Reset', exact: true }).click();
  await expect(mass).toHaveValue(base);
  await expect(mass).not.toHaveAccessibleDescription(/Changed/);
  await expect.poll(async () => differencesOf(await saved(), 'point-mass-2')).toEqual([]);
  expect(await requests()).toEqual(initial);
});

test('an edit in an Evaluate step\'s Model view makes a document for the evaluation alone', { tag: '@slow' }, async ({ page, request }) => {
  const { snapshot, saved, requests } = await project(request, await documentMarksProject([check]));
  const { picker, menu, mass, card, open, setMass } = modelView(page);

  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await open('check');
  await expect(picker).toHaveText('Point mass1 of 3');
  await expect(card('Evaluate', 'check')).toHaveAttribute('data-document-scope', 'lit');
  for (const step of ['train', 'sibling']) await expect(card('Train', step)).toHaveAttribute('data-document-scope', 'plain');
  const initial = await requests();
  const files = await saved();
  await setMass('2.5', 'Selected Readers');
  await expect(picker).toHaveAttribute('data-document', 'point-mass-2');
  await expect(mass).toHaveValue('2.5');
  await expect(mass).toHaveAccessibleDescription('Changed by Check');
  expect(baseOf(await saved(), 'point-mass-2')).toBe('point-mass');
  expect(storedDocument(await saved(), 'point-mass')).toEqual(storedDocument(files, 'point-mass'));
  const edited = await requests();
  expect(edited.check).not.toBe(initial.check);
  expect([edited.train, edited.sibling]).toEqual([initial.train, initial.sibling]);

  await picker.click();
  await expect(menu.getByRole('menuitemradio')).toHaveCount(2);
  for (const document of ['point-mass', 'point-mass-2']) await expect(documentChoice(menu, document)).toBeVisible();
  await page.keyboard.press('Escape');

  await picker.click();
  await menu.getByRole('menuitem', { name: 'Duplicate', exact: true }).click();
  const rename = page.locator('[data-slot="primary"]').getByRole('tabpanel').locator('.studio-window-slot__header').getByRole('textbox');
  await expect(rename).toBeFocused();
  const duplicate = 'Point mass 3';
  await expect(rename).toHaveValue(duplicate);
  await page.keyboard.press('Escape');
  await expect(picker).toHaveText(duplicate);
  const key = documentLabelled(await saved(), duplicate);
  expect(baseOf(await saved(), key)).toBeUndefined();
  await picker.click();
  const third = documentChoice(menu, key).locator('span').last();
  expect(await third.evaluate((element) => getComputedStyle(element).paddingInlineStart)).toBe('0px');
  await page.keyboard.press('Escape');
});

test('Detach of an evaluation\'s based Model is stored, marks the Evaluate\'s Model and leaves its Task readable', async ({ page, request }) => {
  const { snapshot, saved } = await project(request, await documentMarksNarrowed());
  const { primary, picker, menu } = modelView(page);
  const header = primary.locator('.studio-window-slot__header');

  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'check').click();
  await page.getByRole('tab', { name: 'Model', exact: true }).click();
  await expect(picker).toHaveAttribute('data-document', 'point-mass-2');
  await expect(header.getByRole('alert')).toHaveCount(0);
  await picker.click();
  await menu.getByRole('menuitem', { name: 'Detach', exact: true }).click();
  await expect.poll(async () => baseOf(await saved(), 'point-mass-2')).toBeUndefined();
  await expect(header.getByRole('alert')).toHaveCount(1);
  await expect(primary.locator('.react-flow__node').filter({ hasText: 'Point mass' })).toBeVisible();
  await page.getByRole('tab', { name: 'Task', exact: true }).click();
  await expect(primary.getByRole('table', { name: 'Variables', exact: true }).getByRole('rowheader')).not.toHaveCount(0);
  await expect(header.getByRole('alert')).toHaveCount(0);
});

test('a second Evaluate step and a new Train step can each pick the evaluation\'s document', { tag: '@slow' }, async ({ page, request }) => {
  const { snapshot, reads } = await project(request, await documentMarksProject([check, { id: 'check-2', subject: 'train', label: 'Check 2' }]));
  const { picker, menu, open, setMass } = modelView(page);

  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await open('check');
  await mapStep(page, 'check-2').click({ modifiers: ['Shift'] });
  await setMass('2.5', 'Selected Readers');
  await expect(picker).toHaveAttribute('data-document', 'point-mass-2');
  expect(await reads('check-2')).not.toContain('point-mass-2');

  for (const step of ['check-2', 'sibling']) {
    await mapStep(page, step).click();
    await page.getByRole('tab', { name: 'Model', exact: true }).click();
    await expect(picker).toHaveText(/^Point mass(\d+ of \d+)?$/);
    await picker.click();
    await documentChoice(menu, 'point-mass-2').click();
    await expect(picker).toHaveAttribute('data-document', 'point-mass-2');
    await expect.poll(() => reads(step)).toContain('point-mass-2');
  }
});

test('a Train step put in an Evaluate step\'s Model view takes the edit, and no document is made', { tag: '@slow' }, async ({ page, request }) => {
  const { snapshot, saved, requests } = await project(request, await documentMarksProject([check]));
  const { picker, card, open, setMass } = modelView(page);

  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await open('check');
  await mapStep(page, 'train').click({ modifiers: ['Shift'] });
  await mapStep(page, 'sibling').click({ modifiers: ['Shift'] });
  for (const step of ['train', 'sibling']) await expect(card('Train', step)).toHaveAttribute('data-document-scope', 'lit');
  const initial = await requests();
  const names = documentKeys(await saved());
  await setMass('2.5');
  await expect.poll(async () => (await requests()).train).not.toBe(initial.train);
  expect((await requests()).sibling).not.toBe(initial.sibling);
  expect(documentKeys(await saved())).toEqual(names);
  await expect(picker).toHaveText('Point mass');
});

test('an Evaluate step pointed at a Model document unrelated to its subject\'s cannot run, for that document', async ({ page, request }) => {
  const { snapshot, saved, runs } = await project(request, await documentMarksProject([check]));
  const { picker, menu } = modelView(page);

  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'check').click();
  await page.getByRole('tab', { name: 'Model', exact: true }).click();
  await picker.click();
  await menu.getByRole('menuitem', { name: 'New', exact: true }).click();
  const rename = page.locator('[data-slot="primary"]').getByRole('tabpanel').locator('.studio-window-slot__header').getByRole('textbox');
  await expect(rename).toBeFocused();
  const created = await rename.inputValue();
  await page.keyboard.press('Escape');
  await expect(picker).toHaveText(created);
  const key = documentLabelled(await saved(), created);
  await expect.poll(async () => (await runs()).window_map?.problems.filter(({ step }) => step === 'check')
    .map(({ place }) => place)).toEqual([expect.objectContaining({ document: key })]);
  expect((await runs()).window_map?.rows.find(({ key }) => key.step === 'check')?.status).toBe('cannot_run');
  await page.getByRole('button', { name: /^Problems \d+$/ }).click();
  await expect(page.getByRole('listitem').filter({ hasText: 'Shares no document with Point mass.' })).toContainText('Check');
  // The view's refused read is on the document's picker, not a failed view.
  const header = page.locator('[data-slot="primary"]').getByRole('tabpanel').locator('.studio-window-slot__header');
  await expect(header.getByRole('alert')).toHaveText('Shares no document with Point mass.');
  await expect(page.locator('[data-slot="primary"]').getByRole('button', { name: 'Retry', exact: true })).toHaveCount(0);
});

test('a based Objective document marks the term value it changes, and Reset gives it the base\'s', { tag: '@slow' }, async ({ page, request }) => {
  const { snapshot, saved, requests } = await project(request, await documentMarksProject([]));
  const primary = page.locator('[data-slot="primary"]').getByRole('tabpanel');
  const picker = primary.locator('.studio-window-slot__header').getByRole('button', { name: /^Objective Document / });
  const table = primary.getByRole('table', { name: 'Objective Terms', exact: true });
  const name = table.getByRole('textbox', { name: /^Rename / });
  const inspector = page.getByRole('complementary', { name: 'Inspector', exact: true });
  const inspected = inspector.getByRole('textbox', { name: 'Name', exact: true });

  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'train').click();
  await page.getByRole('tab', { name: 'Objective', exact: true }).click();
  await expect(name).toBeEditable();
  await expect(name).not.toHaveAccessibleDescription(/Changed/);
  const initial = await requests();
  await mapStep(page, 'sibling').click({ modifiers: ['Shift'] });
  await name.fill('Effort');
  await name.press('Enter');
  await page.getByRole('menu', { name: 'Apply To', exact: true }).getByRole('menuitem', { name: 'Only This Step', exact: true }).click();
  await expect(picker).toHaveText('Simple reaches 2');
  await name.click();
  await expect(inspected).toHaveValue('Effort');
  await expect(inspected).toHaveAccessibleDescription('Changed from Simple reaches');
  await expect(inspector.getByRole('combobox', { name: 'Reduction', exact: true })).not.toHaveAccessibleDescription(/Changed/);
  await inspector.getByRole('button', { name: 'Changed', exact: true }).click();
  await page.getByRole('menuitem', { name: 'Reset', exact: true }).click();
  await expect(name).toHaveValue('');
  await expect(inspected).not.toHaveAccessibleDescription(/Changed/);
  await expect.poll(async () => differencesOf(await saved(), 'simple-reaches-objective-2')).toEqual([]);
  expect(await requests()).toEqual(initial);
});

test('an attachment a based Model document adds is marked as authored there, and not in a document based on it', async ({ page, request }) => {
  const { snapshot } = await project(request, await documentMarksAttachment());
  const drawer = page.getByRole('complementary', { name: 'Details Drawer' });
  const wire = drawer.getByRole('treeitem', { name: 'Recurrent controller.Output → Motor command.Input', exact: true });
  const inspector = page.getByRole('complementary', { name: 'Inspector', exact: true });
  const delay = (marked: boolean) => inspector.getByRole('treeitem', { name: marked ? /^Delay ◇/ : /^Delay\b/ });

  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'train').click();
  await page.getByRole('tab', { name: 'Model', exact: true }).click();
  await wire.click();
  await expect(delay(false)).toBeVisible();
  await expect(delay(true)).toHaveCount(0);
  const picker = page.locator('[data-slot="primary"]').getByRole('tabpanel').locator('.studio-window-slot__header')
    .getByRole('button', { name: /^Model Document / });
  await picker.click();
  await page.getByRole('menu', { name: 'Model Document', exact: true })
    .locator('[role="menuitemradio"][data-value="point-mass-2"]').click();
  await expect(picker).toHaveAttribute('data-document', 'point-mass-2');
  await wire.click();
  await expect(delay(true)).toBeVisible();
});

test('a Train whose slots name only a Model takes another Model, and its missing Objective is on the Objective picker', async ({ page, request }) => {
  const { snapshot } = await project(request, await documentMarksAttachment());
  const projectPath = `/api/projects/${encodeURIComponent(snapshot.project_id)}`;
  const emptied = await request.patch(projectPath, { data: {
    revision: snapshot.revision, address: { kind: 'step', id: 'train' },
    patches: [{ op: 'replace', path: '/base/inline/trial_documents', value: { model: { document: 'point-mass-3' } } }],
  } });
  expect(emptied.ok(), await emptied.text()).toBe(true);
  const header = page.locator('[data-slot="primary"]').getByRole('tabpanel').locator('.studio-window-slot__header');
  const picker = header.getByRole('button', { name: /^Model Document / });

  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'train').click();
  await page.getByRole('tab', { name: 'Model', exact: true }).click();
  await picker.click();
  await documentChoice(page.getByRole('menu', { name: 'Model Document', exact: true }), 'point-mass-2').click();
  await expect(picker).toHaveAttribute('data-document', 'point-mass-2');
  await expect(header.getByRole('alert')).toHaveCount(0);
  await page.getByRole('tab', { name: 'Objective', exact: true }).click();
  await expect(header.getByRole('button', { name: /^Objective Document / })).toBeVisible();
  await expect(header.getByRole('alert')).toHaveCount(1);
});

test('a based Training document marks the value it changes inside its field, and Reset on the mark gives it the base\'s', async ({ page, request }) => {
  const { snapshot, saved, requests } = await project(request, await documentMarksTraining(['train', 'sibling']));
  const primary = page.locator('[data-slot="primary"]').getByRole('tabpanel');
  const picker = primary.locator('.studio-window-slot__header').getByRole('button', { name: /^Training Document / });
  const batches = primary.getByRole('textbox', { name: 'Batches', exact: true });
  const field = (name: string) => primary.getByRole('region', { name: `${name} field`, exact: true });
  const height = async (name: string) => (await field(name).boundingBox())!.height;

  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'train').click();
  await page.getByRole('tab', { name: 'Training', exact: true }).click();
  await expect(batches).toBeEditable();
  const initial = await requests();
  const base = await batches.inputValue();
  await mapStep(page, 'sibling').click({ modifiers: ['Shift'] });
  const revision = (await saved()).revision;
  await batches.fill('9');
  await batches.press('Enter');
  await expect(picker).toHaveAttribute('data-document', 'training-2');
  await expect.poll(async () => (await saved()).revision).not.toBe(revision);
  await expect(batches).toHaveAccessibleDescription('Changed from Training');
  // The mark is inside the field's box: the changed field is as tall as an unchanged one and draws no line under it.
  const mark = field('Batches').getByRole('button', { name: 'Changed', exact: true });
  const box = (await batches.locator('xpath=..').boundingBox())!;
  const marked = (await mark.boundingBox())!;
  expect(marked.y).toBeGreaterThanOrEqual(box.y);
  expect(marked.y + marked.height).toBeLessThanOrEqual(box.y + box.height);
  expect(await height('Batches')).toBe(await height('Batch Size'));
  await mark.click();
  await page.getByRole('menuitem', { name: 'Reset', exact: true }).click();
  await expect(batches).toHaveValue(base);
  await expect(batches).not.toHaveAccessibleDescription(/Changed/);
  await expect.poll(async () => differencesOf(await saved(), 'training-2')).toEqual([]);
  expect(await requests()).toEqual(initial);
});

test('a based Training document marks the class it changes, and Reset gives it the base\'s', async ({ page, request }) => {
  const { snapshot, saved } = await project(request, await documentMarksTraining(['train'], 'adabelief'));
  const primary = page.locator('[data-slot="primary"]').getByRole('tabpanel');
  const optimizer = primary.getByRole('region', { name: /Optimizer/ }).first();

  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'train').click();
  await page.getByRole('tab', { name: 'Training', exact: true }).click();
  await expect(primary.getByRole('textbox', { name: 'Batches', exact: true })).not.toHaveAccessibleDescription(/Changed/);
  await optimizer.getByRole('button', { name: 'Changed', exact: true }).first().click();
  await page.getByRole('menuitem', { name: 'Reset', exact: true }).click();
  await expect.poll(async () => differencesOf(await saved(), 'training-2')).toEqual([]);
  await expect(optimizer.getByRole('combobox', { name: 'Optimizer', exact: true })).toHaveValue('Adam');
  await expect(optimizer.getByRole('button', { name: 'Changed', exact: true })).toHaveCount(0);
});

test('an Evaluate step\'s Task edit marks the value its document changes, and Reset gives it the base\'s', async ({ page, request }) => {
  const { snapshot, saved } = await project(request, await documentMarksEvaluateTask());
  const before = documentKeys(await saved());
  const task = page.getByRole('tabpanel', { name: 'Task', exact: true });
  const target = task.getByRole('table', { name: 'Variables', exact: true }).getByRole('row')
    .filter({ has: page.getByRole('textbox', { name: 'Rename target', exact: true }) })
    .getByRole('textbox', { name: 'Value', exact: true });

  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'check').click();
  await page.getByRole('tab', { name: 'Task', exact: true }).click();
  await expect(target).toBeEditable();
  const base = await target.inputValue();
  await target.fill('[0.24 m, 0.05 m]');
  await target.press('Enter');
  await expect(target).toHaveAccessibleDescription('Changed by Check');
  const created = documentKeys(await saved()).filter((name) => !before.includes(name));
  expect(created).toHaveLength(1);
  await task.getByRole('button', { name: 'Changed', exact: true }).click();
  await page.getByRole('menuitem', { name: 'Reset', exact: true }).click();
  await expect(target).toHaveValue(base);
  await expect(target).not.toHaveAccessibleDescription('Changed by Check');
  await expect.poll(async () => differencesOf(await saved(), created[0]!)).toEqual([]);
});

test('a narrowed edit for two of three readers makes one document, and later edits of the base reach it by the document rule', { tag: '@slow' }, async ({ page, request }) => {
  const { snapshot, saved, requests } = await project(request, await documentMarksThird());
  const { picker, mass, open, setMass } = modelView(page);
  const changed = async (before: Record<string, string>) => {
    const after = await requests();
    return Object.keys(before).filter((step) => before[step] !== after[step]).sort();
  };

  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await open('train');
  await mapStep(page, 'third').click({ modifiers: ['Shift'] });
  await expect(picker).toHaveText('Point mass2 of 3');
  let before = await requests();
  await setMass('2.5', 'Selected Readers');
  await expect(picker).toHaveAttribute('data-document', 'point-mass-2');
  expect(await changed(before)).toEqual(['sibling', 'train']);
  const variant = storedDocument(await saved(), 'point-mass-2');

  await open('third');
  await expect(picker).toHaveText('Point mass');
  for (const step of ['train', 'sibling']) await mapStep(page, step).click({ modifiers: ['Shift'] });
  before = await requests();
  await setMass('3');
  await expect.poll(() => changed(before)).toEqual(['third']);
  expect(storedDocument(await saved(), 'point-mass-2')).toEqual(variant);

  for (const step of ['train', 'sibling']) await mapStep(page, step).click({ modifiers: ['Shift'] });
  await expect(picker).toHaveText('Point mass');
  before = await requests();
  await setMass('4');
  await expect.poll(() => changed(before)).toEqual(['sibling', 'third', 'train']);
  await expect(mass).toHaveValue('4');
  expect(differencesOf(await saved(), 'point-mass-2')).toEqual([]);
});

test('a subject moved to a new document leaves its evaluation\'s document as it was, and picking the old one back restores the evaluation', { tag: '@slow' }, async ({ page, request }) => {
  const { snapshot, saved, requests } = await project(request, await documentMarksProject([check]));
  const { picker, menu, open, setMass } = modelView(page);

  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await open('check');
  await setMass('2.5', 'Selected Readers');
  await expect(picker).toHaveAttribute('data-document', 'point-mass-2');
  const evaluated = await requests();
  const { documents: files } = storedMembers(await saved());

  await open('train');
  await expect(picker).toHaveText('Point mass');
  for (const step of ['sibling', 'check']) await mapStep(page, step).click({ modifiers: ['Shift'] });
  await expect(picker).toHaveText('Point mass1 of 3');
  await setMass('3', 'Selected Readers');
  await expect(picker).toHaveAttribute('data-document', 'point-mass-3');
  const { 'point-mass-3': _created, ...rest } = storedMembers(await saved()).documents;
  expect(rest).toEqual(files);
  expect(baseOf(await saved(), 'point-mass-3')).toBe('point-mass');
  const moved = await requests();
  expect(moved.check).toBeDefined();
  expect([moved.train, moved.check]).not.toEqual([evaluated.train, evaluated.check]);
  expect(moved.sibling).toBe(evaluated.sibling);

  await picker.click();
  await menu.getByRole('menuitemradio', { name: 'Point mass', exact: true }).click();
  await expect(picker).toHaveText(/^Point mass(\d+ of \d+)?$/);
  await expect.poll(requests).toEqual(evaluated);
});
