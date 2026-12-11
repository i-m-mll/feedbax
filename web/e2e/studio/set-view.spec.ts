import { expect, test } from './fixtures/studio';
import type { Locator, Page } from '@playwright/test';
import { setDocumentSchemaId, type StudioJobSnapshot } from '../../src/generated/studioContracts';
import { captureStudioWindow, chooseSweepValue, enter, mapCard, mapStep, seedManagedProject, sweepLabel } from './fixtures/canonicalTrain';
import { modelEdit, outlineRow } from './fixtures/controls';
import { setViewSteps } from './fixtures/seeds/setView';
import { baseOf, differencesOf, payloadOf, storedStep } from './fixtures/stored';
import { detailsDrawer, editsSaved, readSaved, runsPanel, runsTable, windowInspector } from './fixtures/page';
import { studioName, studioRunStatus } from '../../src/components/activity/studioVocabulary';

const rail = (page: Page) => page.getByRole('navigation', { name: studioName('details'), exact: true });
const railTab = (page: Page, name: string) => rail(page).getByRole('tab', { name, exact: true });
const slot = (page: Page, name: 'primary' | 'secondary') => page.locator(`[data-slot="${name}"]`);
const setNode = (page: Page, set: string) => detailsDrawer(page).locator(`[role="treeitem"][data-node="${set}"]`);
const entryRow = (table: Locator, entry: string) => table.locator(`tr[data-member="${entry}"]`);
/** Selects an entry's row by its Over cell, which edits nothing. */
const chooseRow = (row: Locator) => row.getByRole('cell').first().click();

async function showSet(page: Page, step: string) {
  await mapStep(page, step).click();
  await railTab(page, 'Set').click();
  await expect(railTab(page, 'Set')).toHaveAttribute('aria-selected', 'true');
}

// Catches a step whose views drop the Set view from the rail, a drawer that lists a Set under the wrong use or not at
// all, a run selection that does not select its entry's row or a row that does not select its runs, a family not
// drawn as one row with its count and read-only members, a Task Sets table without the Set's sampling, weights or
// chances, a Set name that does not lead to the Set view or a Back that does not return, a Use Set that does not use
// the second Set across runs, and an Add Sweep that offers a Set.
test('the Set view on two steps that use one Set across runs and in trials', { tag: '@slow' }, async ({ page, request }, info) => {
  const { snapshot } = await seedManagedProject(request, await setViewSteps());
  const kicks = slot(page, 'primary').getByRole('table', { name: 'Set Kicks', exact: true });
  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);

  // Every view of each step keeps the Set view in the rail, and the drawer lists both Sets with this step's use of each.
  for (const [step, use] of [['swept', 'Across runs'], ['train', 'In trials']] as const) {
    await mapStep(page, step).click();
    const tabs = rail(page).locator('[role="tab"]:not([aria-disabled="true"])');
    for (const name of await tabs.allTextContents()) {
      if (!name) continue;
      await rail(page).getByRole('tab', { name, exact: true }).click();
      await expect(railTab(page, 'Set')).not.toHaveAttribute('aria-disabled', 'true');
    }
    await railTab(page, 'Set').click();
    await expect(setNode(page, 'kicks')).toContainText(use);
    await expect(setNode(page, 'spare')).toBeVisible();
    await expect(setNode(page, 'spare')).not.toContainText(/Across runs|In trials/);
  }
  await captureStudioWindow(page, info, 'set-view-drawer');

  // A run chosen on the card selects its entry's row; a row chosen selects its runs.
  await showSet(page, 'swept');
  const card = mapCard(page, 'swept');
  await chooseSweepValue(card, 'Kicks', 'Nominal');
  await expect(entryRow(kicks, 'still')).toHaveAttribute('aria-selected', 'true');
  await chooseRow(entryRow(kicks, 'pulse'));
  await expect(card.locator('.studio-map-run-mark[aria-pressed="true"]')).toHaveCount(4);
  await expect(entryRow(kicks, 'still')).not.toHaveAttribute('aria-selected', 'true');

  // The family is one row of four, whose members open beneath it and cannot be edited.
  await expect(entryRow(kicks, 'pulse').getByRole('rowheader')).toContainText('× 4');
  await entryRow(kicks, 'pulse').getByRole('button', { name: 'Members Command pulse', exact: true }).click();
  const members = kicks.getByRole('row').filter({ has: page.getByRole('rowheader', { name: 'Members Command pulse', exact: true }) });
  await expect(members.getByRole('rowheader').locator('[data-member-scroll] > div')).toHaveCount(4);
  await expect(members.getByRole('textbox')).toHaveCount(0);
  await captureStudioWindow(page, info, 'set-view-family');

  // The Task's Sets table shows Kicks, Weighted, with its weights and chances; its name shows the Set view, and Back returns.
  await mapStep(page, 'train').click();
  await railTab(page, 'Task').click();
  const use = slot(page, 'primary').locator('[data-set-use="kicks"]');
  await expect(use.getByRole('combobox')).toHaveText(/Weighted/);
  await use.getByRole('cell').last().click();
  const weights = windowInspector(page).locator('tr[data-entry]');
  const weight = (entry: string) => weights.and(page.locator(`[data-entry="${entry}"]`));
  await expect(weights).toHaveCount(3);
  for (const [entry, part, chance] of [['still', '1', '10%'], ['pulse', '1', '10%'], ['', '5', '50%']]) {
    await expect(weight(entry).getByRole('textbox')).toHaveValue(part);
    await expect(weight(entry).locator('[data-chance]')).toHaveText(chance);
  }
  await expect(weights.locator('[data-chance]').getByRole('textbox')).toHaveCount(0);
  await use.locator('[data-opens-set="kicks"]').click();
  await expect(railTab(page, 'Set')).toHaveAttribute('aria-selected', 'true');
  await expect(kicks).toBeVisible();
  await page.getByRole('button', { name: studioName('back'), exact: true }).click();
  await expect(railTab(page, 'Task')).toHaveAttribute('aria-selected', 'true');

  // Add Sweep lists no Set; Use Set uses Spare across runs, one run per entry.
  const trainCard = mapCard(page, 'train');
  const marks = trainCard.locator('.studio-map-run-mark');
  await expect(marks).toHaveCount(1);
  await trainCard.getByRole('button', { name: 'Add Sweep Kicked training', exact: true }).click();
  const sweepMenu = page.getByRole('menu', { name: studioName('newSweep') });
  await expect(sweepMenu).toBeVisible();
  await expect(sweepMenu.getByRole('menuitem', { name: /^(Kicks|Spare)$/ })).toHaveCount(0);
  await page.keyboard.press('Escape');
  await trainCard.getByRole('button', { name: 'Use Set Kicked training', exact: true }).click();
  await page.getByRole('menuitem', { name: 'Spare', exact: true }).click();
  await expect(marks).toHaveCount(2);
  await expect(sweepLabel(trainCard, 'Spare')).toBeVisible();
});

// Catches a Set no step uses that does not open or offers no use, an entry, index, named value or variable that the
// view does not write, a family whose count does not follow its indices, members not named apart or whose variable is
// not bound per member, and a Use in Trials that does not put the Set in the step's trials.
test('a family built by hand in a Set no step uses, then used in trials', { tag: '@slow' }, async ({ page, request }, info) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await setViewSteps());
  const spare = slot(page, 'primary').getByRole('table', { name: 'Set Spare', exact: true });
  const over = windowInspector(page).getByRole('region', { name: studioName('over'), exact: true });
  const header = slot(page, 'primary').locator('.studio-window-slot__header');
  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await showSet(page, 'swept');
  await setNode(page, 'spare').click();
  await expect(spare).toBeVisible();
  await expect(header.getByRole('button', { name: studioName('useSetInTrials'), exact: true })).toBeVisible();

  await spare.getByRole('button', { name: studioName('addEntry'), exact: true }).click();
  await enter(spare.getByRole('textbox', { name: studioName('addEntry'), exact: true }), 'Process force');
  const row = spare.getByRole('row').filter({ has: page.getByRole('textbox', { name: 'Rename Process force', exact: true }) });
  await expect(row).toHaveAttribute('aria-selected', 'true');

  const addValue = async (index: string, name: string, value: string) => {
    await over.getByRole('button', { name: `Add Value ${index}`, exact: true }).click();
    await enter(over.getByRole('textbox', { name: `Add Value ${index}`, exact: true }), name);
    await enter(over.getByRole('textbox', { name, exact: true }), value);
    await expect(over.getByRole('textbox', { name, exact: true })).toHaveValue(value);
  };
  const addIndex = async (name: string) => {
    await over.getByRole('button', { name: studioName('addIndex'), exact: true }).click();
    await enter(over.getByRole('textbox', { name: studioName('addIndex'), exact: true }), name);
  };
  await addIndex('axis');
  await addValue('axis', 'x', '[1, 0]');
  await expect(row.getByRole('rowheader')).toContainText('× 1');
  await addValue('axis', 'y', '[0, 1]');
  await expect(row.getByRole('rowheader')).toContainText('× 2');
  await addIndex('sign');
  await addValue('sign', '−', '-1');
  await addValue('sign', '+', '1');
  await expect(row.getByRole('rowheader')).toContainText('× 4');
  await expect(over.getByRole('combobox', { name: studioName('combination'), exact: true })).toHaveText(/Cross/);

  await spare.getByRole('button', { name: studioName('addVariable'), exact: true }).click();
  await enter(spare.getByRole('textbox', { name: studioName('addVariable'), exact: true }), 'Amplitude');
  const amplitude = row.getByRole('textbox', { name: 'Set Value Process force Amplitude', exact: true });
  await enter(amplitude, '0.01 * sign * axis');
  await expect(amplitude).toHaveValue('0.01 * sign * axis');
  await expect(row.getByRole('rowheader')).toContainText('× 4');
  await editsSaved(page);
  await captureStudioWindow(page, info, 'set-view-entry-inspector');

  await row.getByRole('button', { name: 'Members Process force', exact: true }).click();
  const members = spare.getByRole('row').filter({ has: page.getByRole('rowheader', { name: 'Members Process force', exact: true }) });
  const names = await members.getByRole('rowheader').locator('[data-member-scroll] > div').allTextContents();
  expect(new Set(names).size).toBe(4);
  // Each member's Amplitude is the rule with that member's index values bound.
  const columns = () => members.locator('td').evaluateAll((cells) => cells.map((cell) =>
    [...cell.querySelectorAll('[data-member-scroll] > div')].map((line) => line.textContent ?? '')));
  await expect.poll(async () => {
    const bound = (await columns()).find((lines) => lines.length && lines.every((line) => line.includes('0.01')));
    return bound && new Set(bound.filter((line) => !/sign|axis/.test(line))).size;
  }).toBe(4);

  await header.getByRole('button', { name: studioName('useSetInTrials'), exact: true }).click();
  await expect(setNode(page, 'spare')).toContainText(studioName('inTrials'));
  await editsSaved(page);
  expect(Object.values(storedStep(await readSaved(request, projectPath), 'swept')?.set_fields ?? {}).map((field) => field?.axis.set))
    .toEqual(['spare']);
});

// Catches an intervention added under an entry's scope that is stored on the Model or missing from Alters or Changes,
// a step that reads the Set but is not marked Out of date by it, a storage question that is not asked, and a Selected
// Readers answer that changes the Set or the other step instead of repointing only this one to a based Set.
test('a Model edit under a Set entry is stored on the entry, or with Selected Readers on a based Set', { tag: '@jobs' }, async ({ page, request }, info) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await setViewSteps());
  const kicks = slot(page, 'primary').getByRole('table', { name: 'Set Kicks', exact: true });
  const alters = entryRow(kicks, 'pulse').getByRole('list', { name: 'Alters Command pulse', exact: true });
  const changes = detailsDrawer(page).getByRole('tree', { name: studioName('changes'), exact: true }).getByRole('treeitem');
  const scope = slot(page, 'secondary').locator('[data-entry-scope]');
  const runs = runsTable(page);
  const focusModel = () => slot(page, 'secondary').locator('> section').focus();
  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);

  await mapStep(page, 'train').click();
  await railTab(page, 'Runs').click();
  await runsPanel(page).getByRole('button', { name: studioName('run'), exact: true }).click();
  await expect(runs.getByText(studioRunStatus('succeeded'), { exact: true })).toHaveCount(1, { timeout: 90_000 });
  const failed = (await (await request.get('/api/jobs', { params: { project: snapshot.project_id } })).json() as StudioJobSnapshot).jobs
    .filter(({ status }) => status === 'failed');
  expect(failed).toEqual([]);
  const model = differencesOf(await readSaved(request, projectPath), 'heavy-point-mass');

  // Alters opens the Model beside the table, under the entry; an intervention added there is the entry's.
  await showSet(page, 'swept');
  await expect(alters.getByRole('listitem')).toHaveCount(1);
  await alters.getByRole('button').first().click();
  await expect(scope).toBeVisible();
  await focusModel();
  await expect(changes).toHaveCount(1);
  await detailsDrawer(page).getByRole('region', { name: studioName('outline'), exact: true })
    .getByRole('treeitem', { name: /^Recurrent controller\.[^→]+ → Motor command\./ }).click();
  const added = await modelEdit(page, projectPath, async () => {
    await windowInspector(page).getByRole('button', { name: studioName('addAttachment'), exact: true }).click();
    await page.getByRole('menuitem', { name: studioName('addIntervention'), exact: true }).click();
  }, 'Set Entry');
  expect(added.ok(), await added.text()).toBe(true);
  await editsSaved(page);
  await expect(alters.getByRole('listitem')).toHaveCount(2);
  await expect(changes).toHaveCount(2);
  await captureStudioWindow(page, info, 'set-view-model-entry');
  const stored = await readSaved(request, projectPath);
  expect(differencesOf(stored, 'heavy-point-mass')).toEqual(model);
  expect(Object.keys(payloadOf(stored, 'kicks', setDocumentSchemaId).entries.pulse?.differences ?? {})).toHaveLength(2);

  // Leaving the entry shows the Model's own view, without the entry's changes.
  await scope.getByRole('button', { name: studioName('leaveEntry'), exact: true }).click();
  await expect(scope).toBeHidden();
  await focusModel();
  await expect(detailsDrawer(page).getByRole('tree', { name: studioName('changes'), exact: true })).toBeHidden();

  // Kicked training reads Kicks in its trials, so its run is out of date.
  await mapStep(page, 'train').click();
  await railTab(page, 'Runs').click();
  await expect(runs.getByText(studioRunStatus('stale'), { exact: true })).toHaveCount(1);

  // Selected Readers repoints Swept training alone to a Set based on Kicks, and leaves Kicks and Kicked training as they were.
  await showSet(page, 'swept');
  await alters.getByRole('button').first().click();
  await expect(scope).toBeVisible();
  await focusModel();
  const before = await readSaved(request, projectPath);
  await outlineRow(page, 'Point mass').click();
  const narrowed = await modelEdit(page, projectPath,
    () => enter(windowInspector(page).getByRole('textbox', { name: 'Mass', exact: true }), '3'), 'Selected Readers');
  expect(narrowed.ok(), await narrowed.text()).toBe(true);
  await editsSaved(page);
  const after = await readSaved(request, projectPath);
  expect(payloadOf(after, 'kicks', setDocumentSchemaId)).toEqual(payloadOf(before, 'kicks', setDocumentSchemaId));
  expect(storedStep(after, 'train')).toEqual(storedStep(before, 'train'));
  const repointed = storedStep(after, 'swept')?.sweep?.axes?.kick;
  const set = repointed && 'set' in repointed ? repointed.set : undefined;
  expect(set).not.toBe('kicks');
  expect(baseOf(after, set!)).toBe('kicks');
});
