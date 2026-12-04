import { expect, test } from './fixtures/studio';
import { mapStep, seedManagedProject, sweepLabel } from './fixtures/canonicalTrain';
import { setFieldLoads } from './fixtures/seeds/setField';
import { mappedStep, storedStep } from './fixtures/stored';
import { readSaved, written } from './fixtures/studioKeyboard';
import { trialField } from './fixtures/trialFields';

test.use({ viewport: { width: 1440, height: 900 } });

// Catches a Use in Trials that leaves the axis's runs on the card or shows no variable for the Set in the Task view, a
// Value that drops an entry or None or cuts one off, a weight typed at its entry that is not stored at that entry, and a Use Across Runs that
// does not restore the axis's runs.
test('Use in Trials moves a Set into the run as a variable of the Task, its weights are edited there, and Use Across Runs moves it back', { tag: '@slow' }, async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await setFieldLoads());
  const card = page.locator('[data-map-step="train"]');
  const marks = card.locator('.studio-map-run-mark');
  const primary = page.locator('[data-slot="primary"]');
  const row = primary.getByRole('table', { name: 'Variables', exact: true }).getByRole('row')
    .filter({ has: page.getByRole('list', { name: 'Values Loads', exact: true }) });

  await page.goto(`/?project=${snapshot.project_id}`);
  await expect(marks).toHaveCount(3);
  await sweepLabel(card, 'Loads').click();
  await page.getByRole('menuitem', { name: 'Use in Trials', exact: true }).click();
  await expect(marks).toHaveCount(1);

  await mapStep(page, 'train').click();
  await page.getByRole('tab', { name: 'Task', exact: true }).click();
  await expect(row.getByRole('listitem')).toHaveText(['Light', 'Mid', 'Heavy', 'None']);
  const weights = () => row.getByRole('textbox', { name: /^Weight / }).evaluateAll((fields) => fields.map((field) => (field as HTMLInputElement).value));
  await expect.poll(weights).toEqual(['1', '1', '1', '1']);
  // Each entry is whole within its cell, on the row's one line, once the list alone is scrolled to it.
  expect(await row.getByRole('list', { name: 'Values Loads', exact: true }).evaluate((list) => {
    const cell = list.closest('td')!;
    return [...list.children].map((item) => {
      list.scrollLeft += item.getBoundingClientRect().left - list.getBoundingClientRect().left;
      cell.scrollTop = 0;
      cell.scrollLeft = 0;
      const [entry, box] = [item.getBoundingClientRect(), cell.getBoundingClientRect()];
      return entry.top >= box.top && entry.bottom <= box.bottom && entry.left >= box.left && entry.right <= box.right;
    });
  })).toEqual([true, true, true, true]);

  await row.getByRole('textbox', { name: 'Weight Heavy', exact: true }).fill('3');
  await row.getByRole('textbox', { name: 'Weight Heavy', exact: true }).press('Enter');
  await row.getByRole('textbox', { name: 'Weight None', exact: true }).fill('0');
  await row.getByRole('textbox', { name: 'Weight None', exact: true }).press('Enter');
  await expect.poll(weights).toEqual(['1', '1', '3', '0']);
  await expect(page.getByText('Edited', { exact: true })).toBeHidden();
  // Studio draws the weights before it saves them; a reload before the save lands would abort it.
  await expect.poll(async () => storedStep(await readSaved(request, projectPath), 'train')?.set_fields?.load?.sampling)
    .toEqual({ kind: 'weighted', weights: { heavy: 3 }, none: 0 });
  await page.reload();
  await mapStep(page, 'train').click();
  await page.getByRole('tab', { name: 'Task', exact: true }).click();
  await expect.poll(weights).toEqual(['1', '1', '3', '0']);

  await row.hover();
  await row.getByRole('button', { name: 'Variable Loads', exact: true }).click();
  await written(page, projectPath, () => page.getByRole('menuitem', { name: 'Use Across Runs', exact: true }).click());
  await expect(marks).toHaveCount(3);
  await expect(row).toHaveCount(0);
  const { revision } = await readSaved(request, projectPath);
  expect((await mappedStep(request, projectPath, revision, 'train')).axes?.map(({ id }) => id)).toEqual(['load']);
});

// Catches a Set placed in the trials with no field for its condition, a condition field that does not complete from
// the Task's variables, a condition that is not stored on the Set field, an unknown name saved without its Problem on
// the field, and a cleared field that leaves the condition stored.
test('a Set in the trials takes a condition on Task variables, refuses an unknown name on its field, and clears', { tag: '@slow' }, async ({ page, request }) => {
  const { snapshot } = await seedManagedProject(request, await setFieldLoads());
  const card = page.locator('[data-map-step="train"]');
  const condition = page.locator('[data-slot="primary"]').getByRole('table', { name: 'Variables', exact: true })
    .getByLabel('Condition', { exact: true });
  const write = async (text: string) => {
    await condition.fill(text);
    await condition.press('Enter');
  };

  await page.goto(`/?project=${snapshot.project_id}`);
  await sweepLabel(card, 'Loads').click();
  await page.getByRole('menuitem', { name: 'Use in Trials', exact: true }).click();
  await mapStep(page, 'train').click();
  await page.getByRole('tab', { name: 'Task', exact: true }).click();
  await expect(condition).toHaveValue('');

  await condition.fill('not ');
  await condition.pressSequentially('ca');
  await expect(page.getByRole('listbox', { name: 'Completions' }).getByRole('option')).toContainText(['catch']);
  await write('not catch');
  await expect.poll(async () => (await trialField(request, snapshot.project_id, ['set_fields', 'load', 'condition']))?.text)
    .toBe('not catch');
  await expect(condition).not.toHaveAttribute('aria-invalid', 'true');

  await write('not cach');
  await expect(condition).toHaveAttribute('aria-invalid', 'true');
  await expect(condition).toHaveValue('not cach');

  await write('');
  await expect.poll(async () => (await trialField(request, snapshot.project_id, ['set_fields', 'load', 'condition']))?.text || '')
    .toBe('');
  await expect(condition).not.toHaveAttribute('aria-invalid', 'true');
});
