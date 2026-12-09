import { expect, test } from './fixtures/studio';
import { mapStep, seedManagedProject, sweepLabel } from './fixtures/canonicalTrain';
import { seedsAndLoads, setFieldLoads } from './fixtures/seeds/setField';
import { mappedStep, storedStep } from './fixtures/stored';
import { readSaved, written } from './fixtures/studioKeyboard';
import { trialField } from './fixtures/trialFields';

test.use({ viewport: { width: 1440, height: 900 } });

// Catches a Move to Trials that leaves the axis's runs on the card or shows no row for the Set in the Task's Sets, a
// weights list that drops an entry or None, a weight typed at its entry that is not stored at that entry, a chance not
// worked out from the parts, and a Use Across Runs that does not restore the axis's runs.
test('Move to Trials moves a Set into the run\'s Sets, its weights are edited in the Inspector, and Use Across Runs moves it back', { tag: '@slow' }, async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await setFieldLoads());
  const card = page.locator('[data-map-step="train"]');
  const marks = card.locator('.studio-map-run-mark');
  const primary = page.locator('[data-slot="primary"]');
  const row = primary.locator('[data-set-use="load"]');
  const inspector = page.getByRole('complementary', { name: 'Inspector', exact: true });
  const entries = inspector.locator('tr[data-entry]');
  const weights = () => entries.getByRole('textbox').evaluateAll((fields) => fields.map((field) => (field as HTMLInputElement).value));
  const chances = () => entries.locator('[data-chance]').allTextContents();
  const choose = () => row.getByRole('cell').last().click();

  await page.goto(`/?project=${snapshot.project_id}`);
  await expect(marks).toHaveCount(3);
  await sweepLabel(card, 'Loads').click();
  await page.getByRole('menuitem', { name: 'Move to Trials', exact: true }).click();
  await expect(marks).toHaveCount(1);

  await mapStep(page, 'train').click();
  await page.getByRole('tab', { name: 'Task', exact: true }).click();
  await choose();
  await expect(entries).toHaveCount(4);
  await expect(entries.last()).toHaveAttribute('data-entry', '');
  await expect.poll(weights).toEqual(['1', '1', '1', '1']);
  await expect.poll(chances).toEqual(['25%', '25%', '25%', '25%']);

  const weight = (entry: string) => inspector.locator(`tr[data-entry="${entry}"]`).getByRole('textbox');
  await weight('heavy').fill('3');
  await weight('heavy').press('Enter');
  await weight('').fill('0');
  await weight('').press('Enter');
  await expect.poll(weights).toEqual(['1', '1', '3', '0']);
  await expect.poll(chances).toEqual(['20%', '20%', '60%', '0%']);
  await expect(page.getByText('Edited', { exact: true })).toBeHidden();
  // Studio draws the weights before it saves them; a reload before the save lands would abort it.
  await expect.poll(async () => storedStep(await readSaved(request, projectPath), 'train')?.set_fields?.load?.sampling)
    .toEqual({ kind: 'weighted', weights: { heavy: 3 }, none: 0 });
  await page.reload();
  await mapStep(page, 'train').click();
  await page.getByRole('tab', { name: 'Task', exact: true }).click();
  await choose();
  await expect.poll(weights).toEqual(['1', '1', '3', '0']);

  await row.hover();
  await row.getByRole('button', { name: /^Set / }).click();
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
  const condition = page.locator('[data-slot="primary"] [data-set-use="load"]').getByLabel('Condition', { exact: true });
  const write = async (text: string) => {
    await condition.fill(text);
    await condition.press('Enter');
  };

  await page.goto(`/?project=${snapshot.project_id}`);
  await sweepLabel(card, 'Loads').click();
  await page.getByRole('menuitem', { name: 'Move to Trials', exact: true }).click();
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

// Catches a Use in Trials made with some runs selected that is stored for the whole step, reaches the other runs'
// trials, or whose exception does not name the Set; a Sets table drawn for runs that use no Set in trials; and a Use in
// Trials that the card or the palette does not offer.
test('Use in Trials with one seed\'s runs selected puts the Set in those runs\' trials only, as an exception', async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await seedsAndLoads());
  const primary = page.locator('[data-slot="primary"]');
  const used = primary.locator('[data-set-use="loads"]');
  const seed = page.getByRole('region', { name: 'Seed field', exact: true });
  const task = page.getByRole('tab', { name: 'Task', exact: true });
  const runs = page.getByRole('tab', { name: 'Runs', exact: true });
  const table = primary.getByRole('table', { name: 'Sets', exact: true });

  await page.goto(`/?project=${snapshot.project_id}`);
  await mapStep(page, 'train').click();
  await seed.getByRole('button', { name: 'Select Seed 1', exact: true }).click();
  await task.click();
  await expect(table).toHaveCount(0);
  await page.locator('[data-map-step="train"]').getByRole('button', { name: /^Use in Trials\b/ }).click();
  await written(page, projectPath, () => page.getByRole('menuitem', { name: 'Loads', exact: true }).click());
  await expect(used).toHaveCount(1);
  const stored = storedStep(await readSaved(request, projectPath), 'train');
  expect(stored?.set_fields ?? {}).toEqual({});
  expect(Object.values(stored?.sweep?.exceptions ?? {}).map((exception) => Object.keys(exception?.patches ?? {}))).toEqual([['set_fields.loads']]);

  await runs.click();
  const exceptions = page.getByRole('list').filter({ has: page.getByRole('button', { name: 'Remove Exception' }) });
  await expect(exceptions.getByRole('listitem')).toContainText('Loads in trials');
  await seed.getByRole('button', { name: 'Select Seed 0', exact: true }).click();
  await task.click();
  await expect(table).toHaveCount(0);

  await page.getByRole('button', { name: 'Command Palette', exact: true }).click();
  await page.getByRole('dialog', { name: 'Command Palette' }).getByRole('option', { name: /^Use in Trials\b/ }).click();
  await written(page, projectPath, () => page.getByRole('menuitem', { name: 'Loads', exact: true }).click());
  await expect(table.locator('[data-set-use]')).toHaveCount(1);
});
