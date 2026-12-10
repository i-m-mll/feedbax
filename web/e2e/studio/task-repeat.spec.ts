import { expect, test } from './fixtures/studio';
import { taskDocumentSchemaId } from '../../src/generated/studioContracts';
import { enter, mapStep, seedManagedProject } from './fixtures/canonicalTrain';
import { taskRepeatFixedEpochs } from './fixtures/seeds/taskRepeat';
import { payloadOf } from './fixtures/stored';
import { readSaved, tab, windowInspector } from './fixtures/page';
import { trialField } from './fixtures/trialFields';
import { studioName } from '../../src/components/activity/studioVocabulary';

// Catches a Repeat that writes no bracket over the selected columns or none of count 2, a bracket count that does not
// reach the nominal shelf as one instance per repetition, an Item whose Each Repeat does not write the repetition's
// read `[i]`, and a Repeat crossing another that is refused, or stored without a row and a mark of its own.
test('Repeat brackets the selected columns, its count repeats them on the shelf, and Each Repeat reads the repetition', { tag: '@slow' }, async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await taskRepeatFixedEpochs());
  const task = async () => payloadOf(await readSaved(request, projectPath), 'delayed-reaches-task', taskDocumentSchemaId);
  const primary = page.locator('[data-slot="primary"]');
  const grid = primary.getByRole('table', { name: studioName('epochs'), exact: true });
  const header = (name: string) => grid.locator('th[data-epoch]').filter({ has: page.getByRole('textbox', { name: `Rename ${name}`, exact: true }) });
  const bracket = grid.locator('th[data-repeat]');
  const count = bracket.getByRole('textbox');
  const clock = page.locator('footer.studio-window-bottom').getByRole('group', { name: studioName('clock'), exact: true });
  const epochs = page.getByRole('region', { name: studioName('shelf'), exact: true }).getByRole('group', { name: studioName('epochs'), exact: true });
  const inspector = windowInspector(page);

  await page.goto(`/?project=${snapshot.project_id}`);
  await mapStep(page, 'train').click();
  await tab(page, 'task').click();
  await expect(clock.getByRole('button', { name: /^Trial / })).toHaveText('nominal');
  const shelf = clock.getByRole('button', { name: studioName('shelf'), exact: true });
  if (await shelf.getAttribute('aria-pressed') !== 'true') await shelf.click();
  await expect(epochs.getByRole('button', { name: 'hold', exact: true })).toHaveCount(1);

  await header('hold').click({ position: { x: 4, y: 4 } });
  await header('cue').click({ modifiers: ['Shift'], position: { x: 4, y: 4 } });
  await header('cue').getByRole('button', { name: 'Epoch cue', exact: true }).click();
  await page.getByRole('menuitem', { name: studioName('repeat'), exact: true }).click();
  await expect(bracket).toHaveAttribute('colspan', '2');
  await expect(count).toHaveValue('2');
  await expect.poll(async () => Object.values((await task()).repeats ?? {}).map(({ first_epoch, last_epoch }) => [first_epoch, last_epoch]))
    .toEqual([['hold', 'cue']]);

  await enter(count, '3');
  await expect(epochs.getByRole('button', { name: 'hold', exact: true })).toHaveCount(3);
  await expect(epochs.getByRole('button', { name: 'cue', exact: true })).toHaveCount(3);
  await expect(epochs.getByRole('button', { name: 'move', exact: true })).toHaveCount(1);

  const variables = primary.getByRole('table', { name: studioName('variables'), exact: true });
  const target = variables.getByRole('row').filter({ has: page.getByRole('textbox', { name: 'Rename target', exact: true }) });
  // The row's controls show on hover, focus-within or selection; focus holds them where a pointer can leave.
  await target.getByRole('textbox', { name: 'Rename target', exact: true }).focus();
  await target.getByRole('button', { name: 'Variable target', exact: true }).click();
  await page.getByRole('menuitemcheckbox', { name: studioName('list'), exact: true }).click();
  await expect(page.getByRole('menu', { name: 'Variable target', exact: true })).toHaveCount(0);
  const shown = async (...path: string[]) => (await trialField(request, snapshot.project_id, ['task', ...path]))?.text;
  await expect.poll(() => shown('variables', 'target', 'count')).toBe('2');

  const goal = grid.getByRole('row').filter({ has: page.getByRole('textbox', { name: 'Rename goal', exact: true }) })
    .locator('td[data-cell]').first().getByRole('textbox');
  await enter(goal, 'target');
  await inspector.getByRole('combobox', { name: studioName('item'), exact: true }).click();
  await page.getByRole('option', { name: studioName('eachRepeat'), exact: true }).click();
  await expect(goal).toHaveValue('target[i]');
  await expect.poll(async () => shown('signals', 'goal', 'cells', Object.keys((await task()).signals.goal?.cells ?? {})[0], 'value'))
    .toBe('target[i]');

  await header('cue').click({ position: { x: 4, y: 4 } });
  await header('move').click({ modifiers: ['Shift'], position: { x: 4, y: 4 } });
  await header('move').getByRole('button', { name: 'Epoch move', exact: true }).click();
  await page.getByRole('menuitem', { name: studioName('repeat'), exact: true }).click();
  await expect.poll(async () => Object.values((await task()).repeats ?? {}).map(({ first_epoch, last_epoch }) => [first_epoch, last_epoch]))
    .toEqual([['hold', 'cue'], ['cue', 'move']]);
  await expect(grid.locator('tr').filter({ has: page.locator('th[data-repeat]') })).toHaveCount(2);
  await expect(bracket.getByRole('img', { name: studioName('problem'), exact: true })).toHaveCount(1);
});
