import { expect, test } from './fixtures/studio';
import { enter, mapStep, seedManagedProject } from './fixtures/canonicalTrain';
import { objectiveWindowPulse } from './fixtures/seeds/objectiveWindow';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { tab } from './fixtures/page';

// Catches a Window cell whose interval is stored closed (21 samples), anchored at the wrong edge of its epoch, or with
// offsets the shelf does not apply: `[move + 0.1 s, move + 0.3 s)` at a Step of 0.01 s is 20 samples from move + 0.1 s.
test("a term's interval, authored in its Window cell, applies on the shelf over its half-open span", { tag: '@slow' }, async ({ page, request }) => {
  const { snapshot } = await seedManagedProject(request, await objectiveWindowPulse());
  const clock = page.locator('footer.studio-window-bottom').getByRole('group', { name: studioName('clock'), exact: true });
  const shelf = page.getByRole('region', { name: studioName('shelf'), exact: true });
  const row = (name: string) => shelf.getByRole('group', { name, exact: true });

  await page.goto(`/?project=${snapshot.project_id}`);
  await mapStep(page, 'train').click();
  await tab(page, 'task').click();
  await clock.getByRole('button', { name: /^Trial / }).click();
  await page.getByRole('radio', { name: 'nominal', exact: true }).click();
  await expect(row('pulse').locator('[data-start]')).not.toHaveCount(0);
  const move = Number(await row('Epochs').getByRole('button', { name: 'move', exact: true }).getAttribute('data-start'));

  await tab(page, 'objective').click();
  const table = page.locator('[data-slot="primary"]').getByRole('tabpanel').getByRole('table', { name: studioName('objectiveTerms'), exact: true });
  const pulse = table.getByRole('row').filter({ has: page.getByRole('textbox', { name: 'Rename pulse' }) });
  const windowTrigger = pulse.getByRole('button', { name: /^Window / });
  await expect(windowTrigger).toHaveAccessibleName('Window Whole Trial');
  await windowTrigger.click();
  const editor = page.getByRole('dialog', { name: studioName('window'), exact: true });
  await editor.getByRole('button', { name: studioName('addSpan'), exact: true }).click();
  await page.getByRole('menuitem', { name: studioName('interval'), exact: true }).click();

  const position = (name: 'Start' | 'End') => editor.getByRole('group', { name, exact: true });
  const choose = async (name: 'Start' | 'End', control: 'Anchor' | 'Edge', option: string) => {
    await position(name).getByRole('combobox', { name: `${control} ${name}`, exact: true }).click();
    await page.getByRole('option', { name: option, exact: true }).click();
    await expect(position(name).getByRole('combobox', { name: `${control} ${name}`, exact: true })).toHaveText(option);
  };
  await choose('Start', 'Anchor', 'move');
  await choose('End', 'Anchor', 'move');
  await choose('End', 'Edge', 'Start');
  await enter(position('Start').getByRole('textbox', { name: studioName('start'), exact: true }), '0.1 s');
  await enter(position('End').getByRole('textbox', { name: studioName('end'), exact: true }), '0.3 s');
  await expect(windowTrigger).toHaveText('[move + 0.1 s, move + 0.3 s)');
  await expect(windowTrigger).toHaveAccessibleName('Window [move + 0.1 s, move + 0.3 s)');
  await tab(page, 'task').click();
  await expect(editor).toBeHidden();

  await expect.poll(async () => row('pulse').locator('[data-start]').evaluateAll((bars) =>
    bars.map((bar) => [Number(bar.getAttribute('data-start')), Number(bar.getAttribute('data-end'))]))).toEqual([
    [expect.closeTo(move + 0.1, 6), expect.closeTo(move + 0.3, 6)],
  ]);
});
