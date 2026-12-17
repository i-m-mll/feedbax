import { expect, test } from './fixtures/studio';
import type { StudioTrialAuthoring } from '../../src/generated/studioContracts';
import { fixture, mapStep, seedManagedProject } from './fixtures/canonicalTrain';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { readSaved, tab } from './fixtures/page';

test('renaming a term two Trains read asks at its cell where the name applies, and Escape leaves the cell as it was', async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('history-files'));
  /** The first term's name in the Objective each Train reads. */
  const names = async () => {
    const { revision } = await readSaved(request, projectPath);
    return Promise.all(['train', 'sibling'].map(async (step) => {
      const response = await request.post(projectPath + '/op/readTrialAuthoring', {
        data: { revision, run: { variant: 'default', step, row: 'default' } },
      });
      expect(response.ok(), await response.text()).toBe(true);
      return Object.values((await response.json() as StudioTrialAuthoring).objective?.terms ?? {})[0]?.label ?? null;
    }));
  };
  const primary = page.locator('[data-slot="primary"]').getByRole('tabpanel');
  const table = primary.getByRole('table', { name: studioName('objectiveTerms'), exact: true });
  const name = table.getByRole('textbox', { name: /^Rename / }).first();
  const menu = page.getByRole('menu', { name: studioName('applyTo'), exact: true });

  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'train').click();
  await tab(page, 'objective').click();
  await expect(name).toBeEditable();
  await mapStep(page, 'sibling').click({ modifiers: ['Shift'] });
  await expect(primary.locator('.studio-window-slot__header').getByRole('button', { name: /^Objective Document / }))
    .toHaveText(/1 of 2$/);
  await expect(name).toBeEditable();
  const before = await name.inputValue();
  const stored = await names();

  await name.click();
  await name.fill('Effort');
  await name.press('Enter');
  await expect(menu).toBeVisible();
  const cell = await table.getByRole('rowheader').first().boundingBox();
  const shown = await menu.boundingBox();
  expect(Math.abs(shown!.x - cell!.x)).toBeLessThan(8);
  expect(shown!.y).toBeGreaterThanOrEqual(cell!.y + cell!.height - 1);
  await expect(menu.getByRole('menuitem')).toHaveText(['All 2 Steps', 'Only This Step']);
  await page.keyboard.press('Escape');
  await expect(menu).toBeHidden();
  await expect(name).toHaveValue(before);
  expect(await names()).toEqual(stored);

  await name.click();
  await name.fill('Effort');
  await name.press('Enter');
  // The names are read at the revision the rename writes, once it is written.
  const [written] = await Promise.all([
    page.waitForResponse((response) => response.request().method() === 'PATCH' && new URL(response.url()).pathname === projectPath),
    menu.getByRole('menuitem', { name: 'All 2 Steps', exact: true }).click(),
  ]);
  expect(written.ok(), await written.text()).toBe(true);
  expect(await names()).toEqual(['Effort', 'Effort']);
  await expect(name).toHaveValue('Effort');
});
