import { expect, test } from './fixtures/studio';
import { storedMembers } from './fixtures/stored';
import type { Locator, Page } from '@playwright/test';
import { mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { stepRow } from './fixtures/members';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { readSaved, tab } from './fixtures/page';

const menu = (page: Page) => page.getByRole('menu');

/** The step menu starts with Rename Step and Duplicate Step, with Rename's key at the right. */
async function expectStepMenu(page: Page) {
  const items = menu(page).getByRole('menuitem');
  await expect(items.nth(0)).toHaveText('Rename StepF2');
  await expect(items.nth(1)).toHaveText(studioName('duplicateStep'));
}

test('a step\'s context menu opens on its card, its drawer row and its name in Runs, and acts on that step', { tag: '@slow' }, async ({ page, request, studio }) => {
  const projectId: string = JSON.parse(await runProjectFixture(
    'web.e2e.studio.fixtures.canonical_evaluate', 'seed-step-rename', studio.home, 'step-menu',
  ));
  async function steps() {
    return storedMembers(await readSaved(request, `/api/projects/${projectId}`)).steps;
  }
  /** Duplicate Step from the open menu copies `source`. */
  async function duplicates(source: string, label: string) {
    const before = await steps();
    await choose('Duplicate Step');
    await expect.poll(async () => Object.keys(await steps()).length).toBe(Object.keys(before).length + 1);
    const after = await steps();
    const copy = Object.keys(after).find((id) => !(id in before))!;
    expect(after[copy]).toEqual({ ...before[source], label });
  }
  async function choose(item: string) {
    await menu(page).getByRole('menuitem', { name: item }).click();
    await expect(menu(page)).toHaveCount(0);
  }
  async function renames(field: Locator, restore: Locator) {
    await expect(field).toBeFocused();
    await field.press('Escape');
    await expect(restore).toBeVisible();
  }

  await page.goto(`/?project=${encodeURIComponent(projectId)}`);
  const card = page.locator('[data-map-step="train"]');
  const cardRename = card.getByRole('textbox', { name: 'Rename Train', exact: true });

  await mapStep(page, 'train').click({ button: 'right' });
  await expectStepMenu(page);
  await choose('Rename Step');
  await renames(cardRename, mapStep(page, 'train'));

  await card.locator('[data-result-run]').first().click({ button: 'right' });
  await expect(menu(page).getByRole('menuitem')).toHaveText(['Run Until Update', 'Duplicate Run', 'Export', 'Run with Changes']);
  await page.keyboard.press('Escape');
  await expect(menu(page)).toHaveCount(0);

  await page.locator('[data-map-canvas]').click({ button: 'right', position: { x: 8, y: 8 } });
  await expect(menu(page).locator('[data-step-insert]').first()).toBeVisible();
  await page.keyboard.press('Escape');

  await mapStep(page, 'baseline').focus();
  await page.keyboard.press('Shift+F10');
  await expectStepMenu(page);
  await duplicates('baseline', 'Baseline 2');

  const drawer = page.getByRole('navigation', { name: studioName('steps'), exact: true });
  const row = stepRow(drawer, 'train');
  if (!await row.isVisible()) {
    await page.getByRole('button', { name: studioName('commandPalette'), exact: true }).click();
    await page.getByRole('dialog', { name: studioName('commandPalette') }).getByRole('option', { name: /^Show Steps\b/ }).click();
  }
  await row.click({ button: 'right' });
  await expectStepMenu(page);
  await choose('Rename Step');
  await renames(drawer.getByRole('textbox', { name: studioName('rename'), exact: true }), row);
  await row.focus();
  await page.keyboard.press('ContextMenu');
  await expectStepMenu(page);
  await duplicates('train', 'Train 2');

  await mapStep(page, 'train').click();
  await tab(page, 'runs').click();
  const title = page.getByRole('heading', { name: 'fitting / Train', exact: true, level: 3 });
  await title.click({ button: 'right' });
  await expectStepMenu(page);
  await choose('Rename Step');
  await renames(cardRename, mapStep(page, 'train'));
  await title.locator('..').focus();
  await page.keyboard.press('Shift+F10');
  await duplicates('train', 'Train 3');
});
