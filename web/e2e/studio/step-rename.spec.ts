import { expect, test } from './fixtures/studio';
import type { Locator } from '@playwright/test';
import { mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { replacingStep, stepKeys, storedStep, trainPlan } from './fixtures/stored';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { readSaved, runStep, runsPanel } from './fixtures/page';

test('renaming a Train step labels it, keeps its runs and its Evaluate reader Done, and one Undo restores it', { tag: '@jobs' }, async ({ page, request, studio }) => {
  const projectId: string = JSON.parse(await runProjectFixture(
    'web.e2e.studio.fixtures.canonical_evaluate', 'seed-step-rename', studio.home, 'step-rename',
  ));
  const projectPath = `/api/projects/${projectId}`;
  const saved = () => readSaved(request, projectPath);
  async function statuses() {
    const { revision } = await saved();
    const plan = (await trainPlan(request, projectPath, revision)).window_map!;
    return Object.fromEntries(plan.rows.map(({ key, status }) => [key.step, status]));
  }

  /** Return on a step goes into its views: the keyboard moves into the slot, here showing Runs. */
  async function expectGoesIn(target: Locator) {
    const details = page.getByRole('tablist', { name: studioName('details') });
    await expect(details.getByRole('tab', { name: studioName('runs'), exact: true })).toHaveAttribute('aria-selected', 'true');
    await target.press('Enter');
    await expect(runsPanel(page).and(page.locator(':focus-within'))).toBeVisible();
    await expect(page.getByRole('textbox', { name: /^Rename / })).toHaveCount(0);
    await target.focus();
  }

  async function command(name: string) {
    await page.getByRole('button', { name: studioName('commandPalette'), exact: true }).click();
    await page.getByRole('dialog', { name: studioName('commandPalette') }).getByRole('option', { name: new RegExp(`^${name}\\b`) }).click();
  }

  await page.goto(`/?project=${encodeURIComponent(projectId)}`);
  await runStep(page, projectPath, 'train');
  await runStep(page, projectPath, 'baseline');
  const before = await saved();
  expect(await statuses()).toEqual({ train: 'succeeded', baseline: 'succeeded' });

  await mapStep(page, 'train').click();
  await expectGoesIn(mapStep(page, 'train'));
  await mapStep(page, 'train').press('F2');
  const name = page.locator('[data-map-step="train"]').getByRole('textbox', { name: 'Rename Train', exact: true });
  await expect(name).toBeFocused();
  await name.fill('Fit');
  await name.press('Enter');
  await expect(mapStep(page, 'train')).toBeFocused();
  await expect.poll(async () => storedStep(await saved(), 'train')?.label).toBe('Fit');
  const labelled = await saved();
  expect(replacingStep(labelled, 'train', storedStep(before, 'train'))).toEqual(before.project);
  expect(await statuses()).toEqual({ train: 'succeeded', baseline: 'succeeded' });
  await command('Undo');
  await expect.poll(async () => (await saved()).project).toEqual(before.project);

  await mapStep(page, 'train').click();
  await command('Rename Step fitting / Train');
  const palette = page.locator('[data-map-step="train"]').getByRole('textbox', { name: 'Rename Train', exact: true });
  await expect(palette).toBeFocused();
  await palette.press('Escape');
  await expect(mapStep(page, 'train')).toBeFocused();

  const steps = page.getByRole('navigation', { name: studioName('steps'), exact: true });
  const row = steps.getByRole('treeitem', { name: /^Train\b/ });
  if (!await row.isVisible()) await command('Show Steps');
  await row.click();
  await expectGoesIn(row);
  await row.press('F2');
  const drawer = steps.getByRole('textbox', { name: studioName('rename'), exact: true });
  await expect(drawer).toBeFocused();
  await drawer.press('Escape');
  await expect(row).toBeFocused();
  await expect.poll(async () => stepKeys(await saved()).sort()).toEqual(['baseline', 'train']);
});
