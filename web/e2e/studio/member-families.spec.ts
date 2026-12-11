import { expect, test } from './fixtures/studio';
import { trialField, trialView } from './fixtures/trialFields';
import { enter, mapStep, seedManagedProject, sweepLabel } from './fixtures/canonicalTrain';
import { memberFamiliesLoads, memberFamiliesTermsAndTrials } from './fixtures/seeds/memberFamilies';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { tab, windowInspector } from './fixtures/page';

/** Keys the families' seed authors, each of which has a label that the page shows instead. */
const keys = ['effort-k', 'reach-grid', 'side_neg', 'side_pos'];

// Catches a family listed as the members it generates or without its count, a count that does not follow its rule, an
// index rule, a named value or its name, or a trial value that cannot be edited on the one member, a reopened project
// that shows any of them differently, and a member or value key shown in place of its label.
test('an Objective term family and a validation trial family each read as one member and are edited on it', { tag: '@slow' }, async ({ page, request }) => {
  const { snapshot } = await seedManagedProject(request, await memberFamiliesTermsAndTrials());
  const primary = page.locator('[data-slot="primary"]');
  const inspector = windowInspector(page);
  const over = inspector.getByRole('region', { name: studioName('over'), exact: true });
  const terms = primary.getByRole('tabpanel').getByRole('table', { name: studioName('objectiveTerms'), exact: true });
  const term = terms.getByRole('row').nth(1).getByRole('rowheader');
  const trials = page.getByRole('complementary', { name: studioName('detailsDrawer') }).getByRole('tree', { name: studioName('validationTrials'), exact: true });
  const shownKeys = async () => { const text = await page.locator('body').innerText(); return keys.filter((key) => text.includes(key)); };
  const open = async (tab: 'Objective' | 'Task') => {
    await mapStep(page, 'train').click();
    await page.getByRole('tab', { name: tab, exact: true }).click();
  };
  const openTerm = async () => {
    await open('Objective');
    await terms.getByRole('row').nth(1).getByRole('textbox', { name: studioName('weight'), exact: true }).click();
  };
  const openTrial = async () => {
    await open('Task');
    await trials.getByRole('treeitem').first().click();
  };

  await page.goto(`/?project=${snapshot.project_id}`);
  await openTerm();
  await expect(terms.getByRole('row').filter({ has: page.getByRole('textbox', { name: studioName('weight'), exact: true }) })).toHaveCount(1);
  await expect(term).toContainText('× 6');
  await expect(over.getByRole('textbox', { name: 'k', exact: true })).toHaveValue('0..5');
  await enter(over.getByRole('textbox', { name: 'k', exact: true }), '0..7');
  await expect(term).toContainText('× 8');
  expect(await shownKeys()).toEqual([]);

  await openTrial();
  await expect(trials.getByRole('treeitem')).toHaveCount(1);
  await expect(trials.getByRole('treeitem')).toContainText('Reach grid');
  await expect(trials.getByRole('treeitem')).toContainText('× 8');
  await expect(over.getByRole('textbox', { name: 'direction', exact: true })).toHaveValue('0..3');
  await enter(over.getByRole('textbox', { name: 'Right', exact: true }), '2');
  await enter(over.getByRole('textbox', { name: 'Rename Left', exact: true }), 'West');
  await expect(over.getByRole('textbox', { name: 'West', exact: true })).toHaveValue('-1');
  const target = inspector.getByRole('region', { name: studioName('variables'), exact: true }).getByRole('textbox', { name: 'target', exact: true });
  await enter(target, '[0.1 * side + 0.2 * direction, 0.2]');
  await expect(target).toHaveValue('[0.1 * side + 0.2 * direction, 0.2]');
  // The field shows what was typed at once; the Service's field shows it once the edit, the last of the three, is stored.
  await expect.poll(async () => (await trialField(request, snapshot.project_id,
    ['task', 'validation_trials', 'reach-grid', 'variables', 'target']))?.text).toBe('[0.1 * side + 0.2 * direction, 0.2]');
  expect(await shownKeys()).toEqual([]);

  await page.reload();
  await openTerm();
  await expect(term).toContainText('× 8');
  await expect(over.getByRole('textbox', { name: 'k', exact: true })).toHaveValue('0..7');
  await openTrial();
  await expect(trials.getByRole('treeitem')).toContainText('× 8');
  await expect(over.getByRole('textbox', { name: 'Right', exact: true })).toHaveValue('2');
  await expect(over.getByRole('textbox', { name: 'West', exact: true })).toHaveValue('-1');
  await expect(target).toHaveValue('[0.1 * side + 0.2 * direction, 0.2]');
  expect(await shownKeys()).toEqual([]);
});

// Catches a Set family listed as its generated entries or without its count, and a weight typed on the family that
// is not stored on the family's own key (where it gives the weight to each generated entry).
test('a Set entry family is one entry with its count, weighed as one', { tag: '@slow' }, async ({ page, request }) => {
  const { snapshot } = await seedManagedProject(request, await memberFamiliesLoads());
  const card = page.locator('[data-map-step="train"]');
  const row = page.locator('[data-slot="primary"] [data-set-use="load"]');
  const entries = windowInspector(page).locator('tr[data-entry]:not([data-entry=""])');
  const choose = async () => {
    await tab(page, 'task').click();
    await row.getByRole('cell').last().click();
  };

  await page.goto(`/?project=${snapshot.project_id}`);
  await sweepLabel(card, 'Loads').click();
  await page.getByRole('menuitem', { name: studioName('toField'), exact: true }).click();
  await mapStep(page, 'train').click();
  await choose();
  await expect(entries).toHaveCount(2);
  await expect(entries.nth(0)).not.toContainText('×');
  await expect(entries.nth(1).getByRole('rowheader')).toHaveText(/^Load\s*× 3/);

  const weight = entries.nth(1).getByRole('textbox');
  await enter(weight, '3');
  await expect(weight).toHaveValue('3');
  await expect.poll(async () => (await trialView(request, snapshot.project_id)).set_fields
    ?.find(({ axis }) => axis === 'load')?.entries.find(({ entry }) => entry === 'loaded')?.weight).toBe(3);
  await page.reload();
  await mapStep(page, 'train').click();
  await choose();
  await expect(entries).toHaveCount(2);
  await expect(entries.nth(0).getByRole('textbox')).toHaveValue('1');
  await expect(weight).toHaveValue('3');
});
