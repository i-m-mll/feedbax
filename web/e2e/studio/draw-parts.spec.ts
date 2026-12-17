import { expect, test } from './fixtures/studio';
import type { APIRequestContext, Page } from '@playwright/test';
import type { StoredExpression } from '../../src/generated/studioContracts';
import { enter, mapStep, seedManagedProject } from './fixtures/canonicalTrain';
import { drawPartsWeighted } from './fixtures/seeds/drawParts';
import { trialView } from './fixtures/trialFields';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { tab, windowInspector } from './fixtures/page';

/** A uniform draw as its seed stores it. */
const uniform = (low: number, high: number) => `U(${low}, ${high})`;

/** The ordinary Train project with its Objective's first term weighted by `weight`, open on the Objective view. */
async function open(page: Page, request: APIRequestContext, weight: StoredExpression) {
  const { snapshot } = await seedManagedProject(request, await drawPartsWeighted(weight));
  const writes: unknown[] = [];
  page.on('request', (sent) => {
    if (sent.method() === 'POST' && sent.url().endsWith('/op/readTrialAuthoring') && sent.postDataJSON()?.change) writes.push(sent.postDataJSON().change);
  });
  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'train').click();
  await tab(page, 'objective').click();
  /** The term's Weight as the Service shows it. */
  const weightOf = async () => (await trialView(request, snapshot.project_id)).fields
    .find(({ path }) => /^\/objective\/terms\/[^/]+\/weight$/.test(path))?.text;
  const table = page.locator('[data-slot="primary"]').getByRole('table', { name: studioName('objectiveTerms'), exact: true });
  const inspector = windowInspector(page);
  return { table, inspector, writes, weightOf };
}

// Catches parts that do not round-trip to the text: a part read from the wrong argument, an edit that writes a draw
// other than the one shown, and a family change that writes a draw before its parameters are filled.
test('a draw in the Inspector shows its parts, and an edit of a part writes its text', async ({ page, request }) => {
  const { table, inspector, writes, weightOf } = await open(page, request, uniform(0.3, 1));
  await table.getByRole('row').nth(1).getByRole('rowheader').click();
  await expect(inspector.getByRole('textbox', { name: studioName('weight'), exact: true })).toHaveValue('U(0.3, 1)');
  await expect(inspector.getByRole('combobox', { name: studioName('family'), exact: true })).toHaveText('Uniform');
  await expect(inspector.getByRole('textbox', { name: 'Low', exact: true })).toHaveValue('0.3');
  await expect(inspector.getByRole('textbox', { name: 'High', exact: true })).toHaveValue('1');
  await expect(inspector.getByRole('img', { name: 'Weight density', exact: true })).toBeVisible();

  await enter(inspector.getByRole('textbox', { name: 'High', exact: true }), '2');
  await expect.poll(weightOf).toBe(uniform(0.3, 2));
  await expect(inspector.getByRole('textbox', { name: studioName('weight'), exact: true })).toHaveValue('U(0.3, 2)');

  const written = writes.length;
  await inspector.getByRole('combobox', { name: studioName('family'), exact: true }).click();
  await page.getByRole('option', { name: 'Normal', exact: true }).click();
  // The Normal family's parameter, as the sampler registry labels it.
  const mean = 'Mean';
  await expect(inspector.getByRole('textbox', { name: mean, exact: true })).toHaveValue('');
  await expect(inspector.getByRole('textbox', { name: 'SD', exact: true })).toHaveValue('');
  await enter(inspector.getByRole('textbox', { name: mean, exact: true }), '1');
  await expect(inspector.getByRole('textbox', { name: mean, exact: true })).toHaveValue('1');
  expect(writes).toHaveLength(written);
  expect(await weightOf()).toBe(uniform(0.3, 2));
  await enter(inspector.getByRole('textbox', { name: 'SD', exact: true }), '0.2');
  await expect.poll(weightOf).toBe('N(1, 0.2)');
  await expect(inspector.getByRole('textbox', { name: studioName('weight'), exact: true })).toHaveValue('N(1, 0.2)');
});

// Catches a table cell whose parts are not shown where the owner chose (the Inspector), a part edit that writes
// elsewhere than the cell's value, and a density strip drawn in the narrow cell.
test('selecting a Weight cell that holds a draw shows its parts in the Inspector, and an edit there writes the cell', async ({ page, request }) => {
  const { table, inspector, weightOf } = await open(page, request, uniform(0.5, 2));
  const cell = table.getByRole('textbox', { name: studioName('weight'), exact: true });
  await expect(cell).toHaveValue('U(0.5, 2)');
  await cell.click();
  await expect(inspector.getByRole('textbox', { name: 'Low', exact: true })).toHaveValue('0.5');
  await expect(inspector.getByRole('textbox', { name: 'High', exact: true })).toHaveValue('2');
  await expect(table.getByRole('button', { name: 'Weight kind: Draw', exact: true })).toBeVisible();
  await expect(table.getByRole('img', { name: 'Weight density', exact: true })).toHaveCount(0);

  await enter(inspector.getByRole('textbox', { name: 'Low', exact: true }), '1');
  await expect.poll(weightOf).toBe(uniform(1, 2));
  await expect(cell).toHaveValue('U(1, 2)');
});
