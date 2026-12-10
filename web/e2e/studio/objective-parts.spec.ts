import { expect, test } from './fixtures/studio';
import type { APIRequestContext, Page } from '@playwright/test';
import { objectiveDocumentSchemaId } from '../../src/generated/studioContracts';
import { enter, fixture, mapStep, seedManagedProject } from './fixtures/canonicalTrain';
import { payloadOf } from './fixtures/stored';
import { trialView } from './fixtures/trialFields';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { readSaved, tab, windowInspector } from './fixtures/page';

/** The ordinary Train project open on its Objective view, whose one term penalises a quantity's squared size. */
async function open(page: Page, request: APIRequestContext) {
  const files = await fixture('ordinary-files', '2');
  const { snapshot, projectPath } = await seedManagedProject(request, files);
  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'train').click();
  await tab(page, 'objective').click();
  const terms = async () => {
    const saved = await readSaved(request, projectPath);
    return Object.values(payloadOf(saved, 'simple-reaches-objective', objectiveDocumentSchemaId).terms ?? {});
  };
  /** Whether the Service applies each term, in order. */
  const enabled = async () => Object.values((await trialView(request, snapshot.project_id)).objective_term_values).map((term) => term.enabled);
  const table = page.locator('[data-slot="primary"]').getByRole('table', { name: studioName('objectiveTerms'), exact: true });
  const inspector = windowInspector(page);
  /** The label the Service gives expression function `id`. */
  const functionLabel = async (id: string) => Object.values((await trialView(request, snapshot.project_id)).function_lists ?? {})
    .flat().find((entry) => entry.id === id)!.label;
  return { table, inspector, terms, enabled, functionLabel };
}

// Catches a penalty swap that retypes or loses the operand, adds an argument, or touches another field of the term;
// and a Formula that cannot be reached again from a Draw chosen around it (the owner's annotation 4).
test("a Measure's outer penalty is chosen in its parts, and a kind is left as it was entered", { tag: '@slow' }, async ({ page, request }) => {
  const { table, inspector, terms, functionLabel } = await open(page, request);
  const [before] = await terms();
  const measure = table.getByRole('textbox', { name: studioName('measure'), exact: true });
  await expect(measure).toHaveValue(/^sqnorm\(.+\)$/);
  const operand = (await measure.inputValue()).slice('sqnorm('.length, -1);
  await measure.click();
  await inspector.getByRole('combobox', { name: studioName('function'), exact: true }).click();
  await expect(page.getByRole('option')).not.toContainText(['sub']);
  await page.getByRole('option', { name: await functionLabel('huber'), exact: true }).click();
  await expect(measure).toHaveValue(`huber(${operand})`);
  await expect.poll(async () => (await terms())[0].measure).not.toEqual(before.measure);
  const [after] = await terms();
  expect({ ...after, measure: undefined }).toEqual({ ...before, measure: undefined });

  const weight = table.getByRole('textbox', { name: studioName('weight'), exact: true });
  const formula = '2 * 0.5';
  await enter(weight, formula);
  await expect.poll(async () => (await terms())[0].weight).not.toEqual(before.weight);
  await table.getByRole('button', { name: 'Weight kind: Formula', exact: true }).click();
  await page.getByRole('menuitemradio', { name: studioName('draw'), exact: true }).click();
  // The drawn family's first parameter, as the sampler registry labels it.
  const mean = 'Mean';
  await expect(inspector.getByRole('textbox', { name: mean, exact: true })).toHaveValue(formula);
  await table.getByRole('button', { name: 'Weight kind: Draw', exact: true }).click();
  await expect(page.getByRole('menuitemradio', { name: studioName('draw'), exact: true })).toBeChecked();
  await page.getByRole('menuitemradio', { name: studioName('formula'), exact: true }).click();
  await expect(weight).toHaveValue(formula);
  await expect(weight).toBeFocused();
  await expect(table.getByRole('button', { name: 'Weight kind: Formula', exact: true })).toBeVisible();
  await expect(inspector.getByRole('textbox', { name: mean, exact: true })).toHaveCount(0);

  // A Shape made from the Weight holds it, and draws its curve over the term's steps in the trial the clock shows.
  await table.getByRole('button', { name: 'Weight kind: Formula', exact: true }).click();
  await page.getByRole('menuitemradio', { name: studioName('shape'), exact: true }).click();
  await expect(weight).toHaveValue(`hold(${formula})`);
  await expect(inspector.getByRole('region', { name: 'Weight field', exact: true }).getByRole('combobox', { name: studioName('function'), exact: true })).toHaveText(await functionLabel('hold'));
  await expect(inspector.getByRole('img', { name: 'Weight curve', exact: true })).toBeVisible();
});

// Catches a menu whose view the service no longer holds left without its functions, instead of read again from a
// reloaded view.
test('a function menu of a view the service no longer holds is read again from the reloaded view', async ({ page, request }) => {
  const { table, inspector, functionLabel } = await open(page, request);
  const huber = await functionLabel('huber');
  const contexts: string[] = [];
  let expired = false;
  await page.route((url) => url.pathname.endsWith('/authoring/trials/expression-menu'), async (route) => {
    contexts.push((route.request().postDataJSON() as { view: string }).view);
    if (expired) return route.fallback();
    expired = true;
    await route.fulfill({ status: 409, json: { detail: { code: 'trial_view_unavailable', message: 'Reload' } } });
  });
  await table.getByRole('textbox', { name: studioName('measure'), exact: true }).click();
  await inspector.getByRole('combobox', { name: studioName('function'), exact: true }).click();
  await expect(page.getByRole('option', { name: huber, exact: true })).toBeVisible();
  expect(contexts).toHaveLength(2);
  expect(contexts[1]).not.toBe(contexts[0]);
});

// Catches an Add Term that is not where the new row appears, a new row that is not selected, and a Measure the user
// must find before typing it.
test('Add Term at the foot of the Term column adds a row with its Measure focused', async ({ page, request }) => {
  const { table, terms } = await open(page, request);
  await expect(table.getByRole('row')).toHaveCount(3);
  const add = table.getByRole('button', { name: studioName('addTerm'), exact: true });
  await expect(add).toBeVisible();
  await add.click();
  await page.getByRole('menuitem', { name: studioName('goal'), exact: true }).click();
  await expect.poll(async () => (await terms()).length).toBe(2);
  const row = table.getByRole('row').nth(2);
  await expect(row.getByRole('textbox', { name: 'Rename Goal', exact: true })).toHaveValue('Goal');
  await expect(row.getByRole('textbox', { name: studioName('measure'), exact: true })).toBeFocused();
  await expect(row.getByRole('textbox', { name: studioName('measure'), exact: true })).toHaveValue('sqnorm(goal)');
});

// Catches an Enabled check pushed off a narrow table by the Inspector, a shipped term whose Enabled cannot be turned
// off, an unnamed term whose Term cell is blank, and an Inspector whose fields move to put the clicked one first.
test('with the Inspector open, an unnamed term shows its name and its Enabled check turns it off', async ({ page, request }) => {
  await page.setViewportSize({ width: 1024, height: 760 });
  const { table, inspector, terms, enabled } = await open(page, request);
  const [before] = await terms();
  expect(before!.label).toBeUndefined();
  await expect(table.getByRole('textbox', { name: 'Rename Term 1', exact: true })).toHaveAttribute('placeholder', 'Term 1');
  await table.getByRole('textbox', { name: studioName('measure'), exact: true }).click();
  const labels = () => inspector.locator('.value-field, [role="group"]').evaluateAll((fields) =>
    fields.map((field) => field.getAttribute('aria-label')).filter(Boolean));
  const order = await labels();
  expect(order.length).toBeGreaterThan(3);

  const check = table.getByRole('checkbox');
  const box = (await table.evaluate((element) => element.parentElement!.getBoundingClientRect().toJSON())) as DOMRect;
  const shown = (await check.boundingBox())!;
  expect(shown.x + shown.width).toBeLessThanOrEqual(box.x + box.width);
  await check.click();
  await expect.poll(enabled).toEqual([false]);
  expect(await labels()).toEqual(order);
});

// Catches an inspector that keeps showing the previous step's selected term after another step is chosen on the map,
// here an Evaluate scored by that same Objective.
test("choosing another step shows that step, not the last step's selected term", async ({ page, request }) => {
  const { table, inspector } = await open(page, request);
  await page.getByRole('button', { name: studioName('newStep'), exact: true }).click();
  await page.getByRole('menu').getByRole('menuitem', { name: studioName('evaluate'), exact: true }).click();
  await expect(mapStep(page, 'evaluate')).toBeVisible();
  await mapStep(page, 'train').click();
  await tab(page, 'objective').click();
  await table.getByRole('textbox', { name: studioName('measure'), exact: true }).click();
  const term = inspector.getByRole('combobox', { name: studioName('function'), exact: true });
  await expect(term).toBeVisible();
  await mapStep(page, 'evaluate').click();
  await expect(tab(page, 'objective')).toHaveAttribute('aria-selected', 'true');
  await expect(table.getByRole('row', { name: /^Term/ }).first()).toBeVisible();
  await expect(term).toHaveCount(0);
});
