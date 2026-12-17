import { expect, test } from './fixtures/studio';
import type { APIRequestContext, Locator, Page } from '@playwright/test';
import type { ModelAddress, StudioProjectDocument, StudioProjectSnapshot } from '../../src/generated/studioContracts';
import { modelDocumentSchemaId } from '../../src/generated/studioContracts';
import { mapCard, mapStep, runProjectFixture, seedManagedProject } from './fixtures/canonicalTrain';
import { modelViewDelayStart } from './fixtures/seeds/modelViewSigns';
import { payloadOf, storedDocument, storedStep } from './fixtures/stored';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { detailsDrawer, tab } from './fixtures/page';

const opacity = (element: Locator) => element.evaluate((node) => Number(getComputedStyle(node).opacity));
const primaryModel = (page: Page) => page.locator('[data-slot="primary"]').getByRole('tabpanel', { name: studioName('model'), exact: true });

// Catches a wire or port listed among the components (or a composite's interior split out of its row), a delay's start
// value drawn as a second wire while nothing selects it, across its stub when selected, or as a line beside the wire that
// already runs from it (or with neither stub nor line), port types drawn on every port with no way to show them, and a
// hover-only item that sits between a port's symbol and its title or shifts the row when it appears.
test('the Outline groups the root graph, a start value is a stub until selected, and types show on hover or by Types', async ({ page, request }) => {
  const { snapshot } = await seedManagedProject(request, await modelViewDelayStart());
  const model = primaryModel(page);

  await page.goto(`/?project=${snapshot.project_id}`);
  await mapStep(page, 'train').click();
  await page.keyboard.press('Meta+2');

  const outline = detailsDrawer(page).getByRole('region', { name: studioName('outline'), exact: true });
  await expect(outline.getByRole('treeitem').first()).toBeVisible();
  const groups = await outline.getByRole('tree').evaluateAll((trees) => trees.map((tree) =>
    [...tree.querySelectorAll('[role="treeitem"][aria-level="1"]')].map((row) =>
      (JSON.parse(row.getAttribute('data-node')!) as ModelAddress).element.kind)));
  const kinds = groups.map((rows) => [...new Set(rows)]);
  expect(kinds.every((rows) => rows.length === 1)).toBe(true);
  expect(kinds.map(([kind]) => kind)).toEqual(['port', 'component', 'wire'].filter((kind) => kinds.some(([shown]) => shown === kind)));
  expect(kinds.flat()).toEqual(expect.arrayContaining(['component', 'wire']));

  const line = model.locator('.react-flow__edge [data-delay-start]');
  const driveLine = model.locator('.react-flow__edge[data-id="drive"] [data-delay-start]');
  const stub = model.locator('.studio-model-delay-start');
  await expect(stub).toHaveCount(2);
  await expect(line).toHaveCount(0);
  // The delays are drawn in the document's wire order: `decode`'s, which reads its own source, then `drive`'s.
  await stub.last().locator('..').getByRole('button').click();
  await expect(driveLine).toHaveCount(1);
  await expect(stub).toHaveCount(1);
  await stub.locator('..').getByRole('button').click();
  await expect(stub).toHaveCount(2);
  await expect(line).toHaveCount(0);
  await model.locator('.react-flow__pane').click({ position: { x: 8, y: 8 } });
  await expect(line).toHaveCount(0);
  await expect(stub).toHaveCount(2);

  const port = model.locator('[data-id="plant"] [data-handleid="output:effector"]').locator('..');
  const other = model.locator('[data-id="@inputs"] .studio-model-port').first();
  await expect(port.locator('.studio-model-port-type')).toHaveText(/\S/);
  expect(await opacity(port.locator('.studio-model-port-type'))).toBe(0);
  const boxes = () => Promise.all(['.react-flow__handle', '[data-port-name]', '.studio-model-port-type']
    .map((selector) => port.locator(selector).boundingBox().then((box) => box!)));
  const [handle, name, type] = await boxes();
  const outward = (box: { x: number }) => Math.abs(box.x - handle.x);
  expect(outward(type)).toBeGreaterThan(outward(name));
  await port.hover();
  await expect.poll(() => opacity(port.locator('.studio-model-port-type'))).toBe(1);
  expect((await boxes())[1]).toEqual(name);
  expect(await opacity(other.locator('.studio-model-port-type'))).toBe(0);
  const types = model.getByRole('button', { name: studioName('portTypes'), exact: true });
  await types.click();
  await expect(types).toHaveAttribute('aria-pressed', 'true');
  await model.locator('.react-flow__pane').hover({ position: { x: 8, y: 8 } });
  await expect.poll(() => model.locator('.studio-model-port-type').evaluateAll((marks) =>
    marks.every((mark) => getComputedStyle(mark).opacity === '1'))).toBe(true);
});

// Catches an Evaluate's Model shown without saying it cannot be edited there, naming a step other than the Train whose
// Model it is, or naming it without leading to it; and the Train's own Model marked as if it were read-only.
test("a step's Model view says when the Model is another step's", async ({ page, request, studio }) => {
  const { snapshot } = await openStoredModel(request, studio.home, 'variant');
  const slot = page.locator('[data-slot="primary"]');
  const mark = slot.locator('[data-model-read-only]');
  const library = detailsDrawer(page).getByRole('textbox', { name: studioName('searchLibrary'), exact: true });

  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'baseline').click();
  await tab(page, 'model').click();
  await expect(primaryModel(page).locator('.react-flow__node').first()).toBeVisible();
  await expect(mark).toHaveCount(1);
  await expect(mark).toContainText(new RegExp(`\\b${storedStep(snapshot, 'train')!.label}$`));
  await expect(library).toHaveCount(0);

  await mark.getByRole('button', { name: storedStep(snapshot, 'train')!.label, exact: true }).click();
  await expect(library).toBeVisible();
  await expect(mark).toHaveCount(0);
});

/**
 * The project once the Service has heard of the stored-model fixture's files, which it learns of from the operating
 * system a moment after they are written: until then a read answers the project as it was. `steps` are the steps the
 * fixture writes that the spec reads.
 */
async function openStoredModel(request: APIRequestContext, home: string, scope: string, steps = ['train']) {
  const seeded = await seedManagedProject(request, []);
  await runProjectFixture('web.e2e.studio.fixtures.stored_model', home, seeded.configuration.project, scope);
  const read = async () => {
    const opened = await request.post(`${seeded.projectPath}/op/readProjectOpened`, { data: {} });
    expect(opened.ok(), await opened.text()).toBe(true);
    return (await opened.json() as StudioProjectDocument).snapshot;
  };
  const written = (snapshot: StudioProjectSnapshot) =>
    storedDocument(snapshot, 'reach-model') !== undefined && steps.every((step) => storedStep(snapshot, step) !== undefined);
  await expect.poll(async () => written(await read())).toBe(true);
  return { snapshot: await read(), read };
}

const modelComponents = (snapshot: StudioProjectSnapshot) =>
  Object.keys(payloadOf(snapshot, 'reach-model', modelDocumentSchemaId).interior.components ?? {});

// Catches a Train's one run, selected from its run cell, leaving the Model's structure read-only (no Library, a component
// added nowhere) although the run is the whole step.
test("a selection of a step's every run edits its Model's structure", async ({ page, request, studio }) => {
  const { snapshot, read } = await openStoredModel(request, studio.home, 'plain');
  const drawer = detailsDrawer(page);
  const before = modelComponents(snapshot);

  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapCard(page, 'train').locator('[data-result-run]').click();
  await tab(page, 'model').click();
  await expect(primaryModel(page).locator('.react-flow__node').first()).toBeVisible();
  await expect(page.locator('[data-slot="primary"] [data-model-read-only]')).toHaveCount(0);
  await drawer.getByRole('textbox', { name: studioName('searchLibrary'), exact: true }).fill('Linear');
  await drawer.getByRole('option', { name: studioName('linear'), exact: true }).first().dblclick();
  await expect.poll(async () => modelComponents(await read()).length).toBe(before.length + 1);
});

// Catches one run of a swept Train refusing the Model's structure without saying so, a sign that does not lead to the
// step, and a selection of all the step's runs kept read-only.
test("a selection of some of a step's runs says where its Model's structure is edited", async ({ page, request, studio }) => {
  const { snapshot } = await openStoredModel(request, studio.home, 'train-sweep');
  const slot = page.locator('[data-slot="primary"]');
  const mark = slot.locator('[data-model-read-only]');
  const library = detailsDrawer(page).getByRole('textbox', { name: studioName('searchLibrary'), exact: true });
  const runs = mapCard(page, 'train').locator('[data-result-run]');

  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await expect(runs).toHaveCount(2);
  await runs.first().click();
  await tab(page, 'model').click();
  await expect(primaryModel(page).locator('.react-flow__node').first()).toBeVisible();
  await expect(mark).toHaveCount(1);
  await expect(library).toHaveCount(0);
  await runs.last().click({ modifiers: ['Meta'] });
  await expect(mark).toHaveCount(0);
  await expect(library).toBeVisible();

  await runs.first().click();
  await mark.getByRole('button', { name: storedStep(snapshot, 'train')!.label, exact: true }).click();
  await expect(mapStep(page, 'train')).toHaveAttribute('aria-current', 'step');
  await expect(mark).toHaveCount(0);
  await expect(library).toBeVisible();
});

// Catches a Model whose structure is refused because a step that uses it is taken out of the edit, with a sign that
// points at the selected step (which changes nothing) instead of the step left out, or a sign whose control changes
// the selection rather than putting the step back.
test("a Model edit that leaves out one of its steps says which, and puts it back", async ({ page, request, studio }) => {
  const { snapshot } = await openStoredModel(request, studio.home, 'two-trains', ['train', 'second']);
  const mark = page.locator('[data-slot="primary"] [data-model-read-only]');
  const library = detailsDrawer(page).getByRole('textbox', { name: studioName('searchLibrary'), exact: true });
  const second = mapStep(page, 'second');

  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'train').click();
  await tab(page, 'model').click();
  await expect(library).toBeVisible();
  await expect(second).toHaveAttribute('aria-pressed', 'true');
  await second.click({ modifiers: ['Meta'] });
  await expect(second).toHaveAttribute('aria-pressed', 'false');
  await expect(library).toHaveCount(0);
  await mark.getByRole('button', { name: storedStep(snapshot, 'second')!.label, exact: true }).click();
  await expect(second).toHaveAttribute('aria-pressed', 'true');
  await expect(library).toBeVisible();
  await expect(mark).toHaveCount(0);
  await expect(mapStep(page, 'train')).toHaveAttribute('aria-current', 'step');
});
