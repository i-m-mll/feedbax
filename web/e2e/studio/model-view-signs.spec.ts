import { expect, test } from './fixtures/studio';
import type { Locator, Page } from '@playwright/test';
import type { ModelAddress, StudioProjectDocument } from '../../src/generated/studioContracts';
import { mapStep, runProjectFixture, seedManagedProject } from './fixtures/canonicalTrain';
import { modelViewDelayStart } from './fixtures/seeds/modelViewSigns';
import { storedStep } from './fixtures/stored';

test.use({ viewport: { width: 1440, height: 900 } });

const opacity = (element: Locator) => element.evaluate((node) => Number(getComputedStyle(node).opacity));
const primaryModel = (page: Page) => page.locator('[data-slot="primary"]').getByRole('tabpanel', { name: 'Model', exact: true });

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

  const outline = page.getByRole('complementary', { name: 'Details Drawer', exact: true }).getByRole('region', { name: 'Outline', exact: true });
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
  const types = model.getByRole('button', { name: 'Types', exact: true });
  await types.click();
  await expect(types).toHaveAttribute('aria-pressed', 'true');
  await model.locator('.react-flow__pane').hover({ position: { x: 8, y: 8 } });
  await expect.poll(() => model.locator('.studio-model-port-type').evaluateAll((marks) =>
    marks.every((mark) => getComputedStyle(mark).opacity === '1'))).toBe(true);
});

// Catches an Evaluate's Model shown without saying it cannot be edited there, or naming a step other than the Train whose
// Model it is; and the Train's own Model marked as if it were read-only.
test("a step's Model view says when the Model is another step's", async ({ page, request, studio }) => {
  const seeded = await seedManagedProject(request, []);
  await runProjectFixture('web.e2e.studio.fixtures.stored_model', studio.home, seeded.configuration.project, 'variant');
  const opened = await request.get(`${seeded.projectPath}/open`);
  expect(opened.ok(), await opened.text()).toBe(true);
  const { snapshot } = await opened.json() as StudioProjectDocument;
  const slot = page.locator('[data-slot="primary"]');
  const mark = slot.locator('[data-model-read-only]');
  const library = page.getByRole('complementary', { name: 'Details Drawer', exact: true }).getByRole('textbox', { name: 'Search Library', exact: true });

  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'baseline').click();
  await page.getByRole('tab', { name: 'Model', exact: true }).click();
  await expect(primaryModel(page).locator('.react-flow__node').first()).toBeVisible();
  await expect(mark).toHaveCount(1);
  await expect(mark).toContainText(new RegExp(`\\b${storedStep(snapshot, 'train')!.label}$`));
  await expect(library).toHaveCount(0);

  await mapStep(page, 'train').click();
  await page.getByRole('tab', { name: 'Model', exact: true }).click();
  await expect(library).toBeVisible();
  await expect(mark).toHaveCount(0);
});
