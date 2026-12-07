import { rm, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import type { StudioPlanStructure } from '../../src/generated/studioContracts';
import { expect, test } from './fixtures/studio';
import { addFromLibrary, edited, newModel } from './fixtures/newModel';
import { readSaved } from './fixtures/studioKeyboard';

test.use({ viewport: { width: 1440, height: 900 }, studioBackend: 'held' });

// Catches a wire's review that ends when the Model's step compiles during the drag, after which the inputs the wire can
// feed are no longer offered and a drop makes no wire.
test('a wire dragged while its step compiles offers the inputs it can feed', async ({ page, request, studio }) => {
  const model = await newModel(page);
  const projectPath = `/api/projects/${new URL(page.url()).searchParams.get('project')!}`;
  const cell = await addFromLibrary(page, model, 'GRU');
  const readout = await addFromLibrary(page, model, 'Linear');
  // The gate holds the session inside a step, so it is written once the session has compiled every step of this revision.
  const { revision } = await readSaved(request, projectPath);
  await expect.poll(async () => {
    const response = await request.get(`${projectPath}/plan-structure`, { params: { revision } });
    return ((await response.json()) as StudioPlanStructure).pending ?? [];
  }).toEqual([]);
  // The gate names no step, so the step that makes this Model does not compile the next edit until it is removed.
  const gate = join(studio.home, 'compile-gate');
  await writeFile(gate, 'none');
  await edited(page, async () => {
    const drawer = page.getByRole('complementary', { name: 'Details Drawer', exact: true });
    await drawer.getByRole('textbox', { name: 'Search Library', exact: true }).fill('Linear');
    await drawer.getByRole('listbox', { name: 'Runtime', exact: true }).getByRole('option', { name: 'Linear', exact: true }).dblclick();
  });

  const from = (await cell.locator('[data-handleid="output:output"]').boundingBox())!;
  const pane = (await model.locator('.react-flow__pane').boundingBox())!;
  const review = () => page.waitForResponse((response) => new URL(response.url()).pathname.endsWith('/model/connections'));
  const reviewed = review();
  await page.mouse.move(from.x + from.width / 2, from.y + from.height / 2);
  await page.mouse.down();
  await page.mouse.move(pane.x + pane.width * 0.5, pane.y + pane.height * 0.1, { steps: 4 });
  expect((await reviewed).ok()).toBe(true);
  const reviewedAgain = review();
  await rm(gate);
  expect((await reviewedAgain).ok()).toBe(true);
  await expect(readout.locator('.studio-model-port[data-verdict="allowed"]')).toHaveCount(1);
  await page.mouse.up();
});
