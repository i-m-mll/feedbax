import { rm, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import type { Request } from '@playwright/test';
import type { ModelConnectionReviewRequest, StudioPlanStructure } from '../../src/generated/studioContracts';
import { expect, test } from './fixtures/studio';
import { addFromLibrary, edited, newModel } from './fixtures/newModel';
import { detailsDrawer, readSaved } from './fixtures/page';
import { studioName } from '../../src/components/activity/studioVocabulary';

test.use({ studioBackend: 'held' });

// Catches a wire's review that ends when the Model's step compiles during the drag, after which the inputs the wire can
// feed are no longer offered and a drop makes no wire; and a review sent for a run the saved revision's plan has yet to
// name, so that the drag reviews the earlier revision's run and then again once the step compiles; and a wait on that run
// that leaves the step to the compile session's own order.
test('a wire dragged while its step compiles is reviewed once, for the run the step then names', { tag: '@slow' }, async ({ page, request, studio }) => {
  const model = await newModel(page);
  const projectPath = `/api/projects/${new URL(page.url()).searchParams.get('project')!}`;
  const cell = await addFromLibrary(page, model, 'GRU');
  const readout = await addFromLibrary(page, model, 'Linear');
  // The gate holds the session inside a step, so it is written once the session has compiled every step of this revision.
  const compiled = async (revision: string) => {
    const response = await request.get(`${projectPath}/plan-structure`, { params: { revision } });
    return ((await response.json()) as StudioPlanStructure).pending ?? [];
  };
  const { revision: before } = await readSaved(request, projectPath);
  await expect.poll(() => compiled(before)).toEqual([]);
  // The gate names no step, so the step that makes this Model does not compile the next edit until it is removed.
  const gate = join(studio.home, 'compile-gate');
  await writeFile(gate, 'none');
  const asked: string[] = [];
  page.on('request', (sent) => {
    const url = new URL(sent.url());
    if (url.pathname === `${projectPath}/plan-step`) asked.push(`${url.searchParams.get('revision')} ${url.searchParams.get('step')}`);
  });
  await edited(page, async () => {
    const drawer = detailsDrawer(page);
    await drawer.getByRole('textbox', { name: studioName('searchLibrary'), exact: true }).fill('Linear');
    await drawer.getByRole('listbox', { name: 'Runtime', exact: true }).getByRole('option', { name: studioName('linear'), exact: true }).dblclick();
  });
  const { revision } = await readSaved(request, projectPath);
  expect(await compiled(revision)).not.toEqual([]);

  // The canvas keeps drawing the Model and its ports while the step is pending.
  await expect(model.locator('.react-flow__node')).toHaveCount(5);
  await expect(readout.locator('.studio-model-port')).not.toHaveCount(0);

  const reviews: Request[] = [];
  page.on('request', (sent) => { if (new URL(sent.url()).pathname === `${projectPath}/op/reviewModelConnections`) reviews.push(sent); });
  const from = (await cell.locator('[data-handleid="output:output"]').boundingBox())!;
  const pane = (await model.locator('.react-flow__pane').boundingBox())!;
  await page.mouse.move(from.x + from.width / 2, from.y + from.height / 2);
  await page.mouse.down();
  await page.mouse.move(pane.x + pane.width * 0.5, pane.y + pane.height * 0.1, { steps: 4 });
  await expect(model.locator('.react-flow__connectionline')).toHaveCount(1);
  expect(reviews).toEqual([]);
  // The wait asks the compile session for the step, rather than leaving it to the session's own order.
  expect(asked).toEqual([`${revision} train`]);

  await rm(gate);
  await expect(readout.locator('.studio-model-port[data-verdict="allowed"]')).toHaveCount(1);
  expect(reviews.map((sent) => {
    const { revision: reviewed, run } = sent.postDataJSON() as ModelConnectionReviewRequest;
    return { reviewed, step: run?.step };
  })).toEqual([{ reviewed: revision, step: 'train' }]);
  await page.mouse.up();
});
