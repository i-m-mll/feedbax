import { expect, test } from './fixtures/studio';
import {
  analysisDocumentSchemaId, type StudioAnalyzeAuthoring, type StudioProjectDocument,
} from '../../src/generated/studioContracts';
import { mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { pick } from './fixtures/controls';
import { payloadOf } from './fixtures/stored';

test.use({ viewport: { width: 1440, height: 900 } });

// Catches a member chosen by label that is stored by its label, which a rename of its step would break: the selection
// rewritten, no longer matched, or shown under the old name.
test('a figure layer selects a stack member by label and keeps it when the member is renamed', async ({ page, request, studio }) => {
  const project: string = JSON.parse(await runProjectFixture(
    'web.e2e.studio.fixtures.canonical_evaluate', 'seed-member-figure', studio.home, 'figure-member',
  ));
  const path = '/api/projects/' + project;
  const mutation = (method: string, route: string) => page.waitForResponse((response) =>
    response.request().method() === method && new URL(response.url()).pathname === route);
  const inspector = page.getByRole('complementary', { name: 'Inspector', exact: true });
  const member = inspector.getByRole('combobox', { name: 'Member', exact: true });
  /** Opens the figure's one layer, the first of its parts. */
  async function openLayer() {
    await mapStep(page, 'analyze').click();
    await page.getByRole('tab', { name: 'Figures', exact: true }).click();
    await page.getByRole('tabpanel', { name: 'Figures', exact: true }).getByRole('button', { name: 'Positions', exact: true }).click();
    await inspector.getByRole('tree', { name: 'Layers', exact: true }).getByRole('treeitem').first().click();
  }
  async function selection() {
    const { snapshot } = await (await request.get(path + '/open')).json() as StudioProjectDocument;
    const view = payloadOf(snapshot, 'analysis', analysisDocumentSchemaId).views!.positions;
    if (!('figure' in view) || !('layers' in view.figure)) throw new Error('Positions has no figure of its own');
    const { line } = view.figure.layers;
    return { revision: snapshot.revision, select: 'select' in line ? line.select : undefined };
  }
  const chosen = { checkpoint: { index: 0 }, member: 'second/default' };

  await page.goto('/?project=' + encodeURIComponent(project));
  await openLayer();
  const saved = mutation('PATCH', path);
  await pick(member, 'Loud room');
  expect((await saved).ok()).toBe(true);
  expect((await selection()).select).toEqual(chosen);

  await mapStep(page, 'second').click();
  await mapStep(page, 'second').press('F2');
  const name = page.locator('[data-map-step="second"]').getByRole('textbox', { name: /^Rename / });
  await name.fill('Loud hall');
  const renamed = mutation('POST', path + '/members/command');
  await name.press('Enter');
  expect((await renamed).ok()).toBe(true);

  await openLayer();
  await expect(member).toHaveText('Loud hall');
  const { revision, select } = await selection();
  expect(select).toEqual(chosen);
  const reviewed = await request.post(path + '/authoring/analyze', {
    data: { revision, key: { variant: 'default', step: 'analyze', row: 'default' } },
  });
  expect((await reviewed.json() as StudioAnalyzeAuthoring).problems).toEqual([]);
});
