import { expect, test } from './fixtures/studio';
import { analysisDocumentSchemaId, type StudioProjectDocument } from '../../src/generated/studioContracts';
import { mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { pick } from './fixtures/controls';
import { analyzeCatalog } from './fixtures/serviceViews';
import { payloadOf } from './fixtures/stored';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { tab, windowInspector } from './fixtures/page';

// Catches a member chosen by label that is stored by its label, which a rename of its step would break: the selection
// rewritten, no longer matched, or shown under the old name.
test('a figure layer selects a stack member by label and keeps it when the member is renamed', { tag: '@slow' }, async ({ page, request, studio }) => {
  const project: string = JSON.parse(await runProjectFixture(
    'web.e2e.studio.fixtures.canonical_evaluate', 'seed-member-figure', studio.home, 'figure-member',
  ));
  const path = '/api/projects/' + project;
  const mutation = (method: string, route: string) => page.waitForResponse((response) =>
    response.request().method() === method && new URL(response.url()).pathname === route);
  const inspector = windowInspector(page);
  const member = inspector.getByRole('combobox', { name: 'Member', exact: true });
  /** Opens the figure's one layer, the first of its parts. */
  async function openLayer() {
    await mapStep(page, 'analyze').click();
    await tab(page, 'figures').click();
    await page.getByRole('tabpanel', { name: studioName('figures'), exact: true }).getByRole('button', { name: 'Positions', exact: true }).click();
    await inspector.getByRole('tree', { name: studioName('layers'), exact: true }).getByRole('treeitem').first().click();
  }
  async function selection() {
    const { snapshot } = await (await request.post(path + '/op/readProjectOpened', { data: {} })).json() as StudioProjectDocument;
    const view = payloadOf(snapshot, 'analysis', analysisDocumentSchemaId).views!.positions;
    if (!('figure' in view) || !('layers' in view.figure)) throw new Error('Positions has no figure of its own');
    const { line } = view.figure.layers;
    return 'select' in line ? line.select : undefined;
  }
  const chosen = { checkpoint: { index: 0 }, member: 'second/default' };

  await page.goto('/?project=' + encodeURIComponent(project));
  await openLayer();
  await inspector.getByRole('button', { name: studioName('addSelection'), exact: true }).click();
  await page.getByRole('menuitem', { name: 'Member', exact: true }).click();
  const saved = mutation('PATCH', path);
  await pick(member, 'Loud room');
  expect((await saved).ok()).toBe(true);
  expect(await selection()).toEqual(chosen);

  await mapStep(page, 'second').click();
  await mapStep(page, 'second').press('F2');
  const name = page.locator('[data-map-step="second"]').getByRole('textbox', { name: /^Rename / });
  await name.fill('Loud hall');
  const renamed = mutation('POST', path + '/op/commandProjectMember');
  await name.press('Enter');
  expect((await renamed).ok()).toBe(true);

  await openLayer();
  await expect(member).toHaveText('Loud hall');
  expect(await selection()).toEqual(chosen);
  expect((await analyzeCatalog(request, path, 'analyze')).problems).toEqual([]);
});
