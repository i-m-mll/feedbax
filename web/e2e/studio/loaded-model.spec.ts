import { expect, test } from './fixtures/studio';
import type { StudioLoadedModelImportResult, StudioProjectDocument } from '../../src/generated/studioContracts';
import { seedManagedProject } from './fixtures/canonicalTrain';
import { loadedModelImported } from './fixtures/seeds/loadedModel';
import { pythonSeeds } from './fixtures/seeds/registry';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { tab } from './fixtures/page';

// Catches a model file that does not fit refused with only its first problem, or away from the Model it was loaded
// against; a model file that fits imported but not listed under its Model, or not shown once loaded; and a loaded
// model that still offers the Library or a field's kind menu.
test('Load reports every problem of a model file at the Model picker, and shows one that fits under its Model', async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await pythonSeeds('web.e2e.studio.fixtures.evaluate_authoring', 'files'));
  const imports: URL[] = [];
  let fits = false;
  await page.route(`**${projectPath}/loaded-models/import?*`, async (route) => {
    const url = new URL(route.request().url());
    imports.push(url);
    if (!fits) {
      const result: StudioLoadedModelImportResult = { status: 'does_not_fit', report: { problems: [
        { kind: 'missing_slot', replica: '0', address: 'controller.weight_hh', detail: 'absent' },
        { kind: 'unexpected_slot', replica: '0', address: 'controller.extra', detail: 'not in the Model' },
        { kind: 'mismatched_slot', replica: '1', address: 'readout.weight', detail: 'shape (2, 8) ≠ (2, 4)' },
      ] } };
      return route.fulfill({ status: 422, json: result });
    }
    const name = url.searchParams.get('name')!;
    const [file] = await loadedModelImported(name, url.searchParams.get('model')!);
    const created = await request.post(`${projectPath}/files`, { data: { revision: url.searchParams.get('revision'), files: [file] } });
    expect(created.status(), await created.text()).toBe(201);
    const result: StudioLoadedModelImportResult = {
      status: 'imported', document: name, snapshot: (await created.json() as StudioProjectDocument).snapshot,
    };
    return route.fulfill({ status: 201, json: result });
  });

  await page.goto(`/?project=${snapshot.project_id}`);
  await tab(page, 'model').click();
  const picker = page.getByRole('button', { name: /^Model Document / });
  const load = async () => {
    await picker.click();
    const chooser = page.waitForEvent('filechooser');
    await page.getByRole('menuitem', { name: studioName('load'), exact: true }).click();
    await (await chooser).setFiles({ name: 'reach baseline.feedbax', mimeType: 'application/octet-stream', buffer: Buffer.from('archive') });
  };

  await load();
  const misfit = page.getByRole('dialog', { name: studioName('doesNotFit') });
  await expect(misfit.getByRole('listitem')).toHaveText([
    'controller.weight_hh missing · 0', 'controller.extra unexpected · 0', 'readout.weight shape (2, 8) ≠ (2, 4) · 1',
  ]);
  expect(imports[0].searchParams.get('model')).toBe('point-mass');
  await page.keyboard.press('Escape');
  await expect(misfit).toBeHidden();

  fits = true;
  await load();
  await expect(page.getByRole('button', { name: 'Loaded Model Reach baseline' })).toBeVisible();
  const loaded = page.getByRole('complementary', { name: studioName('windowInspector') });
  await expect(loaded.getByRole('region', { name: 'Reach baseline', exact: true }).getByText('Point mass', { exact: true })).toBeVisible();
  await expect(loaded.getByRole('region', { name: 'Point mass', exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'Loaded Model Reach baseline' }).click();
  const items = page.getByRole('menu', { name: studioName('loaded_model') }).getByRole('menuitemradio');
  await expect(items).toHaveText(['Point mass', 'Reach baseline']);
  await page.keyboard.press('Escape');

  // A loaded model is read-only: no Library to place from, and a component's kind marks open nothing.
  await expect(page.getByRole('textbox', { name: studioName('searchLibrary'), exact: true })).toHaveCount(0);
  await page.getByRole('treeitem', { name: 'Recurrent controller', exact: true }).click();
  const inspector = page.getByRole('complementary', { name: studioName('windowInspector') });
  await expect(inspector.getByRole('img', { name: /kind: Value$/ }).first()).toBeVisible();
  await expect(inspector.getByRole('button', { name: /kind: / })).toHaveCount(0);
});
