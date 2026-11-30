import type { APIRequestContext, Page } from '@playwright/test';
import { readFile, rename, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import type { StudioAnalyzeAuthoring } from '../../src/generated/studioContracts';
import { mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { pick, popupListbox } from './fixtures/controls';
import { hold } from './fixtures/heldRequest';
import { analyzeCatalog, choiceLabel } from './fixtures/serviceViews';
import { expect, test, type Studio } from './fixtures/studio';

test.use({ viewport: { width: 1440, height: 900 } });

const positionKey = '/v1/model/state/plant/effector~1position';
const velocityKey = '/v1/model/state/plant/effector~1velocity';
const xPath = '/layers/line/encode/x';
const yPath = '/layers/line/encode/y';

/** Opens a new project's Positions figure, whose one layer, `line`, is Y against X. */
async function openFigure(page: Page, request: APIRequestContext, studio: Studio, name: string) {
  const project: string = JSON.parse(await runProjectFixture(
    'web.e2e.studio.fixtures.canonical_evaluate', 'seed-member-figure', studio.home, name,
  ));
  const path = '/api/projects/' + project;
  const inspector = page.getByRole('complementary', { name: 'Inspector', exact: true });
  const rows = inspector.getByRole('tree', { name: 'Layers', exact: true }).getByRole('treeitem');
  const catalog = () => analyzeCatalog(request, path, 'analyze');
  return {
    path, inspector, rows, catalog,
    authoring: path + '/authoring/analyze',
    document: join(studio.home, 'state', 'web', 'projects', name, 'documents', 'analysis.json'),
    field: (label: string) => inspector.getByRole('combobox', { name: label, exact: true }),
    loading: inspector.locator('[aria-busy="true"]'),
    named: async (pointer: string) => {
      const status = (await catalog()).figure_bindings?.positions?.[pointer];
      if (status?.kind !== 'named') throw new Error(`The Service does not name ${pointer}`);
      return status.label;
    },
    show: async () => {
      await page.goto('/?project=' + encodeURIComponent(project));
      await mapStep(page, 'analyze').click();
      await page.getByRole('tab', { name: 'Figures', exact: true }).click();
      await page.getByRole('tabpanel', { name: 'Figures', exact: true }).getByRole('button', { name: 'Positions', exact: true }).click();
      await rows.first().click();
    },
  };
}

const isRead = (body: unknown) => !(body as { change?: unknown }).change;

/** Holds every later read of the catalog, and no review of an edit, until it is released. */
async function holdReads(page: Page, authoring: string) {
  let release!: () => void;
  const released = new Promise<void>((resolve) => { release = resolve; });
  await page.route((url) => url.pathname === authoring, async (route) => {
    if (isRead(route.request().postDataJSON())) await released;
    await route.fallback();
  });
  return release;
}

// Catches the review of an edit that was not saved taken for the catalog of the unchanged figure, or a refusal shown
// anywhere but the field edited.
test('a refused save leaves a figure\'s names and choices as they were', async ({ page, request, studio }) => {
  const { show, path, field, loading, catalog, named } = await openFigure(page, request, studio, 'figure-refused');
  await show();
  const { position } = (await catalog()).figure_inputs!.states;
  const [x, y] = [await named(xPath), await named(yPath)];
  await page.route((url) => url.pathname === path, (route) => route.request().method() === 'PATCH'
    ? route.fulfill({ status: 422, json: { detail: 'The test refuses this save' } }) : route.fallback());
  await pick(field('Y'), choiceLabel(position, velocityKey));
  await expect(field('Y')).toHaveAccessibleDescription('The test refuses this save');
  await expect(field('Y')).toHaveText(y);
  await expect(field('X')).toHaveText(x);
  await expect(field('X')).toHaveAccessibleDescription('');
  await expect(loading).toHaveCount(0);
  await field('X').click();
  await expect(popupListbox(page).getByRole('option')).toHaveText(position.map(({ label }) => label));
});

// Catches a field edited while another edit saves that shows a key, loads or is blank until the catalog is read, or
// either field keeping what an edit's own review said once it is.
test('fields edited during a save show the labels chosen until the catalog is read', async ({ page, request, studio }) => {
  const { show, path, authoring, inspector, field, catalog, named } = await openFigure(page, request, studio, 'figure-queued');
  await show();
  const { position, group } = (await catalog()).figure_inputs!.states;
  const velocity = choiceLabel(position, velocityKey);
  const condition = choiceLabel(group, 'condition');
  await expect(field('Y')).toHaveText(await named(yPath));
  const release = await holdReads(page, authoring);
  const save = await hold(page, path, (_, sent) => sent.method() === 'PATCH');
  await pick(field('Y'), velocity);
  await save.sent;
  await pick(field('Add Group'), condition);
  save.release();

  const groups = inspector.getByRole('group', { name: 'Group', exact: true }).getByRole('listitem');
  await expect.poll(async () => Object.keys((await catalog()).figure_bindings!.positions)).toContain('/layers/line/group/2');
  await expect(field('Y')).toHaveText(velocity);
  await expect(groups).toHaveCount(3);
  await expect(groups.last()).toContainText(condition);
  await expect(inspector).not.toContainText(velocityKey);

  release();
  await expect(field('Y')).toHaveText(await named(yPath));
  await expect(groups.last()).toContainText(await named('/layers/line/group/2'));
});

// Catches an edit's review, computed before the file changed on disk, taken for the catalog of the file adopted.
test('a figure adopted from disk during an edit shows the disk\'s value and its name', async ({ page, request, studio }) => {
  const { show, document, authoring, inspector, field, catalog, named } = await openFigure(page, request, studio, 'figure-disk');
  await show();
  const { group, position } = (await catalog()).figure_inputs!.states;
  const before = await named(yPath);
  await expect(field('Y')).toHaveText(before);
  const review = await hold(page, authoring, (body) => !isRead(body));
  await pick(field('Add Group'), choiceLabel(group, 'condition'));
  await review.sent;

  const analysis = JSON.parse(await readFile(document, 'utf8'));
  const { line } = analysis.payload.views.positions.figure.layers;
  line.encode.y = { variable: velocityKey, select: { xy: 'x' } };
  line.style.label = 'Written outside';
  await writeFile(document + '.outside', JSON.stringify(analysis, null, 4) + '\n');
  await rename(document + '.outside', document);
  await expect(inspector.getByRole('textbox', { name: 'Label', exact: true })).toHaveValue('Written outside');
  const reviewed = page.waitForResponse((response) => new URL(response.url()).pathname === authoring
    && !isRead(response.request().postDataJSON()));
  review.release();
  await reviewed;

  const after = await named(yPath);
  expect(after).not.toBe(before);
  expect(after).toBe(choiceLabel(position, velocityKey));
  await expect(field('Y')).toHaveText(after);
  await expect(inspector.getByRole('group', { name: 'Group', exact: true }).getByRole('listitem')).toHaveCount(2);
});

// Catches a stored value the Service gave no status of that loads forever, or reads as unset.
test('a figure whose catalog lacks a status shows its error state', async ({ page, request, studio }) => {
  const { show, authoring, inspector, rows, field, loading } = await openFigure(page, request, studio, 'figure-status');
  await page.route((url) => url.pathname === authoring, async (route) => {
    const response = await route.fetch();
    const catalog = await response.json() as StudioAnalyzeAuthoring;
    delete catalog.figure_bindings!.positions[yPath];
    await route.fulfill({ response, json: catalog });
  });
  await show();
  await expect(inspector.getByRole('alert')).toBeVisible();
  await expect(rows).toHaveCount(0);
  await expect(field('Y')).toHaveCount(0);
  await expect(loading).toHaveCount(0);
});

// Catches a layer that is not in the tree until the catalog names it, or never takes its name.
test('a layer is in the tree before the catalog names it', async ({ page, request, studio }) => {
  const { show, authoring, inspector, rows, catalog } = await openFigure(page, request, studio, 'figure-added');
  await show();
  const before = await rows.count();
  const release = await holdReads(page, authoring);
  const added = page.waitForResponse((response) => new URL(response.url()).pathname === authoring
    && !isRead(response.request().postDataJSON()));
  await inspector.getByRole('button', { name: 'Add Mark', exact: true }).click();
  await page.getByRole('menuitem', { name: 'Points', exact: true }).click();
  const { created_layer: key } = await (await added).json() as StudioAnalyzeAuthoring;
  await expect(rows).toHaveCount(before + 1);
  await expect(rows.nth(1).locator('[aria-busy="true"]')).toHaveCount(1);
  release();
  const { name } = (await catalog()).figure_values.positions.layers[key!];
  await expect(rows.nth(1)).toContainText(name);
  await expect(rows.nth(1).locator('[aria-busy="true"]')).toHaveCount(0);
});
