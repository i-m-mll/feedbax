import type { APIRequestContext, Page } from '@playwright/test';
import { readFile, rename, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import type { StudioAnalyzeAuthoring } from '../../src/generated/studioContracts';
import { mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { pick, popupListbox } from './fixtures/controls';
import { hold } from './fixtures/heldRequest';
import { analyzeCatalog, choiceLabel } from './fixtures/serviceViews';
import { expect, test, type Studio } from './fixtures/studio';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { tab, windowInspector } from './fixtures/page';

const catchKey = '/v1/task/variable/catch';
/** Where the layer stores the direction its Y selects, `x`. */
const directionPath = '/layers/line/encode/y/select/xy';

/** Opens a new project's Positions figure, whose one layer is `line`. */
async function openFigure(page: Page, request: APIRequestContext, studio: Studio, name: string) {
  const project: string = JSON.parse(await runProjectFixture(
    'web.e2e.studio.fixtures.canonical_evaluate', 'seed-member-figure', studio.home, name,
  ));
  const path = '/api/projects/' + project;
  const inspector = windowInspector(page);
  const rows = inspector.getByRole('tree', { name: studioName('layers'), exact: true }).getByRole('treeitem');
  const catalog = () => analyzeCatalog(request, path, 'analyze');
  return {
    path, inspector, rows, catalog,
    authoring: path + '/op/readAnalyzeAuthoring',
    document: join(studio.home, 'state', 'web', 'projects', name, 'documents', 'analysis.json'),
    addGroup: inspector.getByRole('combobox', { name: 'Add Group', exact: true }),
    groups: inspector.getByRole('group', { name: studioName('group'), exact: true }).getByRole('listitem'),
    /** The field of the direction Y selects, and the label of each direction. */
    direction: async () => {
      const { selection } = (await catalog()).figure_inputs!.states;
      const { label, values } = selection.find(({ value }) => value === 'xy')!;
      const choices = values.kind === 'listed' ? values.stated : [];
      return {
        field: inspector.getByRole('combobox', { name: new RegExp(`^Y\\b.*\\b${label}$`) }),
        x: choiceLabel(choices, 'x'), y: choiceLabel(choices, 'y'),
      };
    },
    loading: inspector.locator('[aria-busy="true"]'),
    named: async (pointer: string) => {
      const status = (await catalog()).figure_bindings?.positions?.[pointer];
      if (status?.kind !== 'named') throw new Error(`The Service does not name ${pointer}`);
      return status.label;
    },
    show: async () => {
      await page.goto('/?project=' + encodeURIComponent(project));
      await mapStep(page, 'analyze').click();
      await tab(page, 'figures').click();
      await page.getByRole('tabpanel', { name: studioName('figures'), exact: true }).getByRole('button', { name: 'Positions', exact: true }).click();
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
  const { show, path, addGroup, groups, loading, direction, catalog } = await openFigure(page, request, studio, 'figure-refused');
  await show();
  const { field, x, y } = await direction();
  const { group } = (await catalog()).figure_inputs!.states;
  await expect(field).toHaveText(x);
  await page.route((url) => url.pathname === path, (route) => route.request().method() === 'PATCH'
    ? route.fulfill({ status: 422, json: { refusals: [{ code: 'invalid_payload', detail: 'The test refuses this save' }] } }) : route.fallback());
  await pick(field, y);
  await expect(field).toHaveAccessibleDescription('The test refuses this save');
  await expect(field).toHaveText(x);
  await expect(groups).toHaveCount(2);
  for (const [index, value] of ['member', 'trial'].entries()) {
    await expect(groups.nth(index)).toContainText(choiceLabel(group, value));
  }
  await expect(addGroup).toHaveAccessibleDescription('');
  await expect(loading).toHaveCount(0);
  await field.click();
  // The first option is none.
  const options = popupListbox(page).getByRole('option');
  await expect(options).toHaveCount(3);
  await expect(options.nth(1)).toHaveText(x);
  await expect(options.nth(2)).toHaveText(y);
});

// Catches a field edited while another edit saves that shows a key, loads or is blank until the catalog is read, or
// either field keeping what an edit's own review said once it is.
test('fields edited during a save show the labels chosen until the catalog is read', async ({ page, request, studio }) => {
  const { show, path, authoring, inspector, addGroup, groups, direction, catalog, named } =
    await openFigure(page, request, studio, 'figure-queued');
  await show();
  const { field, x, y } = await direction();
  const caught = choiceLabel((await catalog()).figure_inputs!.states.group, catchKey);
  await expect(field).toHaveText(x);
  const release = await holdReads(page, authoring);
  const save = await hold(page, path, (_, sent) => sent.method() === 'PATCH');
  await pick(field, y);
  await save.sent;
  await pick(addGroup, caught);
  save.release();

  await expect.poll(async () => Object.keys((await catalog()).figure_bindings!.positions)).toContain('/layers/line/group/2');
  await expect(field).toHaveText(y);
  await expect(groups).toHaveCount(3);
  await expect(groups.last()).toContainText(caught);
  await expect(inspector).not.toContainText(catchKey);

  release();
  await expect(field).toHaveText(await named(directionPath));
  await expect(groups.last()).toContainText(await named('/layers/line/group/2'));
});

// Catches an edit's review, computed before the file changed on disk, taken for the catalog of the file adopted.
test('a figure adopted from disk during an edit shows the disk\'s value and its name', async ({ page, request, studio }) => {
  const { show, document, authoring, inspector, addGroup, groups, direction, catalog, named } =
    await openFigure(page, request, studio, 'figure-disk');
  await show();
  const { field, x, y } = await direction();
  const { group } = (await catalog()).figure_inputs!.states;
  await expect(field).toHaveText(x);
  const review = await hold(page, authoring, (body) => !isRead(body));
  await pick(addGroup, choiceLabel(group, catchKey));
  await review.sent;

  const analysis = JSON.parse(await readFile(document, 'utf8'));
  const { line } = analysis.payload.views.positions.figure.layers;
  line.encode.y.select.xy = 'y';
  line.style.label = 'Written outside';
  await writeFile(document + '.outside', JSON.stringify(analysis, null, 4) + '\n');
  await rename(document + '.outside', document);
  await expect(inspector.getByRole('textbox', { name: studioName('label'), exact: true })).toHaveValue('Written outside');
  const reviewed = page.waitForResponse((response) => new URL(response.url()).pathname === authoring
    && !isRead(response.request().postDataJSON()));
  review.release();
  await reviewed;

  expect(await named(directionPath)).toBe(y);
  await expect(field).toHaveText(y);
  await expect(groups).toHaveCount(2);
});

// Catches a stored value the Service gave no status of that loads forever, or reads as unset.
test('a figure whose catalog lacks a status shows its error state', async ({ page, request, studio }) => {
  const { show, authoring, inspector, rows, loading } = await openFigure(page, request, studio, 'figure-status');
  await page.route((url) => url.pathname === authoring, async (route) => {
    const response = await route.fetch();
    const catalog = await response.json() as StudioAnalyzeAuthoring;
    delete catalog.figure_bindings!.positions[directionPath];
    await route.fulfill({ response, json: catalog });
  });
  await show();
  await expect(inspector.getByRole('alert')).toBeVisible();
  await expect(rows).toHaveCount(0);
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
  await inspector.getByRole('button', { name: studioName('addMark'), exact: true }).click();
  await page.getByRole('menuitem', { name: studioName('points'), exact: true }).click();
  const { created_layer: key } = await (await added).json() as StudioAnalyzeAuthoring;
  await expect(rows).toHaveCount(before + 1);
  await expect(rows.nth(1).locator('[aria-busy="true"]')).toHaveCount(1);
  release();
  const { name } = (await catalog()).figure_values.positions.layers[key!];
  await expect(rows.nth(1)).toContainText(name);
  await expect(rows.nth(1).locator('[aria-busy="true"]')).toHaveCount(0);
});
