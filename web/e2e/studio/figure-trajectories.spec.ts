import { expect, test, jobTimeout } from './fixtures/studio';
import type { Locator, Page } from '@playwright/test';
import {
  analysisDocumentSchemaId, type StoredFigureDocument, type StudioJobSubmission, type StudioProjectDocument, type StudioProjectSnapshot,
} from '../../src/generated/studioContracts';
import { enter, mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { pick, popupListbox } from './fixtures/controls';
import { analyzeCatalog, choiceLabel } from './fixtures/serviceViews';
import { payloadOf, submittedFor } from './fixtures/stored';

test.use({ viewport: { width: 1440, height: 900 } });

const position = '/v1/model/state/plant/effector~1position';
const target = '/v1/task/output/target_pos';
const tab = (page: Page, name: string) => page.getByRole('tab', { name, exact: true });

// Catches trajectories, colour and dash channels, scales or 3D panels that the inspector does not save, that the Service
// does not draw as authored (no colour bar, one dash for every condition, no dash guide, no scene), or that a reopened
// project no longer draws.
test('authors coloured hand paths and 3D hidden-state trajectories in the figure inspector', { tag: '@round' }, async ({ page, request, studio }) => {
  const project: string = JSON.parse(await runProjectFixture(
    'web.e2e.studio.fixtures.figure_trajectories', 'seed', studio.home, 'figure-trajectories',
  ));
  const path = '/api/projects/' + project;
  const figures = page.getByRole('tabpanel', { name: 'Figures', exact: true });
  const inspector = page.getByRole('complementary', { name: 'Inspector', exact: true });
  const layers = inspector.getByRole('tree', { name: 'Layers', exact: true });
  const choice = (name: string) => inspector.getByRole('combobox', { name, exact: true });
  const box = (name: string) => inspector.getByRole('textbox', { name, exact: true });
  /** A channel's selection of the coordinate `label` names. */
  const part = (channel: string, label: string) => new RegExp(`^${channel}\\b.*\\b${label}$`);
  const mutation = (method: string, route: string) => page.waitForResponse((response) =>
    response.request().method() === method && new URL(response.url()).pathname === route);
  async function edit(action: () => Promise<unknown>) {
    const saving = mutation('PATCH', path);
    await action();
    const response = await saving;
    expect(response.ok(), await response.text()).toBe(true);
    await expect(page.getByText('Edited', { exact: true })).toBeHidden();
    return await response.json() as StudioProjectSnapshot;
  }
  const figureOf = (saved: StudioProjectSnapshot, document: string, view: string): StoredFigureDocument => {
    const element = payloadOf(saved, document, analysisDocumentSchemaId).views?.[view];
    const figure = element && 'figure' in element ? element.figure : undefined;
    if (!figure || !('layers' in figure)) throw new Error(`The Analysis ${document} has no inline figure ${view}`);
    return figure;
  };
  async function run(step: string) {
    await mapStep(page, step).click();
    await tab(page, 'Runs').click();
    const admitted = mutation('POST', path + '/train-runs');
    await page.getByRole('tabpanel', { name: 'Runs', exact: true }).getByRole('button', { name: 'Run', exact: true }).click();
    const admission = await admitted;
    expect(admission.status()).toBe(202);
    // An Analyze run answers with an item for each of its elements.
    const runs = new Set(submittedFor((await admission.json() as StudioJobSubmission).items, step)
      .map(({ run_key }) => run_key.split('/elements/')[0]));
    await expect(page.getByRole('table', { name: 'Runs', exact: true }).getByText('Done', { exact: true }).nth(runs.size - 1))
      .toBeVisible({ timeout: jobTimeout });
  }
  const row = (name: string) => layers.getByRole('treeitem', { name: new RegExp(`^${name}\\b`) });
  async function removeRow(name: string) {
    await row(name).click({ button: 'right' });
    await edit(() => page.getByRole('menuitem', { name: 'Remove', exact: true }).click());
  }
  async function openFigure(step: string, name: string) {
    await mapStep(page, step).click();
    await tab(page, 'Figures').click();
    await figures.getByRole('button', { name, exact: true }).click();
  }
  async function addTrajectory() {
    await inspector.getByRole('button', { name: 'Add Mark', exact: true }).click();
    await edit(() => page.getByRole('menuitem', { name: 'Trajectory', exact: true }).click());
  }
  const drawn = (name: string): Locator => figures.getByRole('img', { name: `Figure ${name}`, exact: true });

  await page.goto('/?project=' + encodeURIComponent(project));
  await run('train');
  await run('masses');
  await run('baseline');

  await openFigure('hands', 'Hand paths');
  await addTrajectory();
  await removeRow('Line');
  await row('Trajectory').click();
  const states = (await analyzeCatalog(request, path, 'hands')).figure_inputs!.states;
  const xy = states.selection.find(({ value }) => value === 'xy')!;
  const direction = (value: string) => choiceLabel(xy.values.kind === 'listed' ? xy.values.values : [], value);
  // Fields can share a label, so the option is the one at the key's place among those with its label.
  const name = choiceLabel(states.position, position);
  const place = states.position.filter(({ label }) => label === name).findIndex(({ value }) => value === position);
  await edit(async () => {
    await choice('X').click();
    await popupListbox(page).getByRole('option', { name, exact: true }).nth(place).click();
  });
  await edit(() => pick(inspector.getByRole('combobox', { name: part('X', xy.label) }), direction('x')));
  await edit(() => pick(inspector.getByRole('combobox', { name: part('Y', xy.label) }), direction('y')));
  await pick(choice('Color Scale'), 'New Continuous');
  await edit(() => pick(choice('Color By'), choiceLabel(states.continuous_color, 'mass.value')));
  const fixed = await edit(() => pick(choice('Dash'), 'Dashed'));
  expect(figureOf(fixed, 'hands', 'hand-paths').layers.trajectory.style?.line_dash).toBe('dash');
  await edit(() => pick(choice('Dash By'), choiceLabel(states.line_dash, 'condition')));
  await row((await analyzeCatalog(request, path, 'hands')).figure_values['hand-paths'].color_scales.scale.name).click();
  await edit(() => pick(choice('Palette'), 'cividis'));
  const hands = await edit(() => enter(box('Title'), 'Mass (kg)'));
  expect(figureOf(hands, 'hands', 'hand-paths')).toMatchObject({
    color_scales: { scale: { kind: 'continuous', palette: 'cividis', title: 'Mass (kg)' } },
    layers: {
      trajectory: {
        mark: 'trajectory',
        encode: {
          x: { variable: position, select: { xy: 'x' } },
          y: { variable: position, select: { xy: 'y' } },
          color: { field: 'mass.value', scale: 'scale' },
          line_dash: 'condition',
        },
      },
    },
  });

  await openFigure('dynamics', 'Hidden');
  await addTrajectory();
  await removeRow('Line');
  await row('Trajectory').click();
  const pca = (await analyzeCatalog(request, path, 'dynamics')).figure_outputs!.pca.pca;
  const scores = choiceLabel(pca.position, 'scores');
  const component = pca.selection.find(({ value }) => value === 'component')!.label;
  const componentOf = (channel: string) => inspector.getByRole('textbox', { name: part(channel, component) });
  await edit(() => pick(choice('X'), scores));
  await edit(() => enter(componentOf('X'), '1'));
  await edit(() => enter(componentOf('Y'), '2'));
  await edit(() => pick(choice('Z'), scores));
  const hidden = await edit(() => enter(componentOf('Z'), '3'));
  await pick(choice('Color Scale'), 'New Ordinal');
  const dynamics = await edit(() => pick(choice('Color By'), choiceLabel(pca.ordinal_color, 'condition')));
  const figure = figureOf(dynamics, 'dynamics', 'hidden');
  expect(figure).toMatchObject({
    color_scales: { scale: { kind: 'ordinal' } },
    layers: {
      trajectory: {
        mark: 'trajectory',
        encode: {
          x: { variable: 'scores', select: { component: 1 } },
          y: { variable: 'scores', select: { component: 2 } },
          z: { variable: 'scores', select: { component: 3 } },
          color: { field: 'condition', scale: 'scale' },
        },
      },
    },
  });
  // Setting Z replaces the panel's 2D labels by a label of each bound field.
  const labels = Object.values(figureOf(hidden, 'dynamics', 'hidden').layout)[0].axes_labels ?? {};
  expect(new Set([labels.x, labels.y, labels.z, 'Position (m)']).size).toBe(4);
  expect([labels.x, labels.y, labels.z].every(Boolean)).toBe(true);

  await run('dynamics');
  await run('hands');
  const draws = async () => {
    await openFigure('dynamics', 'Hidden');
    await expect(drawn('Hidden').locator('.gl-container')).toHaveCount(1);
    await expect(drawn('Hidden').locator('.legend, .colorbar').first()).toBeVisible();
    await openFigure('hands', 'Hand paths');
    await expect(drawn('Hand paths').locator('.colorbar')).toHaveCount(1);
    await expect(drawn('Hand paths').locator('.colorbar')).toContainText('Mass (kg)');
    const dashes = await drawn('Hand paths').locator('.scatterlayer path.js-line')
      .evaluateAll((paths) => new Set(paths.map((path) => getComputedStyle(path).strokeDasharray)).size);
    expect(dashes).toBe(2);
    const guide = await drawn('Hand paths').locator('.legend .traces .legendlines path')
      .evaluateAll((paths) => paths.map((path) => getComputedStyle(path).strokeDasharray));
    expect(new Set(guide).size).toBe(2);
  };
  await draws();
  await page.reload();
  await draws();
  const reopened = await request.get(path + '/open');
  const { snapshot } = await reopened.json() as StudioProjectDocument;
  expect(figureOf(snapshot, 'dynamics', 'hidden')).toEqual(figure);

  // Catches a saved Evaluate's fields named by what was saved, or by their keys, once a signal is renamed.
  const renamed = await request.patch(path, { data: { revision: snapshot.revision, files: [
    { address: { kind: 'document', id: 'simple-reaches-task' }, patches: [
      { op: 'replace', path: '/payload/signals/target_pos/label', value: 'Cue place' },
    ] },
    { address: { kind: 'document', id: 'hands' }, patches: [{ op: 'add', path: '/payload/views/cues', value: {
      label: 'Cues', inputs: { states: { input: 'states' } }, table: { rows: ['xy'], columns: [{ value: target }] },
    } }] },
  ] } });
  expect(renamed.ok(), await renamed.text()).toBe(true);
  await page.reload();
  await openFigure('hands', 'Hand paths');
  await row('Trajectory').click();
  await choice('X').click();
  const offered = popupListbox(page);
  await expect(offered.getByRole('option', { name: 'Cue place', exact: true })).toBeVisible();
  await expect(offered).not.toContainText('/v1/');
  await page.keyboard.press('Escape');
  await expect(inspector).not.toContainText('/v1/');
  await openFigure('hands', 'Cues');
  await expect(inspector.getByRole('tree', { name: 'Columns', exact: true }).getByRole('treeitem')).toHaveText('Cue place (m)');
  await expect(choice('Value')).toHaveText('Cue place');
  await expect(inspector).not.toContainText('/v1/');
});
