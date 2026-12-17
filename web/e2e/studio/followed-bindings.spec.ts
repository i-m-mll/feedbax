import { expect, test } from './fixtures/studio';
import { type Page } from '@playwright/test';
import type { StudioProjectSnapshot } from '../../src/generated/studioContracts';
import { mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { pick } from './fixtures/controls';
import { editsSaved, openView, palette, windowInspector } from './fixtures/page';
import { activate, activateMenuItem } from './fixtures/studioKeyboard';
import { analyzeInputNames } from './fixtures/serviceViews';
import { storedValue } from './fixtures/stored';
import { studioName } from '../../src/components/activity/studioVocabulary';

// `campaign` trains arm a-low on the low calibration's budget with grad clip 0.25, and a-high on the high one with 0.75.

test('an Analyze reads its runs\' budgets and settings from the runs they came from', async ({ page, request, studio }) => {
  const project = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.followed_bindings', 'seed', studio.home, 'followed'));
  const path = '/api/projects/' + project;
  const inspector = windowInspector(page);
  const analysis = page.getByRole('tabpanel', { name: studioName('analysis'), exact: true });
  async function edit(action: () => Promise<unknown>) {
    const saving = page.waitForResponse((response) => response.request().method() === 'PATCH' &&
      new URL(response.url()).pathname === path);
    await action();
    const response = await saving;
    expect(response.ok(), await response.text()).toBe(true);
    await editsSaved(page);
    return await response.json() as StudioProjectSnapshot;
  }
  async function open(step: string, page: Page) {
    const names = analyzeInputNames(page);
    await mapStep(page, step).click();
    await openView(page, 'analysis');
    return names;
  }

  await page.goto('/?project=' + encodeURIComponent(project), { waitUntil: 'domcontentloaded' });

  // A role read for its definition is drawn apart from one that reads the step's networks.
  await expect(page.locator('path[data-map-edge^=\'["campaign","probe"\']')).toHaveAttribute('data-map-edge-kind', 'definition');
  await expect(page.locator('path[data-map-edge^=\'["campaign","replay"\']').first()).toHaveAttribute('data-map-edge-kind', 'product');

  // A definition role binds a step's runs, with no Checkpoint to choose.
  const { adversary, budget } = await open('probe', page);
  await analysis.getByRole('group', { name: `Select ${adversary}`, exact: true }).click();
  await expect(inspector.getByText(studioName('definition'), { exact: true })).toBeVisible();
  await expect(inspector.getByRole('combobox', { name: /Checkpoint/ })).toHaveCount(0);

  // The budget reads the budget each of those runs used, and lists it for each run.
  await analysis.getByRole('group', { name: `Select ${budget}`, exact: true }).click();
  await inspector.getByRole('button', { name: 'Add Budget', exact: true }).click();
  const followed = await edit(() => pick(inspector.getByRole('combobox', { name: studioName('budget'), exact: true }),
    'the Budget Adversary\'s run used'));
  expect(storedValue(followed, { kind: 'step', id: 'probe' }, '/inputs/budget')).toEqual({ of: 'adversary', input: 'budget' });
  await expect(analysis.getByRole('group', { name: 'Select From Adversary\'s run', exact: true })).toBeVisible();
  const budgets = inspector.getByRole('list', { name: 'Budget runs', exact: true }).getByRole('listitem');
  await expect(budgets).toHaveText([/a-low·Calibration low$/, /a-high·Calibration high$/]);

  // The Scale, a number with no kind menu, reads each run's grad clip by Follow Run from the palette.
  await analysis.getByRole('group', { name: 'Select Replay', exact: true }).click();
  const scale = inspector.getByRole('textbox', { name: studioName('scale'), exact: true });
  await expect(scale).toBeEditable();
  await expect(inspector.getByRole('button', { name: 'Scale kind: Value', exact: true })).toHaveCount(0);
  await palette(page, 'followRun');
  const follow = () => edit(() => pick(inspector.getByRole('combobox', { name: studioName('scale'), exact: true }), 'Grad Clip'));
  const params = (snapshot: StudioProjectSnapshot) => storedValue(snapshot, { kind: 'document', id: 'probe-analysis' }, '/payload/operations/replay/params');
  expect(params(await follow())).toEqual({ scale: { of: 'adversary', value: 'settings.grad_clip' } });
  await expect(inspector.getByRole('list', { name: 'Scale runs', exact: true }).getByRole('listitem'))
    .toHaveText([/a-low·0\.25$/, /a-high·0\.75$/]);

  // Value gives the Scale its own value again; Follow Run from the field's context menu follows again.
  await activate(page, inspector.getByRole('button', { name: 'Scale kind: From Run', exact: true }));
  const released = await edit(() => activateMenuItem(page, page.getByRole('menuitemradio', { name: studioName('value'), exact: true })));
  expect(params(released) ?? {}).toEqual({});
  await scale.click({ button: 'right' });
  await page.getByRole('menuitem', { name: studioName('followRun'), exact: true }).click();
  expect(params(await follow())).toEqual({ scale: { of: 'adversary', value: 'settings.grad_clip' } });

  // An input bound with one run selected binds that run alone.
  // Selecting moves no card, so the run is chosen in Runs, not on the map's card.
  await mapStep(page, 'replay').click();
  await openView(page, 'runs');
  await page.getByRole('table', { name: studioName('runs'), exact: true }).getByRole('rowheader')
    .getByRole('button', { name: /Calibration high · a-high/ }).click();
  await openView(page, 'analysis');
  await analysis.getByRole('group', { name: 'Select From Adversary\'s run', exact: true }).click();
  const bound = await edit(() => pick(inspector.getByRole('combobox', { name: studioName('budget'), exact: true }), 'Calibration low · Crossing · Budget'));
  expect(storedValue(bound, { kind: 'step', id: 'replay' }, '/inputs/budget')).toEqual({ of: 'adversary', input: 'budget' });
  expect(JSON.stringify(storedValue(bound, { kind: 'step', id: 'replay' }, '/sweep'))).toContain('"inputs.budget"');
  await expect(inspector.getByRole('list', { name: 'Budget runs', exact: true }).getByRole('listitem'))
    .toHaveText([/a-high·Calibration low$/]);
});
