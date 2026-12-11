import { expect, test, jobTimeout } from './fixtures/studio';
import { type Page } from '@playwright/test';
import type { StudioProjectSnapshot, StudioProjectWindowMap } from '../../src/generated/studioContracts';
import { mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { pick } from './fixtures/controls';
import { windowMap, trainPlan } from './fixtures/stored';
import { editsSaved, openView, readSaved, runStep, runsTable, windowInspector } from './fixtures/page';
import { activate } from './fixtures/studioKeyboard';
import { analyzeInputNames } from './fixtures/serviceViews';
import { studioName } from '../../src/components/activity/studioVocabulary';

/**
 * Drags a wire from a card's output handle and drops it on another card. The map moves its cards when it draws a newer
 * plan, and every card that accepts the wire shows it from the start of the drag, so the drag starts once the map draws
 * the saved revision's plan and the pointer goes to where the card's head is then.
 */
async function wire(page: Page, source: string, target: string) {
  const card = page.locator(`[data-map-step="${target}"]`);
  await expect(page.getByRole('region', { name: studioName('pipelineMap'), exact: true }).last()).not.toHaveAttribute('aria-busy', 'true');
  await page.locator(`[data-map-step="${source}"]`).hover();
  await page.locator(`[data-map-handle="${source}"]`).hover();
  await page.mouse.down();
  await card.hover({ position: { x: 40, y: 12 } });
  await expect(card).toHaveAttribute('data-pick', 'allowed');
  await page.mouse.up();
}

test('binds lists of selections to an Evaluate subject and an Analyze dataset role', { tag: '@jobs' }, async ({ page, request, studio }) => {
  const project = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.list_inputs', 'seed', studio.home, 'lists'));
  const path = '/api/projects/' + project;
  const inspector = windowInspector(page);
  const runs = runsTable(page);
  const mutation = (method: string, route: string) => page.waitForResponse((response) =>
    response.request().method() === method && new URL(response.url()).pathname === route);

  const snapshot = () => readSaved(request, path);
  async function plan() {
    return (await trainPlan(request, path, (await snapshot()).revision)).window_map!;
  }
  async function requests(step: string) {
    return Object.fromEntries((await plan()).evaluations!.filter(({ key }) => key.step === step)
      .map(({ key, request_id }) => [key.row, request_id]));
  }
  async function edit(action: () => Promise<unknown>) {
    const saving = mutation('PATCH', path);
    await action();
    const response = await saving;
    expect(response.ok(), await response.text()).toBe(true);
    await editsSaved(page);
    const { revision } = await response.json() as StudioProjectSnapshot;
    return windowMap(request, path, revision);
  }
  /** The steps each entry of input `role` of step `step` reads, in order, as the window map gives them. */
  const sources = (map: StudioProjectWindowMap, step: string, role: string) => map.steps.find(({ step_id }) => step_id === step)!
    .inputs.filter(({ id }) => id === role || id.startsWith(role + '.')).map(({ source_step_id }) => source_step_id);

  await page.goto('/?project=' + encodeURIComponent(project), { waitUntil: 'domcontentloaded' });
  await runStep(page, path, 'train', { done: 1 });
  await runStep(page, path, 'train_b', { done: 2 });

  // An Evaluate takes a second Train step's runs from the picker, and lists the runs of both.
  await mapStep(page, 'conditions').click();
  const subject = inspector.getByRole('list', { name: studioName('subject'), exact: true });
  expect(Object.keys(await requests('conditions'))).toHaveLength(2);
  await inspector.getByRole('button', { name: 'Add Subject', exact: true }).click();
  const listed = await edit(() => pick(subject.getByRole('combobox', { name: studioName('subject'), exact: true }).last(), 'Train b'));
  expect(sources(listed, 'conditions', 'subject')).toEqual(['train', 'train_b']);
  await expect(subject.getByRole('listitem')).toHaveCount(2);
  const gathered = await requests('conditions');
  expect(Object.keys(gathered)).toHaveLength(6);
  await expect(runs.getByRole('row')).toHaveCount(7);
  await expect(runs.getByRole('columnheader', { name: studioName('model'), exact: true })).toBeVisible();
  await expect(runs.getByRole('cell', { name: studioName('train'), exact: true })).toHaveCount(2);
  await expect(runs.getByRole('cell', { name: 'Train b', exact: true })).toHaveCount(4);

  // Removing the second selection leaves the first one's requests as they were.
  const removed = await edit(() => subject.getByRole('button', { name: 'Remove Train b', exact: true }).click());
  expect(sources(removed, 'conditions', 'subject')).toEqual(['train']);
  const kept = Object.values(await requests('conditions'));
  expect(kept).toHaveLength(2);
  expect(Object.values(gathered)).toEqual(expect.arrayContaining(kept));

  // A wire dragged from the Train card adds the same selection.
  const wired = await edit(() => wire(page, 'train_b', 'conditions'));
  expect(sources(wired, 'conditions', 'subject')).toEqual(['train', 'train_b']);
  expect(await requests('conditions')).toEqual(gathered);
  await edit(() => wire(page, 'train_b', 'conditions_b'));
  expect(Object.keys(await requests('conditions_b'))).toHaveLength(6);

  // An Analyze dataset role lists two Evaluate steps, and its figure splits by member.
  const inputNames = analyzeInputNames(page);
  await mapStep(page, 'analyze').click();
  await openView(page, 'analysis');
  const { states: statesName } = await inputNames;
  await page.getByRole('tabpanel', { name: studioName('analysis'), exact: true }).getByRole('group', { name: `Select ${statesName}`, exact: true }).click();
  const states = inspector.getByRole('list', { name: 'States', exact: true });
  await inspector.getByRole('button', { name: 'Add States', exact: true }).click();
  const analyzed = await edit(() => pick(states.getByRole('combobox', { name: 'States', exact: true }).last(), 'Conditions b'));
  expect(sources(analyzed, 'analyze', 'states')).toEqual(['conditions', 'conditions_b']);
  await expect(states.getByRole('listitem')).toHaveCount(2);
  expect((await plan()).problems.filter(({ at }) => at?.step === 'analyze')).toEqual([]);

  await runStep(page, path, 'conditions', { done: 6 });
  await runStep(page, path, 'conditions_b', { done: 6 });
  await runStep(page, path, 'analyze', { done: 1 });
  await activate(page, mapStep(page, 'analyze'));
  await openView(page, 'figures');
  const figures = page.getByRole('tabpanel', { name: studioName('figures'), exact: true });
  await activate(page, figures.getByRole('button', { name: 'Profile', exact: true }));
  const legend = figures.locator('svg.main-svg text.legendtext');
  await expect(legend.filter({ hasText: /\bMass 1(?:\s|$)/ }).first()).toBeVisible({ timeout: jobTimeout });
  await expect(legend.filter({ hasText: /\bMass 0\.5(?:\s|$)/ }).first()).toBeVisible();
  // Each trace is a distinct run and condition, so no two legend entries share a name, and a run with no value
  // on a grouped label names none.
  const names = await legend.allTextContents();
  expect(names.length - new Set(names).size, names.join(' | ')).toBe(0);
  expect(names.filter((name) => /\bNone\b|\s{2}|\s$/.test(name))).toEqual([]);
});
