import { expect, test } from './fixtures/studio';
import { runProjectFixture } from './fixtures/canonicalTrain';
import { trainPlan } from './fixtures/stored';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { readSaved, runStep, windowInspector } from './fixtures/page';

test('freezes one measured selection of a listed Evaluate subject and leaves the others', { tag: '@jobs' }, async ({ page, request, studio }) => {
  const project = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.list_subsets', 'seed', studio.home, 'subsets'));
  const path = '/api/projects/' + project;
  const inspector = windowInspector(page);
  const mutation = (method: string, route: string) => page.waitForResponse((response) =>
    response.request().method() === method && new URL(response.url()).pathname === route);

  async function plan() {
    const snapshot = await readSaved(request, path);
    return (await trainPlan(request, path, snapshot.revision)).window_map!;
  }

  await page.goto('/?project=' + encodeURIComponent(project), { waitUntil: 'domcontentloaded' });
  await runStep(page, path, 'train', { done: 3 });
  await runStep(page, path, 'train_b', { done: 3 });
  await runStep(page, path, 'baseline', { done: 5 });

  const before = await plan();
  const inputs = before.steps.find(({ step_id }) => step_id === 'baseline')!.inputs;
  expect(inputs.map(({ id, subset }) => [id, subset?.count, subset?.total])).toEqual([
    ['subject.0', 2, 3], ['subject.1', 2, 3], ['subject.2', 1, 3],
  ]);
  const requests = Object.fromEntries(before.evaluations!.filter(({ key }) => key.step === 'baseline')
    .map(({ key, request_id, bound_subject }) => [key.row, { request_id, rank: bound_subject?.key }]));

  // Each measured selection has To Rows on its rule field's menu; the named subset has no rule field.
  const selections = inspector.getByRole('list', { name: studioName('subject'), exact: true }).locator(':scope > li');
  await expect(selections).toHaveCount(3);
  const rule = (index: number) => selections.nth(index).getByRole('combobox', { name: studioName('runs'), exact: true });
  const toRows = page.getByRole('menuitem', { name: studioName('toRows'), exact: true });
  async function menu(index: number) {
    await rule(index).click({ button: 'right' });
    return toRows;
  }
  async function close() {
    await page.keyboard.press('Escape');
    await expect(toRows).toHaveCount(0);
  }
  await expect(await menu(0)).toBeEnabled();
  await close();
  await expect(await menu(1)).toBeEnabled();
  await close();
  await expect(rule(2)).toHaveCount(0);

  const preparing = mutation('POST', path + '/authoring/subset-to-rows');
  const saving = mutation('PATCH', path);
  await (await menu(0)).click();
  expect((await preparing).request().postDataJSON()).toMatchObject({ step: 'baseline', input: 'subject.0' });
  const saved = await saving;
  expect(saved.ok(), await saved.text()).toBe(true);
  expect((await plan()).steps.find(({ step_id }) => step_id === 'baseline')!.inputs.map(({ source_step_id }) => source_step_id))
    .toEqual(['train', 'train_b', 'train']);
  await expect(await menu(0)).toHaveCount(0);
  await close();
  await expect(await menu(1)).toBeEnabled();

  // The frozen selection's rows keep their IDs; the other selections' rows keep their requests.
  const first = new Set(inputs[0].subset!.ranks);
  const after = Object.fromEntries((await plan()).evaluations!.filter(({ key }) => key.step === 'baseline')
    .map(({ key, request_id }) => [key.row, request_id]));
  expect(Object.keys(after).sort()).toEqual(Object.keys(requests).sort());
  for (const [row, { request_id, rank }] of Object.entries(requests)) {
    expect(after[row] === request_id).toBe(!rank || !first.has(rank));
  }
});
