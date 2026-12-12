import { expect, test, jobTimeout } from './fixtures/studio';
import type { APIRequestContext, Page } from '@playwright/test';
import type { StudioPlannedOutputs, StudioProjectSnapshot, StudioRunOutputs } from '../../src/generated/studioContracts';
import { mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { reveal } from './fixtures/controls';
import { storedStep, trainPlan } from './fixtures/stored';
import { studioBytes, studioName } from '../../src/components/activity/studioVocabulary';
import { runsPanel, tab, windowInspector } from './fixtures/page';

const baseline = { variant: 'default', step: 'baseline', row: 'default' };

async function recorded(request: APIRequestContext, path: string) {
  const response = await request.post(`${path}/result-keeping/outputs`, { data: { key: baseline } });
  expect(response.ok(), await response.text()).toBe(true);
  return await response.json() as StudioRunOutputs;
}

const table = (page: Page, panel: 'inspector' | 'results') => panel === 'inspector'
  ? windowInspector(page).getByRole('list', { name: studioName('outputs'), exact: true })
  : page.getByRole('tabpanel', { name: studioName('results'), exact: true }).getByRole('table', { name: studioName('outputs'), exact: true });
const output = (shown: ReturnType<typeof table>, name: string) => shown.locator(`[data-output=${JSON.stringify(name)}]`);

// Catches an outputs list that leaves out an output or its predicted size, misses or invents a reading step (the
// result's own listing compiles the readers apart from the plan the window joins them from), or whose Stop Keeping Result saves no mark, leaves the row Kept, or makes the Evaluate or its reader out of date; and a
// result view that does not list the result's outputs as the Store holds them.
test('the outputs list shows each Evaluate output with its size, whether it is kept and the steps that read it; an edit there reruns nothing', { tag: '@jobs' }, async ({ page, request, studio }) => {
  const project: string = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.keep_result', 'seed', studio.home, 'retain-list'));
  const path = '/api/projects/' + project;
  const plan = async () => trainPlan(request, path);
  await page.goto('/?project=' + encodeURIComponent(project));
  await mapStep(page, 'analyze').click();
  await tab(page, 'runs').click();
  await runsPanel(page).getByRole('button', { name: studioName('run'), exact: true }).click();
  await expect.poll(async () => (await plan()).window_map!.analysis_elements!.every(({ status }) => status === 'succeeded'),
    { timeout: jobTimeout }).toBe(true);

  const current = await plan();
  const before = current.window_map!;
  const asked = await request.post(`${path}/result-keeping/planned-outputs`, {
    data: { revision: current.revision, variant: 'default', step: 'baseline' },
  });
  expect(asked.ok(), await asked.text()).toBe(true);
  const planned = (await asked.json() as StudioPlannedOutputs).outputs;
  const reader = before.steps.find(({ step_id }) => step_id === 'analyze')!.label;
  const result = await recorded(request, path);
  expect(result.outputs.map(({ name }) => name).sort()).toEqual(planned.filter(({ kept }) => kept).map(({ name }) => name).sort());
  const readByReader = result.outputs.filter(({ read_by }) => read_by.includes('analyze')).map(({ name }) => name);
  expect(readByReader.length).toBeGreaterThan(0);

  await mapStep(page, 'baseline').click();
  await reveal(page, 'inspector');
  const list = table(page, 'inspector');
  await expect(list.locator('[data-output]')).toHaveCount(planned.length);
  for (const { name, size_bytes } of planned) await expect(output(list, name).locator('[data-size]')).toHaveText(studioBytes(size_bytes));
  await expect(output(list, readByReader[0]).locator('[data-readers]')).toHaveText(reader);
  const readers = Object.fromEntries(await Promise.all(planned.map(async ({ name }) =>
    [name, await output(list, name).locator('[data-readers]').count() ? await output(list, name).locator('[data-readers]').textContent() : null] as const)));
  expect(Object.keys(readers).filter((name) => readers[name] === reader).sort()).toEqual([...readByReader].sort());

  // Stop Keeping Result on a field the reader reads: the mark is saved, the kept result stays, and nothing reruns.
  const field = readByReader.find((name) => planned.find((item) => item.name === name)!.label !== undefined)!;
  const row = output(list, field);
  const saving = page.waitForResponse((response) => response.request().method() === 'PATCH' && new URL(response.url()).pathname === path);
  await row.getByRole('checkbox').click();
  await page.getByRole('dialog', { name: /kept result/ }).getByRole('button', { name: studioName('leave'), exact: true }).click();
  const saved = await saving;
  expect(saved.ok(), await saved.text()).toBe(true);
  expect(storedStep(await saved.json() as StudioProjectSnapshot, 'baseline')?.keep_outputs?.[field]).toBe(false);
  await expect(row.locator('[data-custody]')).toHaveText(studioName('notKept'));
  const after = (await plan()).window_map!;
  expect(after.evaluations!.map(({ request_id, status }) => [request_id, status]))
    .toEqual(before.evaluations!.map(({ request_id }) => [request_id, 'succeeded']));
  expect(after.analysis_elements!.map(({ status }) => status).every((status) => status === 'succeeded')).toBe(true);

  // The result view lists the result's outputs: the marked field is still kept, as Leave left it.
  await tab(page, 'results').click();
  const shown = table(page, 'results');
  await expect(shown.locator('[data-output]')).toHaveCount(result.outputs.length);
  await expect(output(shown, field).locator('[data-custody]')).toHaveText(studioName('kept'));
});
