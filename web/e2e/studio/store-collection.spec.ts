import { expect, jobTimeout, test } from './fixtures/studio';
import type { APIRequestContext, Page } from '@playwright/test';
import type { StudioCollectionPlan } from '../../src/generated/studioContracts';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { palette, post, runsPanel, tab } from './fixtures/page';
import { trainPlan } from './fixtures/stored';

const module = 'web.e2e.studio.fixtures.store_collection';

// Catches a window that asks for the collection plan before a command needs it; a Remove Past Results that does not
// show the plan's past results, removes without confirmation or leaves them due; a Restore that does not bring the
// removal back; and an Empty Trash that leaves files in the trash.
test('Remove Past Results, Restore and Empty Trash act on the plan the window shows', { tag: '@jobs' }, async ({ page, request, studio }) => {
  const project: string = JSON.parse(await runProjectFixture(module, 'seed', studio.home, 'store-collection'));
  const path = '/api/projects/' + project;
  const collectionPath = `${path}/store/collection`;
  const asked: string[] = [];
  page.on('request', (sent) => { if (new URL(sent.url()).pathname.startsWith(`${path}/store/`)) asked.push(sent.url()); });
  const plan = async (context: APIRequestContext) => {
    const answer = await context.get(collectionPath);
    expect(answer.ok(), await answer.text()).toBe(true);
    return await answer.json() as StudioCollectionPlan;
  };
  const summarized = async () => (await trainPlan(request, path)).window_map!.analysis_elements!
    .find(({ name }) => name === 'summarize')!.requests[0];

  await page.goto('/?project=' + encodeURIComponent(project));
  await mapStep(page, 'analyze').click();
  await tab(page, 'runs').click();
  const admitted = post(page, `${path}/train-runs`);
  await runsPanel(page).getByRole('button', { name: studioName('run'), exact: true }).click();
  expect((await admitted).status()).toBe(202);
  await expect.poll(async () => (await summarized()).status, { timeout: jobTimeout }).toBe('succeeded');
  const first = (await summarized()).result!.job_id;
  const again = post(page, `${path}/train-runs`);
  await palette(page, 'runAgain');
  expect((await again).status()).toBe(202);
  await expect.poll(async () => {
    const reader = await summarized();
    return reader.status === 'succeeded' && reader.result!.job_id !== first;
  }, { timeout: jobTimeout }).toBe(true);
  expect(asked).toEqual([]);

  // From the palette, the dialog shows what the plan lists, and Cancel removes nothing.
  const dialog = (target: Page) => target.getByRole('dialog', { name: studioName('removePastResults'), exact: true });
  const results = dialog(page).locator('[data-store-part="results"]');
  await palette(page, 'removePastResults');
  const due = (await plan(request)).results.count;
  expect(due).toBeGreaterThan(0);
  await expect(results).toHaveText(new RegExp(`^${due} · `));
  await dialog(page).getByRole('button', { name: studioName('cancel'), exact: true }).click();
  await expect(dialog(page)).toHaveCount(0);
  expect((await plan(request)).results.count).toBe(due);

  // From its shortcut, confirmed, the next plan has nothing due.
  await page.keyboard.press('ControlOrMeta+Alt+Backspace');
  await expect(results).toHaveText(new RegExp(`^${due} · `));
  const removing = post(page, collectionPath);
  await dialog(page).getByRole('button', { name: studioName('removePastResults'), exact: true }).click();
  expect((await removing).ok()).toBe(true);
  expect((await plan(request)).results.count).toBe(0);

  const restoring = post(page, `${path}/store/trash/restore`);
  await palette(page, 'restoreRemoval');
  expect((await restoring).ok()).toBe(true);
  expect((await plan(request)).results.count).toBe(due);

  const applied = await request.post(collectionPath, { data: { plan: (await plan(request)).plan } });
  expect(applied.ok(), await applied.text()).toBe(true);
  expect(JSON.parse(await runProjectFixture(module, 'trash', studio.home, 'store-collection'))).not.toEqual([]);
  const emptying = post(page, `${path}/store/trash/empty`);
  await palette(page, 'emptyTrash');
  expect((await emptying).ok()).toBe(true);
  expect(JSON.parse(await runProjectFixture(module, 'trash', studio.home, 'store-collection'))).toEqual([]);
});
