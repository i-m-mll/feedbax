import { expect, test, jobTimeout } from './fixtures/studio';
import { fixture, mapCard, mapStep, seedManagedProject } from './fixtures/canonicalTrain';
import { palette, runsTable } from './fixtures/page';
import { trainPlan } from './fixtures/stored';
import type { StudioSideRunLaunch, StudioSideRuns } from '../../src/generated/studioContracts';
import { studioName, studioRunStatus } from '../../src/components/activity/studioVocabulary';

// Catches: a side run drawn as a row of the step or reaching its card on the map, a Promote that does not give the step
// a Done row with the side run's result, and a Dismiss that leaves the side run listed.
test('a side run launched from its dialog stays beside the runs until Promote makes it a Done row, and Dismiss removes another', { tag: '@jobs' }, async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('ordinary-files', '2'));
  const table = runsTable(page);
  const sideRuns = page.getByRole('list', { name: studioName('sideRuns'), exact: true });
  const card = mapCard(page, 'train');
  const listed = async () => (await (await request.get(`${projectPath}/side-runs`)).json() as StudioSideRuns).side_runs;

  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'train').click();
  await table.getByRole('button').first().click();
  await expect(table.getByText(studioRunStatus('not_run'), { exact: true })).toHaveCount(1);
  await expect(sideRuns).toHaveCount(0);

  async function launch(field: string, value: string, note?: string) {
    await palette(page, 'runWithChanges');
    const dialog = page.getByRole('dialog', { name: /^Run with Changes / });
    const changed = dialog.getByRole('textbox', { name: field, exact: true });
    await changed.fill(value);
    // A run by another method is another step, so the dialog offers no method.
    await expect(dialog.locator('[data-field="/method"]')).toHaveCount(0);
    await changed.press('Enter');
    if (note) await dialog.getByRole('textbox', { name: studioName('note'), exact: true }).fill(note);
    const sent = page.waitForRequest((made) => made.method() === 'POST' && new URL(made.url()).pathname === `${projectPath}/side-runs`);
    await dialog.getByRole('button', { name: studioName('runWithChanges'), exact: true }).click();
    const body = (await sent).postDataJSON() as StudioSideRunLaunch;
    await expect(dialog).toBeHidden();
    return body;
  }

  expect((await launch('Batches', '3')).patches).toEqual({ 'training_config.n_batches': { value: 3 } });
  const changed = sideRuns.getByRole('button', { name: /^Side Run Batches 3 · / });
  await expect(changed).toContainText(studioRunStatus('succeeded'), { timeout: jobTimeout });
  await expect(table.getByRole('row').filter({ hasText: studioRunStatus('not_run') })).toHaveCount(1);
  await expect(table.getByText(studioRunStatus('succeeded'), { exact: true })).toHaveCount(0);
  await expect(card).not.toContainText(studioRunStatus('succeeded'));
  expect((await trainPlan(request, projectPath)).rows.filter(({ key }) => key.step === 'train')).toHaveLength(1);

  await changed.click();
  await palette(page, 'promoteSideRun');
  await expect(table.getByText(studioRunStatus('succeeded'), { exact: true })).toHaveCount(1);
  await expect(table.getByText(studioRunStatus('not_run'), { exact: true })).toHaveCount(1);
  await expect(sideRuns).toHaveCount(0);
  expect(await listed()).toEqual([]);

  // The promoted copy sweeps Batches, so the next side run is of the first run.
  await table.getByRole('row').filter({ hasText: studioRunStatus('not_run') }).getByRole('button').first().click();
  expect(await launch('Batch Size', '2', 'smaller batches')).toMatchObject({
    patches: { 'training_config.batch_size': { value: 2 } }, note: 'smaller batches',
  });
  const noted = sideRuns.getByRole('button', { name: /^Side Run smaller batches · / });
  await expect(noted).toContainText(studioRunStatus('succeeded'), { timeout: jobTimeout });
  await noted.click();
  await palette(page, 'dismissSideRun');
  await expect(sideRuns).toHaveCount(0);
  expect(await listed()).toEqual([]);
  await expect(table.getByRole('row').filter({ has: page.getByText(studioRunStatus('succeeded'), { exact: true }) })).toHaveCount(1);
});
