import { expect, test, jobTimeout } from './fixtures/studio';
import type { Page } from '@playwright/test';
import { analysisDocumentSchemaId, type StudioProjectSnapshot } from '../../src/generated/studioContracts';
import { mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { reveal } from './fixtures/controls';
import { payloadOf, trainPlan } from './fixtures/stored';
import { studioName, studioRunStatus } from '../../src/components/activity/studioVocabulary';
import { runsPanel, tab, windowInspector } from './fixtures/page';

// Catches an Analyze node whose Inspector shows no Keep or no size; a Stop Keeping Result that asks when no kept result
// exists, saves nothing on Leave, or removes the output on Leave; a Remove Kept Results that leaves the output looking
// kept or its reader out of date; an Undo that does not restore the mark; and a Recompute Result that does not bring
// the values back.
test('Stop Keeping Result asks about the kept result, Remove Kept Results shows Not kept, and Recompute Result shows its values', { tag: '@jobs' }, async ({ page, request, studio }) => {
  const project: string = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.keep_result', 'seed', studio.home, 'keep-result'));
  const path = '/api/projects/' + project;
  const inspector = windowInspector(page);
  const keep = inspector.getByRole('checkbox', { name: studioName('keep'), exact: true });
  const size = inspector.locator('[data-result-size]');
  const element = async (wanted: string) => (await trainPlan(request, path)).window_map!.analysis_elements!
    .find(({ name }) => name === wanted)!.requests[0];
  const posted = (route: string, page: Page) => page.waitForResponse((response) =>
    response.request().method() === 'POST' && new URL(response.url()).pathname === path + route);
  const patched = () => page.waitForResponse((response) => response.request().method() === 'PATCH' && new URL(response.url()).pathname === path);
  const asked = page.getByRole('dialog', { name: /^1 kept result · [0-9.,]+\s[kMG]?B$/ });
  async function palette(name: RegExp) {
    await page.keyboard.press('ControlOrMeta+K');
    await page.getByRole('dialog', { name: studioName('commandPalette') }).getByRole('option', { name }).click();
  }
  async function stopKeeping() {
    await palette(/^Stop Keeping Result Align\b/);
  }

  await page.goto('/?project=' + encodeURIComponent(project));
  await mapStep(page, 'analyze').click();
  await tab(page, 'runs').click();
  const admitted = posted('/train-runs', page);
  await runsPanel(page).getByRole('button', { name: studioName('run'), exact: true }).click();
  expect((await admitted).status()).toBe(202);
  await expect.poll(async () => (await element('align')).status, { timeout: jobTimeout }).toBe('succeeded');
  const summarized = (await element('summarize')).result!.job_id;

  await tab(page, 'analysis').click();
  await page.getByRole('tabpanel', { name: studioName('analysis'), exact: true }).getByRole('group', { name: 'Select Align', exact: true }).click();
  await reveal(page, 'inspector');
  await expect(keep).toBeChecked();
  await expect(size).toHaveText(/^[0-9.,]+\s[kMG]?B$/);
  const kept = await size.textContent();

  // Leave saves the mark and leaves the kept result.
  await stopKeeping();
  await expect(asked).toBeVisible();
  const leaving = patched();
  await asked.getByRole('button', { name: studioName('leave'), exact: true }).click();
  const saved = await leaving;
  expect(saved.ok(), await saved.text()).toBe(true);
  const stored = payloadOf(await saved.json() as StudioProjectSnapshot, 'velocity-analysis', analysisDocumentSchemaId);
  expect(stored.operations!.align.keep).toBe(false);
  await expect(keep).not.toBeChecked();
  await expect(size).toHaveText(kept!);

  // Remove Kept Results, once the mark is saved again, leaves the run Not kept and its reader current.
  await palette(/^Undo\b/);
  await expect(keep).toBeChecked();
  await stopKeeping();
  const removing = posted('/result-keeping/remove-kept', page);
  await asked.getByRole('button', { name: studioName('removeKeptResults'), exact: true }).click();
  const removed = await removing;
  expect(removed.ok(), await removed.text()).toBe(true);
  await expect(keep).not.toBeChecked();
  await expect(size).toHaveText(studioName('notKept'));
  await expect(inspector.getByRole('status')).toHaveText(studioRunStatus('succeeded'));
  expect((await element('align')).result?.not_kept).toBe(true);
  const reader = await element('summarize');
  expect([reader.status, reader.result?.job_id, reader.result?.validity?.state]).toEqual(['succeeded', summarized, 'current']);

  // Undo restores the mark, not the output; with no kept result left, Stop Keeping Result does not ask.
  await palette(/^Undo\b/);
  await expect(keep).toBeChecked();
  const marking = patched();
  await stopKeeping();
  expect((await marking).ok()).toBe(true);
  await expect(keep).not.toBeChecked();
  await expect(page.getByRole('dialog', { name: /kept result/ })).toHaveCount(0);

  await tab(page, 'results').click();
  const results = page.getByRole('tabpanel', { name: studioName('results'), exact: true }).getByRole('region', { name: studioName('meanAlign'), exact: true });
  const values = results.getByRole('table', { name: /^Values / });
  await expect(results.getByText(studioName('notKept'), { exact: true })).toBeVisible();
  await expect(values).toHaveCount(0);
  const recomputing = posted('/result-keeping/recompute', page);
  await results.getByRole('button', { name: /^Recompute Result Align\b/ }).click();
  expect((await recomputing).status()).toBe(202);
  await expect(values).toBeVisible({ timeout: jobTimeout });
  await expect(results.getByText(studioName('notKept'), { exact: true })).toHaveCount(0);
});
