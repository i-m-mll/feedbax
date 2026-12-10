import { expect, test, jobTimeout } from './fixtures/studio';
import type { Page } from '@playwright/test';
import { analysisDocumentSchemaId, type StudioProjectSnapshot } from '../../src/generated/studioContracts';
import { mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { reveal } from './fixtures/controls';
import { payloadOf, trainPlan } from './fixtures/stored';

test.use({ viewport: { width: 1440, height: 900 } });

// Catches an Analyze node whose Inspector shows no Keep or no size; a Stop Keeping Result that saves nothing or leaves
// the released output looking kept, stale or failed; and a Recompute Result that does not bring the values back.
test('a node not kept shows Not kept once its reader has run, and Recompute Result shows its values', { tag: '@jobs' }, async ({ page, request, studio }) => {
  const project: string = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.keep_result', 'seed', studio.home, 'keep-result'));
  const path = '/api/projects/' + project;
  const tab = (name: string) => page.getByRole('tab', { name, exact: true });
  const inspector = page.getByRole('complementary', { name: 'Inspector', exact: true });
  const keep = inspector.getByRole('checkbox', { name: 'Keep', exact: true });
  const size = inspector.locator('[data-result-size]');
  const align = async () => (await trainPlan(request, path)).window_map!.analysis_elements!
    .find(({ name }) => name === 'align')!.requests[0];
  const posted = (route: string, page: Page) => page.waitForResponse((response) =>
    response.request().method() === 'POST' && new URL(response.url()).pathname === path + route);
  async function palette(name: RegExp) {
    await page.keyboard.press('ControlOrMeta+K');
    await page.getByRole('dialog', { name: 'Command Palette' }).getByRole('option', { name }).click();
  }

  await page.goto('/?project=' + encodeURIComponent(project));
  await mapStep(page, 'analyze').click();
  await tab('Runs').click();
  const admitted = posted('/train-runs', page);
  await page.getByRole('tabpanel', { name: 'Runs', exact: true }).getByRole('button', { name: 'Run', exact: true }).click();
  expect((await admitted).status()).toBe(202);
  await expect.poll(async () => (await align()).status, { timeout: jobTimeout }).toBe('succeeded');

  await tab('Analysis').click();
  await page.getByRole('tabpanel', { name: 'Analysis', exact: true }).getByRole('group', { name: 'Select Align', exact: true }).click();
  await reveal(page, 'Inspector');
  await expect(keep).toBeChecked();
  await expect(size).toHaveText(/^[0-9.,]+\s[kMG]?B$/);

  const saving = page.waitForResponse((response) => response.request().method() === 'PATCH' && new URL(response.url()).pathname === path);
  await palette(/^Stop Keeping Result Align\b/);
  const saved = await saving;
  expect(saved.ok(), await saved.text()).toBe(true);
  const stored = payloadOf(await saved.json() as StudioProjectSnapshot, 'velocity-analysis', analysisDocumentSchemaId);
  expect(stored.operations!.align.keep).toBe(false);
  await expect(keep).not.toBeChecked();

  const again = posted('/train-runs', page);
  await palette(/^Run Again\b/);
  expect((await again).status()).toBe(202);
  await expect.poll(async () => (await align()).result?.not_kept, { timeout: jobTimeout }).toBe(true);
  await expect(size).toHaveText('Not kept');
  await expect(inspector.getByRole('status')).toHaveText('Done');

  await tab('Results').click();
  const results = page.getByRole('tabpanel', { name: 'Results', exact: true }).getByRole('region', { name: 'Align', exact: true });
  const values = results.getByRole('table', { name: /^Values / });
  await expect(results.getByText('Not kept', { exact: true })).toBeVisible();
  await expect(values).toHaveCount(0);
  const recomputing = posted('/result-keeping/recompute', page);
  await results.getByRole('button', { name: /^Recompute Result Align\b/ }).click();
  expect((await recomputing).status()).toBe(202);
  await expect(values).toBeVisible({ timeout: jobTimeout });
  await expect(results.getByText('Not kept', { exact: true })).toHaveCount(0);
});
