import { expect, test } from './fixtures/studio';
import type { Page } from '@playwright/test';
import { mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { storedStep } from './fixtures/stored';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { readSaved, recordProjectRequests } from './fixtures/page';

const study = ['Study'];
const bank = ['Study', 'Test bank'];
const frame = (page: Page, path: readonly string[]) => page.locator(`[data-map-frame='${JSON.stringify(path)}']`);
const collapsedCard = (page: Page, path: readonly string[]) => page.locator(`[data-map-group='${JSON.stringify(path)}']`);

async function box(page: Page, path: readonly string[]) {
  return (await frame(page, path).boundingBox())!;
}

test('nested groups draw as frames in frames, collapse to one card, keep their state, and move and rename from the palette', async ({ page, request, studio }) => {
  const projectId: string = JSON.parse(await runProjectFixture(
    'web.e2e.studio.fixtures.canonical_evaluate', 'seed-nested-groups', studio.home, 'nested-groups',
  ));
  const saved = () => readSaved(request, `/api/projects/${projectId}`);
  const storedPaths = async () => {
    const snapshot = await saved();
    return Object.fromEntries(['train', 'baseline', 'conditions', 'finite'].map((step) => [step, storedStep(snapshot, step)?.group ?? []]));
  };
  async function command(name: string) {
    await page.getByRole('button', { name: studioName('commandPalette'), exact: true }).click();
    await page.getByRole('dialog', { name: studioName('commandPalette') }).getByRole('option', { name, exact: true }).click();
  }
  const drawer = () => page.getByRole('navigation', { name: studioName('steps'), exact: true });
  const toggle = (name: string) => drawer().getByRole('button', { name, exact: true });

  await page.goto(`/?project=${encodeURIComponent(projectId)}`);
  await expect(frame(page, study)).toBeVisible();
  await expect(collapsedCard(page, bank)).toBeVisible();

  const requests = recordProjectRequests(page);
  const stored = page.waitForResponse((response) => response.request().method() === 'PUT' && response.url().endsWith('/presentation'));
  await toggle('Expand Study / Test bank').click();
  await stored;
  await expect(frame(page, bank)).toBeVisible();
  // A presentation save is answered with the members it changed, which the window merges: it reads no project.
  await page.waitForTimeout(500);
  expect(requests.readsAfter('PUT', '/presentation')).toEqual([]);
  const outer = await box(page, study), inner = await box(page, bank);
  expect(inner.x).toBeGreaterThanOrEqual(outer.x);
  expect(inner.y).toBeGreaterThanOrEqual(outer.y);
  expect(inner.x + inner.width).toBeLessThanOrEqual(outer.x + outer.width + 1);
  expect(inner.y + inner.height).toBeLessThanOrEqual(outer.y + outer.height + 1);
  await toggle('Collapse Study / Test bank').click();
  await expect(collapsedCard(page, bank)).toBeVisible();

  await toggle('Collapse Study').click();
  await expect(collapsedCard(page, study)).toBeVisible();
  await expect(collapsedCard(page, study)).toContainText('3');
  for (const step of ['train', 'baseline', 'conditions']) await expect(mapStep(page, step)).toHaveCount(0);
  await expect(mapStep(page, 'finite')).toBeVisible();

  await toggle('Expand Study').click();
  await expect(frame(page, study)).toBeVisible();
  await expect(collapsedCard(page, bank)).toBeVisible();
  await expect.poll(async () => (await saved()).presentation?.groups)
    .toEqual([{ name: 'Study', groups: [{ name: 'Test bank', collapsed: true }] }]);

  await page.reload();
  await expect(frame(page, study)).toBeVisible();
  await expect(collapsedCard(page, bank)).toBeVisible();

  await collapsedCard(page, bank).locator('button[data-canvas-focus]').click();
  await command('Move Group Study / Test bank to Other');
  await expect.poll(storedPaths).toEqual({
    train: study, baseline: ['Other', 'Test bank'], conditions: ['Other', 'Test bank'], finite: ['Other'],
  });
  await expect(collapsedCard(page, ['Other', 'Test bank'])).toBeVisible();

  await drawer().getByText('Other', { exact: true }).click();
  await command('Rename Group Other');
  const name = drawer().getByRole('textbox');
  await expect(name).toBeFocused();
  await name.fill('Renamed');
  await name.press('Enter');
  await expect.poll(storedPaths).toEqual({
    train: study, baseline: ['Renamed', 'Test bank'], conditions: ['Renamed', 'Test bank'], finite: ['Renamed'],
  });
  await expect.poll(async () => (await saved()).presentation?.groups)
    .toEqual([{ name: 'Study' }, { name: 'Renamed', groups: [{ name: 'Test bank', collapsed: true }] }]);
});
