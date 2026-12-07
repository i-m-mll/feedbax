import { rm, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import type { Page } from '@playwright/test';
import { expect, test } from './fixtures/studio';
import { mapCard, mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { reveal } from './fixtures/controls';

test.use({ viewport: { width: 1440, height: 900 }, studioBackend: 'held' });

const module = 'web.e2e.studio.fixtures.populated';
const inspectorOf = (page: Page) => page.getByRole('complementary', { name: 'Inspector', exact: true });

// Catches: a step drawn only once every step has compiled; a compiled step's Inspector waiting for the others; other
// steps losing what they showed, or Run acting before they compile; and cards that move as the other steps arrive.
test('a step compiled first is drawn and inspected while the others keep what they showed', async ({ page, studio }) => {
  test.setTimeout(300_000);
  const project: string = JSON.parse(await runProjectFixture(module, 'seed', studio.home, 'plan-steps'));
  await runProjectFixture(module, 'results', studio.home, 'plan-steps', '5');
  await page.goto(`/?project=${encodeURIComponent(project)}`);
  const checked = mapCard(page, 'evaluate-0').locator('[data-status-mark="succeeded"]');
  await expect(checked.first()).toBeVisible();
  await expect.poll(() => page.evaluate((key) => localStorage.getItem(key), `feedbax.studio.last-seen.${project}`)).not.toBeNull();
  const marks = await checked.count();
  const boxes = () => page.locator('[data-map-card]').evaluateAll((cards) => cards.map((card) => {
    const { x, y, width, height } = card.getBoundingClientRect();
    return [card.getAttribute('data-map-step'), ...[x, y, width, height].map(Math.round)];
  }));

  // A new backend process compiles from nothing, and the gate holds every step after Train 0.
  const gate = join(studio.home, 'compile-gate');
  await writeFile(gate, 'train-0');
  await studio.stopBackend();
  await studio.startBackend();
  await page.reload();
  await expect(mapCard(page, 'evaluate-0').locator('[data-status-seen="succeeded"]')).toHaveCount(marks);
  await expect(mapCard(page, 'evaluate-0')).toHaveAttribute('aria-busy', 'true');
  await expect(mapCard(page, 'train-0')).not.toHaveAttribute('aria-busy', 'true');
  await expect(page.getByRole('button', { name: 'Run', exact: true }).first()).toBeDisabled();
  await mapStep(page, 'train-0').click();
  await reveal(page, 'Inspector');
  const inspector = inspectorOf(page);
  await expect(inspector.locator('h3')).toHaveText('Train 0');
  await expect(inspector.getByRole('textbox', { name: 'Batches', exact: true })).toBeEditable();
  await expect(inspector.locator('[aria-busy="true"]')).toHaveCount(0);
  const before = await boxes();

  await rm(gate);
  await expect(page.locator('[data-map-card][aria-busy="true"]')).toHaveCount(0);
  await expect(checked).toHaveCount(marks);
  expect(await boxes()).toEqual(before);
});
