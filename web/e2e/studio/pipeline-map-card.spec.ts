import { expect, test } from './fixtures/studio';
import type { Locator } from '@playwright/test';
import { captureStudioWindow, chooseSweepValue, fixture, mapStep, seedManagedProject } from './fixtures/canonicalTrain';
import { managedContinuations, sweptManagedTrain } from './fixtures/seeds/pipelineMap';
import { palette } from './fixtures/page';
import { studioName } from '../../src/components/activity/studioVocabulary';

async function box(locator: Locator) {
  const bounds = await locator.boundingBox();
  expect(bounds).not.toBeNull();
  return bounds!;
}

test('the map card draws one sweep in a line, its head as glyph and name, and the add control outside its border', async ({ page, request }, info) => {
  const { snapshot } = await seedManagedProject(request, await sweptManagedTrain([
    { key: 'batch-size', path: 'training_config.batch_size', values: [2, 4, 8, 16] },
  ]));
  await page.goto(`/?project=${snapshot.project_id}`);
  expect(await page.evaluate(() => document.documentElement.dataset.card)).toBe('ring');

  const card = page.locator('[data-map-step="train"]');
  await mapStep(page, 'train').click();
  await expect(card).toHaveAttribute('data-map-density', 'full');
  const marks = card.locator('.studio-map-run-mark');
  await expect(marks).toHaveCount(4);
  const tops = await Promise.all((await marks.all()).map(async (mark) => Math.round((await box(mark)).y)));
  expect(new Set(tops).size).toBe(1);

  await expect(card.locator('.studio-card__head')).toHaveText(studioName('train'));
  await chooseSweepValue(card, 'Batch Size', '4');
  await expect(card.locator('[id$="-status"]')).toHaveCount(0);
  await expect(card.getByText(/\d+ of \d+/)).toHaveCount(0);

  const add = card.getByRole('button', { name: /^New Step/ });
  for (const zoom of ['Zoom In', 'Zoom In', 'Zoom Out', 'Zoom Out', 'Zoom Out']) {
    const [border, control] = [await box(card), await box(add)];
    expect(control.x).toBeGreaterThan(border.x + border.width);
    await page.getByRole('button', { name: zoom, exact: true }).first().click();
  }
  await mapStep(page, 'train').click();
  await page.getByRole('button', { name: studioName('fitView'), exact: true }).first().click();
  const map = page.locator('[data-studio-focus-region="map"]:visible');
  const shoot = async (name: string) => {
    const path = info.outputPath(`${name}.png`);
    await map.screenshot({ path, animations: 'disabled' });
    await info.attach(name, { path, contentType: 'image/png' });
  };
  await shoot('map-light');
  await captureStudioWindow(page, info, 'window-light');
  await page.evaluate(() => {
    localStorage.setItem('feedbax.settings', JSON.stringify({ theme: 'dark' }));
    window.dispatchEvent(new StorageEvent('storage', { key: 'feedbax.settings' }));
  });
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
  await shoot('map-dark');

  await palette(page, 'cardTurbo');
  await expect(page.locator('html')).toHaveAttribute('data-card', 'turbo');
  await page.reload();
  await expect(page.locator('html')).toHaveAttribute('data-card', 'turbo');
  await mapStep(page, 'train').click();
  await shoot('map-dark-turbo');
});

test('the map drawer keeps New Step in view, aligned with its rows, while its list scrolls', async ({ page, request }, info) => {
  const { snapshot } = await seedManagedProject(request, await managedContinuations(12));
  await page.setViewportSize({ width: 1440, height: 640 });
  await page.goto(`/?project=${snapshot.project_id}`);
  await mapStep(page, 'train').click();
  const drawer = page.getByRole('navigation', { name: studioName('steps') });
  if (!await drawer.isVisible()) await palette(page, 'showSteps');
  const newStep = drawer.getByRole('button', { name: studioName('newStep'), exact: true });
  const before = await box(newStep);
  const list = drawer.locator('.studio-scroll-fade');
  await list.evaluate((node) => { node.scrollTop = node.scrollHeight; });
  await expect.poll(() => list.evaluate((node) => node.scrollTop)).toBeGreaterThan(0);
  expect(await box(newStep)).toEqual(before);
  const row = drawer.getByRole('treeitem', { name: /^Train\b/ });
  await row.scrollIntoViewIfNeeded();
  const glyph = (rowFrame: Locator) => rowFrame.locator(':scope > span').nth(1);
  expect(Math.round((await box(glyph(row))).x)).toBe(Math.round((await box(glyph(newStep))).x));
  await expect(page.locator('[data-map-density="compact"] [id$="-status"]').first()).toBeVisible();
  await captureStudioWindow(page, info, 'drawer-compact');
});

test('choosing one value of a sweep selects and boxes only its row or column', async ({ page, request }) => {
  const { snapshot } = await seedManagedProject(request, await sweptManagedTrain([
    { key: 'batch-size', path: 'training_config.batch_size', values: [2, 4, 8] },
    { key: 'n-batches', path: 'training_config.n_batches', values: [10, 20, 30] },
  ]));
  await page.goto(`/?project=${snapshot.project_id}`);
  const card = page.locator('[data-map-step="train"]');
  await mapStep(page, 'train').click();
  const marks = card.locator('.studio-map-run-mark');
  await expect(marks).toHaveCount(9);

  const boxedAndPressed = async () => {
    const frame = await box(card.locator('.studio-map-group-box'));
    return Promise.all((await marks.all()).map(async (mark) => {
      const bounds = await box(mark);
      const [x, y] = [bounds.x + bounds.width / 2, bounds.y + bounds.height / 2];
      const boxed = x > frame.x && x < frame.x + frame.width && y > frame.y && y < frame.y + frame.height;
      return [boxed, await mark.getAttribute('aria-pressed') === 'true'];
    }));
  };
  for (const [sweep, middle] of [['Batches', '20'], ['Batch Size', '4']]) {
    await chooseSweepValue(card, sweep, middle);
    const cells = await boxedAndPressed();
    expect(cells.filter(([boxed]) => boxed)).toHaveLength(3);
    for (const [boxed, pressed] of cells) expect(pressed).toBe(boxed);
  }
});

test('a card draws New Step and Add Sweep only while hovered, focused or selected, without changing its size', async ({ page, request }) => {
  const { snapshot } = await seedManagedProject(request, await fixture('managed-files'));
  await page.goto(`/?project=${snapshot.project_id}`);

  const card = page.locator('[data-map-step="train"]');
  const controls = [card.getByRole('button', { name: /^New Step/ }), card.getByRole('button', { name: /^Add Sweep/ })];
  const shown = async (opacity: string) => {
    for (const control of controls) await expect(control).toHaveCSS('opacity', opacity);
  };
  const size = () => card.evaluate((element: HTMLElement) => [element.offsetWidth, element.offsetHeight]);
  const away = async () => {
    await page.mouse.move(1, 899);
    await page.evaluate(() => (document.activeElement as HTMLElement | null)?.blur());
  };
  await mapStep(page, 'successor').click();
  await away();
  await expect(card).not.toHaveAttribute('data-selected');
  await expect(card.locator('.studio-map-run-mark').first()).toBeVisible();
  const rest = await size();
  await shown('0');

  await card.locator('.studio-card__head').hover();
  await shown('1');
  expect(await size()).toEqual(rest);

  await away();
  await shown('0');
  await mapStep(page, 'train').focus();
  await expect(card).not.toHaveAttribute('data-selected');
  await shown('1');

  await mapStep(page, 'train').click();
  await expect(card).toHaveAttribute('data-selected', 'true');
  await away();
  await shown('1');
  expect(await size()).toEqual(rest);
});
