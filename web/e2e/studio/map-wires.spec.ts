import { expect, test } from './fixtures/studio';
import type { Locator, Page } from '@playwright/test';
import type { StudioProjectSnapshot } from '../../src/generated/studioContracts';
import { mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { pick } from './fixtures/controls';
import { storedStep } from './fixtures/stored';

test.use({ viewport: { width: 1440, height: 900 } });

/** Clicks a wire near its reader's end, where no other wire crosses it, with `button`. */
async function clickWire(wire: Locator, button: 'left' | 'right' = 'left') {
  const point = await wire.evaluate((path: SVGPathElement) => {
    const { x, y } = path.getPointAtLength(path.getTotalLength() * 0.9).matrixTransform(path.getScreenCTM()!);
    return { x, y };
  });
  await wire.page().mouse.click(point.x, point.y, { button });
}

/** Drags a wire from a card's output handle to another card, once the map draws the saved revision's plan. */
async function wire(page: Page, source: string, target: string) {
  const card = page.locator(`[data-map-step="${target}"]`);
  await expect(page.getByRole('region', { name: 'Pipeline Map', exact: true }).last()).not.toHaveAttribute('aria-busy', 'true');
  await page.locator(`[data-map-step="${source}"]`).hover();
  await page.locator(`[data-map-handle="${source}"]`).hover();
  await page.mouse.down();
  await card.hover({ position: { x: 40, y: 12 } });
  await expect(card).toHaveAttribute('data-pick', 'allowed');
  await page.mouse.up();
}

test('a map wire is selected, edited in the Inspector, removed with Backspace, and restored by Undo', { tag: '@round' }, async ({ page, request, studio }) => {
  const project = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.list_inputs', 'seed', studio.home, 'wires'));
  const path = '/api/projects/' + project;
  const inspector = page.getByRole('complementary', { name: 'Inspector', exact: true });
  async function subject() {
    const response = await request.get(path);
    expect(response.ok(), await response.text()).toBe(true);
    return storedStep(await response.json() as StudioProjectSnapshot, 'conditions')?.inputs?.subject;
  }
  async function saved(action: () => Promise<unknown>) {
    const saving = page.waitForResponse((response) =>
      response.request().method() === 'PATCH' && new URL(response.url()).pathname === path);
    await action();
    const response = await saving;
    expect(response.ok(), await response.text()).toBe(true);
    await expect(page.getByText('Edited', { exact: true })).toBeHidden();
  }

  await page.goto('/?project=' + encodeURIComponent(project), { waitUntil: 'domcontentloaded' });
  await mapStep(page, 'conditions').click();
  await saved(() => wire(page, 'train_b', 'conditions'));
  expect(await subject()).toEqual([{ step: 'train', checkpoint: 'last' }, { step: 'train_b', checkpoint: 'last' }]);

  const hit = page.locator('[data-map-wire-hit^=\'["train_b","conditions"\']');
  await clickWire(hit);
  await expect(page.locator('[data-map-edge^=\'["train_b","conditions"\']')).toHaveAttribute('data-map-selected', 'true');
  const shown = inspector.getByRole('region', { name: 'Wire', exact: true });
  await expect(shown.getByRole('combobox', { name: 'Subject', exact: true })).toHaveCount(0);
  await pick(shown.getByRole('combobox', { name: 'Checkpoint', exact: true }), 'At');
  await saved(async () => {
    await shown.getByRole('textbox', { name: 'Update', exact: true }).fill('1');
    await shown.getByRole('textbox', { name: 'Update', exact: true }).press('Enter');
  });
  expect(await subject()).toEqual([{ step: 'train', checkpoint: { at: 1 } }, { step: 'train_b', checkpoint: { at: 1 } }]);

  await saved(() => page.keyboard.press('Backspace'));
  expect(await subject()).toEqual({ step: 'train', checkpoint: { at: 1 } });
  await expect(hit).toHaveCount(0);
  await expect(page.locator('[data-map-edge^=\'["train","conditions"\']')).toHaveCount(1);

  await saved(() => page.keyboard.press('ControlOrMeta+z'));
  expect(await subject()).toEqual([{ step: 'train', checkpoint: { at: 1 } }, { step: 'train_b', checkpoint: { at: 1 } }]);
  await expect(hit).toHaveCount(1);

  // A wire's context menu removes it too.
  await clickWire(hit, 'right');
  await saved(() => page.getByRole('menu').getByRole('menuitem', { name: /^Remove/ }).click());
  expect(await subject()).toEqual({ step: 'train', checkpoint: { at: 1 } });
});
