import { expect, test } from './fixtures/studio';
import type { Locator, Page } from '@playwright/test';
import { mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { pick } from './fixtures/controls';
import { holdPlan } from './fixtures/heldRequest';
import { storedStep } from './fixtures/stored';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { editsSaved, readSaved, windowInspector } from './fixtures/page';

/** Clicks a wire near its reader's end, where no other wire crosses it, with `button`, once the map has drawn the saved plan and its cards have stopped moving. */
async function clickWire(wire: Locator, button: 'left' | 'right' = 'left') {
  const page = wire.page();
  await expect(page.getByRole('region', { name: studioName('pipelineMap'), exact: true }).last()).not.toHaveAttribute('aria-busy', 'true');
  const at = () => wire.evaluate((path: SVGPathElement) => new Promise<{ x: number; y: number }>((resolve) =>
    requestAnimationFrame(() => {
      const { x, y } = path.getPointAtLength(path.getTotalLength() * 0.9).matrixTransform(path.getScreenCTM()!);
      resolve({ x, y });
    })));
  let point = await at();
  await expect.poll(async () => {
    const prior = point;
    point = await at();
    return prior.x === point.x && prior.y === point.y;
  }).toBe(true);
  await page.mouse.click(point.x, point.y, { button });
}

/** Drags a wire from a card's output handle to another card, once the map draws the saved revision's plan. */
async function wire(page: Page, source: string, target: string) {
  const card = page.locator(`[data-map-step="${target}"]`);
  await expect(page.getByRole('region', { name: studioName('pipelineMap'), exact: true }).last()).not.toHaveAttribute('aria-busy', 'true');
  await page.locator(`[data-map-step="${source}"]`).hover();
  await page.locator(`[data-map-handle="${source}"]`).hover();
  await page.mouse.down();
  await card.hover({ position: { x: 40, y: 12 } });
  await expect(card).toHaveAttribute('data-pick', 'allowed');
  await page.mouse.up();
}

test('a map wire is selected, edited in the Inspector, removed with Backspace, and restored by Undo', { tag: '@jobs' }, async ({ page, request, studio }) => {
  const project = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.list_inputs', 'seed', studio.home, 'wires'));
  const path = '/api/projects/' + project;
  const inspector = windowInspector(page);
  async function subject() {
    return storedStep(await readSaved(request, path), 'conditions')?.inputs?.subject;
  }
  async function saved(action: () => Promise<unknown>) {
    const saving = page.waitForResponse((response) =>
      response.request().method() === 'PATCH' && new URL(response.url()).pathname === path);
    await action();
    const response = await saving;
    expect(response.ok(), await response.text()).toBe(true);
    await editsSaved(page);
  }

  await page.goto('/?project=' + encodeURIComponent(project), { waitUntil: 'domcontentloaded' });
  await mapStep(page, 'conditions').click();
  await saved(() => wire(page, 'train_b', 'conditions'));
  expect(await subject()).toEqual([{ step: 'train', checkpoint: 'last' }, { step: 'train_b', checkpoint: 'last' }]);

  const hit = page.locator('[data-map-wire-hit^=\'["train_b","conditions"\']');
  await clickWire(hit);
  await expect(page.locator('[data-map-edge^=\'["train_b","conditions"\']')).toHaveAttribute('data-map-selected', 'true');
  const shown = inspector.getByRole('region', { name: studioName('wire'), exact: true });
  await expect(shown.getByRole('combobox', { name: studioName('subject'), exact: true })).toHaveCount(0);
  await pick(shown.getByRole('combobox', { name: studioName('checkpoint'), exact: true }), 'At');
  await saved(async () => {
    await shown.getByRole('textbox', { name: studioName('update'), exact: true }).fill('1');
    await shown.getByRole('textbox', { name: studioName('update'), exact: true }).press('Enter');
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

/** The map's columns of cards, each with its left edge on screen and its cards from top to bottom, and its wires. */
async function layout(page: Page) {
  const { cards, wires } = await page.locator('[data-map-canvas]').first().evaluate((map) => ({
    cards: [...map.querySelectorAll<HTMLElement>('[data-map-card]')].map((card) => {
      const { left, top } = card.getBoundingClientRect();
      return { id: card.dataset.mapStep!, left, top };
    }).sort((a, b) => a.left - b.left || a.top - b.top),
    wires: [...map.querySelectorAll<SVGElement>('[data-map-edge]')].map((wire) => wire.dataset.mapEdge!).sort(),
  }));
  const columns: { left: number; cards: string[] }[] = [];
  for (const card of cards) {
    const column = columns.at(-1);
    if (column && card.left - column.left < 2) column.cards.push(card.id);
    else columns.push({ left: card.left, cards: [card.id] });
  }
  return { columns, wires };
}

/** Whether two layouts have the same columns of cards in the same order, at the same place to within a pixel. */
function sameLayout(a: Awaited<ReturnType<typeof layout>>, b: typeof a) {
  return a.wires.join() === b.wires.join() && a.columns.length === b.columns.length &&
    a.columns.every((column, index) => column.cards.join() === b.columns[index].cards.join() &&
      Math.abs(column.left - b.columns[index].left) < 1.5);
}

// Catches: a map drawn as one column without wires until its plan is read, cards or the view moving as it is, and a
// new wire that is not drawn until its revision's plan is read.
test('the map is laid out, and a new wire drawn, before the plan is read', async ({ page, studio }) => {
  const project = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.list_inputs', 'seed', studio.home, 'map-before-plan'));
  const path = '/api/projects/' + project;
  const opening = await holdPlan(page, path);
  await page.goto('/?project=' + encodeURIComponent(project));
  await opening.sent;
  const wires = page.locator('[data-map-canvas] [data-map-edge]');
  await expect(wires).toHaveCount(3);
  await expect(page.locator('[data-map-card] [data-status-unread], [data-map-card] [data-status-mark]')).toHaveCount(0);
  const before = await layout(page);
  expect(before.columns.map(({ cards }) => cards)).toEqual([['train', 'train_b'], ['conditions', 'conditions_b'], ['analyze']]);
  opening.release();
  await expect(page.locator('[data-map-card] [data-status-mark]').first()).toBeVisible();
  expect(sameLayout(await layout(page), before), JSON.stringify(before)).toBe(true);

  const edited = await holdPlan(page, path);
  await wire(page, 'train_b', 'conditions');
  await edited.sent;
  await expect(page.locator('[data-map-edge^=\'["train_b","conditions"\']')).toHaveCount(1);
  await expect(wires).toHaveCount(4);
  edited.release();
  await expect(page.getByRole('region', { name: studioName('pipelineMap'), exact: true }).last()).not.toHaveAttribute('aria-busy', 'true');
  await expect(wires).toHaveCount(4);
});

// Catches: a map of compact cards that zooms out, moving every card, as each one's statuses take a new line.
test('a compact card keeps its size as the plan is read', async ({ page, studio }) => {
  await page.setViewportSize({ width: 540, height: 850 });
  const project = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.list_inputs', 'seed', studio.home, 'compact-before-plan'));
  const opening = await holdPlan(page, '/api/projects/' + project);
  await page.goto('/?project=' + encodeURIComponent(project));
  await opening.sent;
  // Every step's card is compact, the selected one included: selecting moves no card.
  const cards = page.locator('[data-map-canvas] [data-map-density="compact"]');
  await expect(cards).toHaveCount(5);
  const heights = () => cards.evaluateAll((all) => all.map((card) => (card as HTMLElement).offsetHeight));
  const before = await heights();
  opening.release();
  await expect(cards.locator('[data-status-mark]')).toHaveCount(5);
  expect(await heights()).toEqual(before);
});
