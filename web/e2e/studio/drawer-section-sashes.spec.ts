import { expect, test } from './fixtures/studio';
import type { Page } from '@playwright/test';
import { fixture, mapStep, seedManagedProject } from './fixtures/canonicalTrain';
import { modelViewDelayStart } from './fixtures/seeds/modelViewSigns';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { tab } from './fixtures/page';

test.use({ viewport: { width: 1400, height: 1200 } });

const section = (page: Page, key: string) => page.locator(`section[data-section-key="${key}"]`);
/** The height a section's body takes in its stack, with the gap a list may leave below the last. */
const bodyHeight = (page: Page, key: string) => section(page, key).evaluate((node) =>
  node.querySelector(':scope > [data-section-body]')!.getBoundingClientRect().height + parseFloat(getComputedStyle(node).marginBottom));
const headerHeight = async (page: Page, key: string) =>
  (await section(page, key).locator(':scope > [data-section-header]').boundingBox())!.height;

async function drag(page: Page, key: string, by: number) {
  const box = (await section(page, key).locator(':scope > [data-section-sash]').boundingBox())!;
  const x = box.x + box.width / 2;
  const y = box.y + box.height / 2;
  await page.mouse.move(x, y);
  await page.mouse.down();
  await page.mouse.move(x, y + by / 2);
  await page.mouse.move(x, y + by);
  await page.mouse.up();
}

/** Waits until no region of the drawer is still loading, so its heights are those of its content. */
const settled = (page: Page) => expect(page.locator('[data-section-stack] [aria-busy="true"]')).toHaveCount(0);
/** The share of the Library and Outline's height the Library takes. */
const libraryShare = async (page: Page) => {
  const library = await bodyHeight(page, 'model.library');
  return library / (library + await bodyHeight(page, 'model.outline'));
};
/** How far the Outline, the last section, ends from the bottom of its stack. */
const fillsStack = (page: Page) => () => section(page, 'model.outline').evaluate((node) =>
  Math.abs(node.getBoundingClientRect().bottom + parseFloat(getComputedStyle(node).marginBottom) - node.parentElement!.getBoundingClientRect().bottom));
const expectHeight = (page: Page, key: string, expected: number) =>
  expect.poll(async () => Math.abs(await bodyHeight(page, key) - expected), { message: key }).toBeLessThan(1.5);

// Catches a header border that does not resize, a drag that resizes one section without the other taking up the height
// (pushing it out of the drawer or leaving a gap), a dragged share lost on reload, and a double click that leaves the
// dragged height. The drawer's own height can change while the window settles, so the Outline is checked against the
// drawer's bottom and the reload against the Library's share, not against heights.
test('dragging the Outline’s top border trades height with the Library, a double click undoes it, and a drag survives a reload', async ({ page, request }) => {
  const { snapshot } = await seedManagedProject(request, await modelViewDelayStart());
  await page.goto(`/?project=${snapshot.project_id}`);
  await mapStep(page, 'train').click();
  await page.keyboard.press('Meta+2');
  await expect(section(page, 'model.library')).toBeVisible();
  await expect(section(page, 'model.outline').getByRole('treeitem').first()).toBeVisible();

  await expect(section(page, 'model.library').locator('section[data-section="group"]').first()).toBeVisible();
  await settled(page);
  const library = await bodyHeight(page, 'model.library');
  await drag(page, 'model.outline', -60);
  await expectHeight(page, 'model.library', library - 60);
  await expect.poll(fillsStack(page)).toBeLessThan(1.5);

  await section(page, 'model.outline').locator(':scope > [data-section-sash]').dblclick();
  await expectHeight(page, 'model.library', library);

  await drag(page, 'model.outline', -60);
  await expectHeight(page, 'model.library', library - 60);
  const share = await libraryShare(page);
  await page.reload();
  await expect(section(page, 'model.library').locator('section[data-section="group"]').first()).toBeVisible();
  await expect(section(page, 'model.outline').getByRole('treeitem').first()).toBeVisible();
  await settled(page);
  await expect.poll(async () => Math.abs(await libraryShare(page) - share)).toBeLessThan(0.005);
});

// Catches a border on a folded header, or on the header under it, that resizes nothing or a different pair; a drag past
// a section's last row that shrinks it further or pushes on into the stack; and a separator the keyboard cannot move.
test('with the middle section folded, either border beside it resizes the two open sections around it', async ({ page, request }) => {
  const { snapshot } = await seedManagedProject(request, await fixture('ordinary-files', '2'));
  const primary = page.locator('[data-slot="primary"]');
  await page.goto(`/?project=${snapshot.project_id}`);
  await mapStep(page, 'train').click();
  await tab(page, 'task').click();
  await primary.locator('.studio-window-slot__header').getByRole('button', { name: /^Task Document / }).click();
  await page.getByRole('menu', { name: studioName('taskDocument'), exact: true }).getByRole('menuitem', { name: studioName('new'), exact: true }).click();
  await page.getByRole('menuitem', { name: 'Delayed reaches', exact: true }).click();
  await page.keyboard.press('Escape');
  const stack = page.locator('[data-studio-focus-region="drawer"] [data-section-stack]');
  // The drawer keeps the lists of the Task it replaces, which has no catch variable, until the new one is read.
  await expect(stack.getByRole('treeitem', { name: 'catch', exact: true })).toBeVisible();
  await expect.poll(() => stack.locator(':scope > section[data-section-key]').count()).toBeGreaterThanOrEqual(3);
  const [top, middle, bottom] = await stack.locator(':scope > section[data-section-key]')
    .evaluateAll((sections) => sections.slice(0, 3).map((node) => (node as HTMLElement).dataset.sectionKey!));
  for (const key of [top, middle, bottom]) {
    if (!await section(page, key).getAttribute('data-open')) await section(page, key).locator(':scope > [data-section-header] button').click();
  }
  await section(page, middle).locator(':scope > [data-section-header] button').click();
  await expect(section(page, middle)).not.toHaveAttribute('data-open');

  await expect(section(page, top).getByRole('treeitem').first()).toBeVisible();
  await expect(section(page, bottom).getByRole('treeitem').first()).toBeVisible();
  await settled(page);
  const first = await bodyHeight(page, top);
  const last = await bodyHeight(page, bottom);
  const row = await headerHeight(page, bottom);
  const by = Math.min(40, Math.floor(last - row) - 1);
  expect(by).toBeGreaterThan(8);
  await drag(page, middle, by);
  await expectHeight(page, top, first + by);
  await expectHeight(page, bottom, last - by);

  await drag(page, bottom, -by);
  await expectHeight(page, top, first);
  await expectHeight(page, bottom, last);

  await drag(page, bottom, 2000);
  await expectHeight(page, bottom, row);
  await expectHeight(page, top, first + last - row);

  const shrunk = await bodyHeight(page, bottom);
  await section(page, middle).locator(':scope > [data-section-sash]').focus();
  await page.keyboard.press('ArrowUp');
  await expectHeight(page, bottom, shrunk + 8);
});
