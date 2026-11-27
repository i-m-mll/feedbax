import { expect, test } from './fixtures/studio';
import type { Locator, Page } from '@playwright/test';
import { mapStep, seedManagedProject } from './fixtures/canonicalTrain';
import { storedModelDragChain } from './fixtures/seeds/storedModelDrag';

test.use({ viewport: { width: 1440, height: 900 } });

type Places = Map<string, { x: number; y: number }>;

async function places(model: Locator): Promise<Places> {
  const found = await model.locator('.react-flow__node').evaluateAll((nodes) => nodes.map((node) => {
    const { x, y } = node.getBoundingClientRect();
    return [node.getAttribute('data-id')!, { x, y }] as const;
  }));
  return new Map(found);
}

function moved(before: Places, after: Places) {
  return [...before].filter(([id, { x, y }]) => {
    const now = after.get(id)!;
    return Math.abs(now.x - x) > 1 || Math.abs(now.y - y) > 1;
  }).map(([id]) => id).sort();
}

async function edited(page: Page, act: () => Promise<void>) {
  const saved = page.waitForResponse((response) => response.request().method() === 'POST'
    && new URL(response.url()).pathname.endsWith('/model/edit'));
  await act();
  expect((await saved).ok()).toBe(true);
}

async function drag(page: Page, card: Locator, by: { x: number; y: number }) {
  const box = (await card.locator('header').boundingBox())!;
  await edited(page, async () => {
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    await page.mouse.down();
    await page.mouse.move(box.x + box.width / 2 + by.x / 2, box.y + box.height / 2 + by.y / 2);
    await page.mouse.move(box.x + box.width / 2 + by.x, box.y + box.height / 2 + by.y);
    await page.mouse.up();
  });
}

async function undo(page: Page) {
  await page.getByRole('button', { name: 'Command Palette', exact: true }).click();
  await page.getByRole('dialog', { name: 'Command Palette' }).getByRole('option', { name: /^Undo\b/ }).click();
}

test('a Model with no stored positions keeps every card in place when one is moved, and Arrange puts it back as one undo step', async ({ page, request }) => {
  const { snapshot } = await seedManagedProject(request, await storedModelDragChain(20));
  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'train').click();
  await page.getByRole('tab', { name: 'Model', exact: true }).click();
  const model = page.getByRole('tabpanel', { name: 'Model', exact: true });
  await expect(model.locator('.react-flow__node')).toHaveCount(22);
  await expect(model.locator('[data-arranging]')).toHaveCount(0);
  await model.getByRole('button', { name: 'Fit View', exact: true }).click();
  const card = model.locator('.react-flow__node[data-id="sum-10"]');
  const shown = await places(model);

  await drag(page, card, { x: 0, y: 160 });
  await expect.poll(async () => moved(shown, await places(model))).toEqual(['sum-10']);

  await undo(page);
  await expect.poll(async () => moved(shown, await places(model))).toEqual([]);

  await drag(page, card, { x: 0, y: 160 });
  const dragged = await places(model);
  await edited(page, () => model.getByRole('button', { name: 'Arrange', exact: true }).click());
  await expect.poll(async () => moved(shown, await places(model))).toEqual([]);

  await undo(page);
  await expect.poll(async () => moved(dragged, await places(model))).toEqual([]);
});
