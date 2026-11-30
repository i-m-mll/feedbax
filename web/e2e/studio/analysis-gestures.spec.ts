import { expect, test } from './fixtures/studio';
import type { Locator, Page } from '@playwright/test';
import type { StudioProjectDocument } from '../../src/generated/studioContracts';
import { appendManagedFiles, mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { analysisGesturesAnalyze } from './fixtures/seeds/analysisCanvasLayout';

test.use({ viewport: { width: 1440, height: 900 } });

const centre = async (locator: Locator) => {
  const box = (await locator.boundingBox())!;
  return { x: box.x + box.width / 2, y: box.y + box.height / 2 };
};
/** A card's place on the canvas, which the viewport's fit does not change. */
const place = (card: Locator) => card.evaluate((node) => (node as HTMLElement).style.transform);

async function openAnalysis(page: Page, project: string, wires: number) {
  await page.goto('/?project=' + encodeURIComponent(project));
  await mapStep(page, 'analyze').click();
  await page.getByRole('tab', { name: 'Analysis', exact: true }).click();
  const analysis = page.getByRole('tabpanel', { name: 'Analysis', exact: true });
  await expect(analysis.locator('.react-flow__edge')).toHaveCount(wires);
  return analysis;
}

// Catches a canvas that pans when a card is dragged, a dropped card that returns to its laid-out place on reopening, a
// wire dragged to a role that does not fit it being made or its role showing no reason, and a dragged wire that fits
// making no wire.
test('moves Analysis cards and draws wires by dragging', { tag: '@slow' }, async ({ page, request, studio }) => {
  const project: string = JSON.parse(await runProjectFixture(
    'web.e2e.studio.fixtures.canonical_evaluate', 'seed', studio.home, 'analysis-gestures',
  ));
  const path = '/api/projects/' + project;
  const opened = await request.get(path + '/open');
  expect(opened.ok(), await opened.text()).toBe(true);
  const { snapshot } = await opened.json() as StudioProjectDocument;
  await appendManagedFiles(request, snapshot, await analysisGesturesAnalyze());

  let analysis = await openAnalysis(page, project, 2);
  const card = (id: string) => analysis.locator(`.react-flow__node[data-id="${id}"]`);
  const role = (node: string, role: string) => analysis.locator(`.react-flow__handle.target[data-nodeid="${node}"][data-handleid="${role}"]`);
  const row = (handle: Locator) => handle.locator('xpath=..');

  const again = card('again');
  const before = await place(again);
  const head = await centre(again.locator('.studio-card__head'));
  const stored = page.waitForResponse((response) => response.request().method() === 'PUT'
    && new URL(response.url()).pathname === path + '/presentation');
  await page.mouse.move(head.x, head.y);
  await page.mouse.down();
  await page.mouse.move(head.x + 40, head.y + 60, { steps: 8 });
  await page.mouse.move(head.x + 80, head.y + 120, { steps: 8 });
  await page.mouse.up();
  expect((await stored).ok()).toBe(true);
  const dropped = await place(again);
  expect(dropped).not.toBe(before);

  const wired = page.waitForResponse((response) => response.request().method() === 'PATCH' && new URL(response.url()).pathname === path);
  const from = await centre(analysis.locator('.react-flow__handle.source[data-nodeid="align"][data-handleid="velocity"]'));
  const to = role('again', 'velocity');
  await page.mouse.move(from.x, from.y);
  await page.mouse.down();
  await page.mouse.move(from.x + 30, from.y + 10, { steps: 5 });
  await expect(row(to)).toHaveAttribute('data-verdict', 'allowed');
  const refused = row(role('align', 'states'));
  await expect(refused).toHaveAttribute('data-verdict', 'refused');
  await expect(refused.getByRole('status')).not.toBeEmpty();
  const target = await centre(to);
  await page.mouse.move(target.x, target.y, { steps: 10 });
  await page.mouse.up();
  expect((await wired).ok()).toBe(true);
  await expect(analysis.locator('.react-flow__edge')).toHaveCount(3);
  await expect(row(to)).not.toHaveAttribute('data-verdict');

  analysis = await openAnalysis(page, project, 3);
  expect(await place(card('again'))).toBe(dropped);
});
