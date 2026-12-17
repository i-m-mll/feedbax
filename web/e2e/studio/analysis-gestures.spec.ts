import { expect, jobTimeout, test } from './fixtures/studio';
import type { Locator, Page } from '@playwright/test';
import type { StudioProjectDocument } from '../../src/generated/studioContracts';
import { appendManagedFiles, mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { analysisChoicesAnalyze, analysisGesturesAnalyze } from './fixtures/seeds/analysisCanvasLayout';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { tab } from './fixtures/page';

const centre = async (locator: Locator) => {
  const box = (await locator.boundingBox())!;
  return { x: box.x + box.width / 2, y: box.y + box.height / 2 };
};
/** A card's place on the canvas, which the viewport's fit does not change. */
const place = (card: Locator) => card.evaluate((node) => (node as HTMLElement).style.transform);

async function openAnalysis(page: Page, project: string, wires: number) {
  await page.goto('/?project=' + encodeURIComponent(project));
  await mapStep(page, 'analyze').click();
  await tab(page, 'analysis').click();
  const analysis = page.getByRole('tabpanel', { name: studioName('analysis'), exact: true });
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
  const opened = await request.post(path + '/op/readProjectOpened', { data: {} });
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
  const stored = page.waitForResponse((response) => response.request().method() === 'POST'
    && new URL(response.url()).pathname === path + '/op/writeProjectPresentation');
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
  const to = role('again', 'dataset');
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

// Catches an Analyze step open while the Evaluate it reads finishes that keeps refusing a wire from the Evaluate's input
// because its runs are not done.
test('an open Analyze step takes its Evaluate\'s data once it is Done, with no edit or reload', { tag: '@jobs' }, async ({ page, request, studio }) => {
  const project: string = JSON.parse(await runProjectFixture(
    'web.e2e.studio.fixtures.canonical_evaluate', 'seed', studio.home, 'analysis-choices',
  ));
  const path = '/api/projects/' + project;
  const opened = await request.post(path + '/op/readProjectOpened', { data: {} });
  expect(opened.ok(), await opened.text()).toBe(true);
  const { snapshot: initial } = await opened.json() as StudioProjectDocument;
  const { snapshot } = await appendManagedFiles(request, initial, await analysisChoicesAnalyze());

  const finished = page.getByRole('log', { name: studioName('status'), exact: true });
  const run = async (step: string, message: string) => {
    const submitted = await request.post(path + '/train-runs', { data: {
      token: `${step}-${project}`, revision: snapshot.revision, run_keys: [{ variant: 'default', step, row: 'default' }],
    } });
    expect(submitted.status(), await submitted.text()).toBe(202);
    await expect(finished.getByText(message, { exact: true })).toBeAttached({ timeout: jobTimeout });
  };
  const analysis = await openAnalysis(page, project, 2);
  await run('train', 'Train · Train: Done');

  const to = analysis.locator('.react-flow__handle.target[data-nodeid="again"][data-handleid="states"]');
  const row = to.locator('xpath=..');
  const carry = async () => {
    const from = await centre(analysis.locator('.react-flow__handle.source[data-nodeid="states"]'));
    await page.mouse.move(from.x, from.y);
    await page.mouse.down();
    await page.mouse.move(from.x + 30, from.y + 10, { steps: 5 });
  };

  await carry();
  await expect(row).toHaveAttribute('data-verdict', 'refused');
  await page.mouse.up();

  await run('baseline', 'Evaluate · Baseline: Done');
  await carry();
  await expect(row).toHaveAttribute('data-verdict', 'allowed');
  const target = await centre(to);
  await page.mouse.move(target.x, target.y, { steps: 10 });
  const wired = page.waitForResponse((response) => response.request().method() === 'PATCH' && new URL(response.url()).pathname === path);
  await page.mouse.up();
  expect((await wired).ok()).toBe(true);
  await expect(analysis.locator('.react-flow__edge')).toHaveCount(3);
});
