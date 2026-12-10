import { expect, test } from './fixtures/studio';
import { mkdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { captureStudioWindow, mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { detailsDrawer, windowInspector } from './fixtures/page';

test('Studio visual decisions use shell roles and keep the narrow window usable', async ({ page, studio }, info) => {
  const id = 'visual-decisions';
  const folder = join(studio.home, 'state', 'web', 'projects', id);
  await runProjectFixture('tests.fixtures.scene_geometry', 'seed', folder);
  const steps = join(folder, 'steps');
  await mkdir(steps, { recursive: true });
  const kinds = { train: 'Train', evaluate: 'Evaluate', analyze: 'Analyze', report: 'Report' };
  await Promise.all(Object.entries(kinds).map(([kind, label]) => writeFile(join(steps, `${kind}.json`), JSON.stringify({
    kind, label, base: { inline: kind === 'train' ? { trial_documents: { model: { document: 'chain' } } } : {} },
  }))));
  await page.goto(`/?project=${id}`);
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'light');
  await page.getByRole('button', { name: studioName('showMap'), exact: true }).click();
  // A card is drawn once the map is placed; a key pressed before that reaches no card.
  await expect(mapStep(page, 'train')).toBeVisible();
  await mapStep(page, 'train').press('Enter');
  const cards = page.locator('[data-map-card]');
  await expect(cards).toHaveCount(4);
  const colors = await cards.evaluateAll((elements) => {
    const probe = document.createElement('span');
    document.body.append(probe);
    const variables = (names: string[]) => names.map((name) => {
      probe.style.color = `var(--${name})`;
      return getComputedStyle(probe).color;
    });
    const kindTints = variables(elements.map((element) => `studio-kind-${(element as HTMLElement).dataset.mapStep}`));
    const reserved = variables(['studio-shell-accent', ...['warning', 'running', 'success', 'failure'].map((role) => `studio-status-${role}`)]);
    const unselected = elements.flatMap((element, index) => element.hasAttribute('data-selected') ? []
      : [{ border: getComputedStyle(element).borderTopColor, tint: kindTints[index] }]);
    probe.remove();
    return { kindTints, reserved, unselected };
  });
  expect(new Set(colors.kindTints).size).toBe(4);
  for (const color of colors.kindTints) expect(colors.reserved).not.toContain(color);
  expect(colors.unselected).toHaveLength(3);
  for (const { border, tint } of colors.unselected) expect(border).toBe(tint);
  await captureStudioWindow(page, info, 'visual-map-kinds');
  const greyscale = await page.addStyleTag({ content: 'html { filter: grayscale(1) }' });
  for (const kind of ['Train', 'Evaluate', 'Analyze', 'Report']) {
    await expect(cards.getByRole('img', { name: kind, exact: true })).toHaveCount(1);
  }
  await captureStudioWindow(page, info, 'visual-map-greyscale');
  await greyscale.evaluate((node) => (node as ChildNode).remove());

  await page.getByRole('button', { name: studioName('showBoth'), exact: true }).click();
  await page.getByRole('button', { name: studioName('splitDetails'), exact: true }).click();
  const scene = page.getByRole('tabpanel', { name: studioName('scene'), exact: true });
  const upper = scene.getByRole('button', { name: 'Select upper', exact: true }).filter({ has: page.locator('polyline') });
  const body = upper.locator('polyline');
  await expect(body).toBeVisible();
  const before = await body.evaluate((node) => getComputedStyle(node).stroke);
  expect(colors.reserved).not.toContain(before);
  await upper.press('Enter');
  await expect(upper).toHaveAttribute('aria-pressed', 'true');
  await expect(body).not.toHaveCSS('stroke', before);
  await expect(body).toHaveCSS('stroke', await scene.evaluate((node) => getComputedStyle(node).color));
  await captureStudioWindow(page, info, 'visual-scene-selection');

  // The Evaluate reads no Model, so its Scene gives the slot back to Runs, which supplies no drawer.
  await mapStep(page, 'evaluate').press('Enter');
  const primary = page.locator('[data-slot="primary"]').getByRole('tabpanel');
  const secondary = page.locator('[data-slot="secondary"]').getByRole('tabpanel');
  await expect(secondary).toHaveAccessibleName(studioName('runs'));
  await secondary.focus();
  await expect(detailsDrawer(page)).toBeHidden();
  await page.getByRole('button', { name: studioName('hideInspector'), exact: true }).click();
  await page.setViewportSize({ width: 620, height: 860 });
  await expect(detailsDrawer(page)).toBeHidden();
  await expect(windowInspector(page)).toBeHidden();
  await expect(page.locator('.studio-window-slot__strip')).toHaveCount(0);
  await expect(primary).toBeVisible();
  await expect(secondary).toBeVisible();
  await captureStudioWindow(page, info, 'visual-empty-sides-released');
  await page.setViewportSize({ width: 500, height: 860 });
  await expect(page.locator('.studio-window-slot__strip')).toBeVisible();
  await expect(secondary).toBeVisible();
});
