import { expect, test, jobTimeout } from './fixtures/studio';
import type { StudioJobSubmission, StudioProjectSnapshot, StudioSavedTrainRuns } from '../../src/generated/studioContracts';
import { captureStudioWindow, fixture, mapStep, seedManagedProject } from './fixtures/canonicalTrain';
import { mapLegibleZoom } from '../../src/components/pipeline/pipelineMapPlacement';
import { pipelineMapCanvasSeeds } from './fixtures/seeds/pipelineMapCanvas';
import { scanStudio } from './fixtures/studioAccessibility';
import { submittedFor } from './fixtures/stored';

test.use({ viewport: { width: 1440, height: 900 } });

test('navigates and resizes the saved pipeline canvas without changing zoom', { tag: '@round' }, async ({ page, request }, info) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await pipelineMapCanvasSeeds());
  const region = page.locator('[data-studio-focus-region="map"]:visible');
  const canvas = page.locator('[data-map-canvas]');
  const edge = canvas.locator('[data-map-edge]');
  await page.goto(`/?project=${snapshot.project_id}`);
  await expect(edge).toHaveCount(1);

  const planResponse = await request.get(`${projectPath}/train-runs`, {
    params: { revision: snapshot.revision, window_map: 'true' },
  });
  expect(planResponse.ok(), await planResponse.text()).toBe(true);
  const { window_map: plan } = await planResponse.json() as StudioSavedTrainRuns;
  const edges = plan?.edges.filter(({ from_key, to_key }) => from_key.step === 'train' && to_key.step === 'successor');
  expect(edges).toHaveLength(2);
  const runs = plan!.rows.filter(({ key }) => key.step === 'train');
  const included = runs.find(({ key }) => edges!.some(({ from_key }) => from_key.row === key.row))!;
  const excluded = runs.find(({ key }) => !edges!.some(({ from_key }) => from_key.row === key.row))!;

  const viewport = canvas.locator('.react-flow__viewport');
  const camera = () => viewport.evaluate((node) => {
    const matrix = new DOMMatrixReadOnly(getComputedStyle(node).transform);
    return { zoom: matrix.a, x: matrix.e, y: matrix.f };
  });
  const card = (name: string) => canvas.locator(`[data-map-step="${name}"]`);
  const source = card('train');
  const child = card('successor');
  const mark = (row: typeof included) => source.getByRole('button', {
    name: new RegExp(`^Select ${row.coordinates.seed.label} · `),
  });

  await page.keyboard.press('Control+Meta+1');
  await expect(region).toBeFocused();
  await page.keyboard.press('Shift+F6');
  await page.keyboard.press('F6');
  await expect(region).toBeFocused();
  const toolbar = page.getByRole('toolbar', { name: 'Pipeline Map', exact: true });
  await page.keyboard.press('Tab');
  await expect(toolbar.getByRole('button', { name: 'Fit View', exact: true })).toBeFocused();
  await page.keyboard.press('Tab');
  await page.keyboard.press('Tab');
  await page.keyboard.press('Tab');
  await expect(mapStep(page, 'train')).toBeFocused();
  await page.keyboard.press('ArrowRight');
  await expect(mapStep(page, 'successor')).toBeFocused();
  await page.keyboard.press('ArrowLeft');
  await page.keyboard.press('Space');
  await expect(mapStep(page, 'train')).toHaveAttribute('aria-pressed', 'true');
  await expect(card('unrelated')).toHaveAttribute('data-map-dimmed', 'true');
  await expect(child).toContainText('2 of 3');

  for (let index = 0; index < 16 && !await mark(included).evaluate((node) => node === document.activeElement); index += 1) {
    await page.keyboard.press('Tab');
  }
  await expect(mark(included)).toBeFocused();
  await expect(mark(included)).toBeInViewport();
  await expect(mark(included)).not.toHaveCSS('box-shadow', 'none');
  await expect(mark(included)).toHaveAccessibleName(/ · Not run$/);
  await expect(page.getByRole('tooltip')).toHaveText(/ · Not run$/);
  await page.keyboard.press('Enter');
  await expect(mark(included)).toHaveAttribute('aria-pressed', 'true');
  await expect(child.locator('[data-map-focus="downstream"]')).toHaveCount(1);
  await expect(child).toHaveAttribute('data-map-related', '1');
  await expect(edge).toHaveAttribute('data-map-emphasis', 'strong');
  await scanStudio(page, info, 'train-map-sweep');
  await mark(excluded).press('Enter');
  await expect(child.locator('[data-map-focus]')).toHaveCount(0);
  await expect(edge).toHaveAttribute('data-map-emphasis', 'light');
  await mark(excluded).press('Escape');
  await expect(mark(excluded)).toHaveAttribute('aria-pressed', 'true');
  // Catches: choosing empty space keeps the selection, so nothing on the map can be deselected by pointer.
  await canvas.locator('.react-flow__pane').click({ position: { x: 8, y: 8 } });
  await expect(mark(excluded)).not.toHaveAttribute('aria-pressed', 'true');
  await expect(card('unrelated')).not.toHaveAttribute('data-map-dimmed', 'true');

  const fitMap = () => toolbar.getByRole('button', { name: 'Fit View', exact: true }).click();
  const paneControl = canvas.locator('.react-flow__pane');
  const motion = [];
  for (const reducedMotion of ['no-preference', 'reduce'] as const) {
    await page.emulateMedia({ reducedMotion });
    await fitMap();
    const before = await camera();
    const bounds = (await paneControl.boundingBox())!;
    const samples = viewport.evaluate((node) => new Promise<{ frames: number[]; point: { x: number; y: number } }>((resolve) => {
      node.ownerDocument.addEventListener('dblclick', (event) => {
        const pane = (event.target as HTMLElement).getBoundingClientRect();
        const point = { x: event.clientX - pane.left, y: event.clientY - pane.top };
        const start = performance.now();
        const frames: number[] = [];
        const sample = () => {
          frames.push(new DOMMatrixReadOnly(getComputedStyle(node).transform).a);
          if (performance.now() - start < 350) requestAnimationFrame(sample);
          else resolve({ frames, point });
        };
        sample();
      }, { capture: true, once: true });
    }));
    // The pane can have a fractional size, while the browser delivers the pointer at whole pixels.
    await paneControl.dblclick({ position: { x: bounds.width - 80, y: bounds.height - 40 } });
    const { frames, point } = await samples;
    const after = await camera();
    expect(after.zoom).toBeCloseTo(before.zoom * 2);
    expect((point.x - after.x) / after.zoom).toBeCloseTo((point.x - before.x) / before.zoom);
    expect((point.y - after.y) / after.zoom).toBeCloseTo((point.y - before.y) / before.zoom);
    const intermediate = frames.filter((zoom) => zoom > before.zoom + 0.001 && zoom < after.zoom - 0.001);
    if (reducedMotion === 'reduce') expect(intermediate).toEqual([]);
    else expect(intermediate.length).toBeGreaterThan(0);
    motion.push({ reducedMotion, before, after, frames });
  }
  await page.emulateMedia({ reducedMotion: 'no-preference' });
  await fitMap();
  await info.attach('pipeline-zoom-motion', { body: JSON.stringify(motion), contentType: 'application/json' });
  await mark(excluded).click();
  await expect(mark(excluded)).toHaveAttribute('aria-pressed', 'true');

  const initial = await camera();
  await toolbar.getByRole('button', { name: 'Zoom In', exact: true }).click();
  await expect.poll(async () => (await camera()).zoom).toBeGreaterThan(initial.zoom);
  const zoomed = await camera();
  const pane = await canvas.locator('.react-flow__pane').boundingBox();
  expect(pane).not.toBeNull();
  await page.mouse.move(pane!.x + pane!.width - 20, pane!.y + pane!.height - 20);
  await page.mouse.down();
  await page.mouse.move(pane!.x + pane!.width - 80, pane!.y + pane!.height - 70, { steps: 4 });
  await page.mouse.up();
  await expect.poll(async () => (await camera()).x).not.toBe(zoomed.x);
  expect((await camera()).zoom).toBe(zoomed.zoom);
  // Catches: a pan ends in a click on empty space and drops the selection.
  await expect(mark(excluded)).toHaveAttribute('aria-pressed', 'true');

  await page.keyboard.press('Control+Meta+2');
  const separator = page.getByRole('separator', { name: 'Panel Height' });
  const originalHeight = await separator.getAttribute('aria-valuenow');
  await separator.press('ArrowDown');
  await expect(separator).not.toHaveAttribute('aria-valuenow', originalHeight!);
  await expect.poll(async () => (await camera()).zoom).toBe(zoomed.zoom);
  await page.keyboard.press('Control+Meta+3');
  await expect(canvas).toBeHidden();
  await expect(region.getByRole('button', { name: 'Select Train Train', exact: true })).toBeVisible();
  await page.keyboard.press('Control+Meta+2');
  await page.setViewportSize({ width: 540, height: 850 });
  await expect(child).toHaveAttribute('data-map-density', 'compact');
  await expect(source).toHaveAttribute('data-map-density', 'full');
  await expect(mark(excluded)).toHaveAttribute('aria-pressed', 'true');
  expect((await camera()).zoom).toBe(zoomed.zoom);

  await page.keyboard.press('Meta+K');
  const palette = page.getByRole('dialog', { name: 'Command Palette' });
  await palette.getByRole('combobox').fill('Fit View');
  await expect(palette.getByRole('option', { name: 'Fit View', exact: true })).toHaveAttribute('data-command-id', 'fitView');
  await page.keyboard.press('Enter');
  await expect.poll(async () => (await camera()).zoom).toBeLessThan(zoomed.zoom);

  const reopened = await request.get(projectPath);
  expect(reopened.ok(), await reopened.text()).toBe(true);
  const persisted = await reopened.json() as StudioProjectSnapshot;
  expect(persisted.revision).toBe(snapshot.revision);
  expect(persisted.presentation_revision).toBe(snapshot.presentation_revision);

  await page.setViewportSize({ width: 1440, height: 900 });
  const submitted = await request.post(`${projectPath}/train-runs`, {
    data: { revision: snapshot.revision, run_keys: [included.key], token: crypto.randomUUID() },
  });
  expect(submitted.status(), await submitted.text()).toBe(202);
  expect(submittedFor((await submitted.json() as StudioJobSubmission).items, included.key.step)).toMatchObject([{ disposition: 'admitted' }]);
  await mapStep(page, 'train').press('Enter');
  await expect(mark(included)).toHaveAccessibleName(/ · Done$/, { timeout: jobTimeout });
  await expect(mark(excluded)).toHaveAccessibleName(/ · Not run$/);
  const done = mark(included).locator('[data-status-mark="succeeded"] svg');
  const idle = mark(excluded).locator('[data-status-mark="not_run"] svg');
  await expect(done).toBeVisible();
  await expect(idle).toBeVisible();
  const donePath = done.locator('path');
  const idlePath = idle.locator('path');
  await expect(donePath).toHaveCSS('stroke', 'rgb(255, 255, 255)');
  await expect(idlePath).toHaveCSS('stroke', 'rgb(255, 255, 255)');
  expect(await donePath.getAttribute('d')).not.toBe(await idlePath.getAttribute('d'));
  await expect(child.getByRole('button', { name: / · Not run$/ })).toHaveCount(2);
  await expect(page.getByRole('log', { name: 'Status' }).getByText(`Train · Train · ${included.label}: Done`, { exact: true })).toHaveCount(1);
  const vision = await page.context().newCDPSession(page);
  try {
    await vision.send('Emulation.setEmulatedVisionDeficiency', { type: 'achromatopsia' });
    await captureStudioWindow(page, info, 'mixed-authored-status-glyphs');
  } finally {
    await vision.send('Emulation.setEmulatedVisionDeficiency', { type: 'none' });
    await vision.detach();
  }
});

// Catches: a window narrowed after the map was fitted that leaves a map cut off where it would fit, shrinks it past the
// scale its names are legible at, or leaves its first step out of view.
test('a narrowed window fits the map again, down to the scale its names stay legible at', async ({ page, request }) => {
  const { snapshot } = await seedManagedProject(request, await fixture('managed-files'));
  const canvas = page.locator('[data-map-canvas]');
  await page.goto(`/?project=${snapshot.project_id}`);
  await expect(canvas.locator('[data-map-edge]')).toHaveCount(1);
  await page.setViewportSize({ width: 700, height: 800 });
  await expect.poll(() => canvas.evaluate((node, legible) => {
    const region = node.getBoundingClientRect();
    const zoom = new DOMMatrix(getComputedStyle(node.querySelector('.react-flow__viewport')!).transform).a;
    const boxes = [...node.querySelectorAll('[data-map-card]')].map((card) => card.getBoundingClientRect());
    if (boxes.every((box) => box.left >= region.left && box.right <= region.right && box.top >= region.top && box.bottom <= region.bottom)) {
      return 'every card in view';
    }
    const first = boxes.reduce((a, b) => a.left <= b.left ? a : b);
    return Math.abs(zoom - legible) < 0.001 && first.left >= region.left && first.top >= region.top
      ? 'legible, from its first card' : `cut off at scale ${zoom}`;
  }, mapLegibleZoom)).toMatch(/^(every card in view|legible, from its first card)$/);
});
