import { rm, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { expect, test } from './fixtures/studio';
import { mapCard, mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { reveal } from './fixtures/controls';
import { hold } from './fixtures/heldRequest';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { palette, windowInspector } from './fixtures/page';

test.use({ studioBackend: 'held' });

const module = 'web.e2e.studio.fixtures.populated';

declare global {
  interface Window {
    /** What the window's job channel has carried, for the test that orders a reply after its events. */
    seenOnChannel?: { ready: boolean; steps: string[] };
  }
}

// Catches: a step drawn only once every step has compiled; a compiled step's Inspector waiting for the others; other
// steps losing what they showed, or Run acting before they compile; a compiled step's status waiting for the others; and
// cards that move as the other steps arrive.
test('a step compiled first is drawn and inspected while the others keep what they showed', { tag: '@slow' }, async ({ page, studio }) => {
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
  await expect(mapCard(page, 'train-0').locator('[data-status-mark]').first()).toBeVisible();
  await expect(mapCard(page, 'train-0').locator('[data-status-seen]')).toHaveCount(0);
  // A Run made while other steps are still to compile waits for their statuses, and is performed once they are checked.
  const submitted: string[] = [];
  page.on('request', (sent) => {
    if (sent.method() === 'POST' && new URL(sent.url()).pathname === `/api/projects/${project}/train-runs`) submitted.push(sent.url());
  });
  const run = page.getByRole('button', { name: studioName('run'), exact: true }).first();
  await expect(run).toBeEnabled();
  await run.click();
  await mapStep(page, 'train-0').click();
  await reveal(page, 'inspector');
  const inspector = windowInspector(page);
  await expect(inspector.locator('h3')).toHaveText('Train 0');
  await expect(inspector.getByRole('textbox', { name: studioName('batches'), exact: true })).toBeEditable();
  await expect(inspector.locator('[aria-busy="true"]')).toHaveCount(0);
  const before = await boxes();

  expect(submitted).toEqual([]);

  await rm(gate);
  await expect(page.locator('[data-map-card][aria-busy="true"]')).toHaveCount(0);
  await expect(checked).toHaveCount(marks);
  expect(await boxes()).toEqual(before);
  await expect.poll(() => submitted.length).toBe(1);
  await page.evaluate(() => new Promise(requestAnimationFrame));
  expect(submitted).toHaveLength(1);
});

// Catches: a gesture on a compiled step held until every step of the plan has compiled.
test('New Step on a compiled step opens at once while another step is still to compile', async ({ page, studio }) => {
  const project: string = JSON.parse(await runProjectFixture(
    'web.e2e.studio.fixtures.canonical_evaluate', 'seed-step-rename', studio.home, 'plan-steps-gesture',
  ));
  // The backend compiles Train and then no other step until the gate is removed.
  const gate = join(studio.home, 'compile-gate');
  await writeFile(gate, 'train');
  try {
    await page.goto(`/?project=${encodeURIComponent(project)}`);
    await expect(mapCard(page, 'baseline')).toHaveAttribute('aria-busy', 'true');
    await expect(mapCard(page, 'train')).not.toHaveAttribute('aria-busy', 'true');
    await mapStep(page, 'train').click();
    await palette(page, 'newStep');
    await expect(page.getByRole('menu').locator('[data-step-insert]:not([data-disabled])').first()).toBeVisible();
    await expect(mapCard(page, 'baseline')).toHaveAttribute('aria-busy', 'true');
  } finally {
    await rm(gate, { force: true });
  }
});

// Catches: a step whose event arrives before an older reply that lists it as pending, left pending until something
// reads the plan again.
test('a step whose event arrives before an older reply is drawn when the reply arrives', { tag: '@slow' }, async ({ page, studio }) => {
  test.setTimeout(300_000);
  const project: string = JSON.parse(await runProjectFixture(module, 'seed', studio.home, 'plan-steps-race'));
  const projectPath = `/api/projects/${project}`;
  const gate = join(studio.home, 'compile-gate');
  await writeFile(gate, 'train-0');
  // What the window's job channel carries: whether the event connection is ready, and each compiled step.
  await page.addInitScript(() => {
    const seen = { ready: false, steps: [] as string[] };
    window.seenOnChannel = seen;
    new BroadcastChannel('feedbax-studio-jobs').onmessage = ({ data }) => {
      if (data.type === 'state' && data.state === 'connected') seen.ready = true;
      if (data.type === 'plan-step') seen.steps.push(data.compiled.step.step_id);
    };
  });
  const seen = () => page.evaluate(() => window.seenOnChannel!);
  const results = await hold(page, `${projectPath}/train-runs`, (_, request) => request.method() === 'GET');
  let reads = 0;
  let pending: string[] = [];
  let release!: () => void;
  const released = new Promise<void>((resolve) => { release = resolve; });
  let built!: () => void;
  const replied = new Promise<void>((resolve) => { built = resolve; });
  await page.route((url) => url.pathname === `${projectPath}/plan-structure`, async (route) => {
    reads += 1;
    if (reads > 1) return route.fallback();
    // The reply is built once the event connection is open, so every step published after it arrives as an event.
    await expect.poll(async () => (await seen()).ready).toBe(true);
    const response = await route.fetch();
    const reply = await response.json() as { pending?: { step_id: string }[] };
    pending = (reply.pending ?? []).map(({ step_id }) => step_id);
    built();
    await released;
    await route.fulfill({ response, json: reply });
  });
  await page.goto(`/?project=${encodeURIComponent(project)}`);
  await replied;
  expect(pending).toContain('evaluate-0');
  await rm(gate);
  await expect.poll(async () => (await seen()).steps).toEqual(expect.arrayContaining(pending));
  release();
  await expect(mapCard(page, 'evaluate-0')).toBeVisible();
  await expect(page.locator('[data-map-card][aria-busy="true"]')).toHaveCount(0);
  await expect(mapCard(page, 'evaluate-0').locator('[data-status-unread]').first()).toBeVisible();
  expect(reads).toBe(1);
  results.release();
});
