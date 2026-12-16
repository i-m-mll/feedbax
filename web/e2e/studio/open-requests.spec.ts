import { expect, test } from './fixtures/studio';
import type { Page, Request } from '@playwright/test';
import { runProjectFixture } from './fixtures/canonicalTrain';

const module = 'web.e2e.studio.fixtures.populated';
/** How long the page sends nothing, with every reply in, before its opening is over. */
const quiet = 1_000;

/**
 * What the page at `project` sends the Service as it opens, each distinct method and path within the project once. A
 * read repeated, with its query or another, is not counted again: whether the page reads again after its event
 * connection opens, or after a check it hears during its first read, depends on timing, not size.
 */
async function openingRequests(page: Page, project: string) {
  const sent = new Set<string>();
  const waiting = new Set<Request>();
  let planned = false;
  let last = performance.now();
  const start = (request: Request) => {
    const { pathname } = new URL(request.url());
    // The event streams stay open for as long as the window does.
    if (!pathname.startsWith('/api/') || pathname === '/api/events') return;
    sent.add(`${request.method()} ${pathname.replace(project, ':project')}`);
    waiting.add(request);
    last = performance.now();
  };
  const end = (request: Request) => {
    if (!waiting.delete(request)) return;
    planned ||= new URL(request.url()).pathname.endsWith('/train-runs');
    last = performance.now();
  };
  page.on('request', start);
  page.on('requestfinished', end);
  page.on('requestfailed', end);
  await page.goto(`/?project=${encodeURIComponent(project)}`);
  await expect.poll(() => planned && !waiting.size && performance.now() - last > quiet, { timeout: 50_000 }).toBe(true);
  page.off('request', start);
  page.off('requestfinished', end);
  page.off('requestfailed', end);
  return [...sent].sort();
}

const sizes = [5, 40];
const projects = new Map<number, string>();

test.beforeAll(async ({ studio }) => {
  // The first run after a change to Feedbax's source computes the projects' saved results.
  test.setTimeout(300_000);
  for (const steps of sizes) {
    const name = `populated-${steps}`;
    projects.set(steps, JSON.parse(await runProjectFixture(module, 'seed', studio.home, name, `${steps}`)));
    await runProjectFixture(module, 'results', studio.home, name, `${steps}`);
  }
});

// Catches a window whose first click waits behind a read for each of the project's steps or results.
test('opening a project sends the same requests whatever its size', { tag: '@slow' }, async ({ page }) => {
  // A cold backend is still compiling when the first window draws, which adds a demand for the selected step and a
  // second read of the structure; each project is opened once before it is measured, so both are measured warm.
  for (const steps of sizes) await openingRequests(page, projects.get(steps)!);
  const opened: string[][] = [];
  for (const steps of sizes) {
    opened.push(await openingRequests(page, projects.get(steps)!));
    await expect(page.locator('[data-map-card]')).toHaveCount(steps);
  }
  const [small, large] = opened;
  expect(large).toEqual(small);
});

// Catches a window that reads the project's job event history as it opens, whose cost grows with every run made.
test('opening a project reads no job event history, whatever its history', { tag: '@slow' }, async ({ page }) => {
  for (const steps of sizes) {
    const opened = await openingRequests(page, projects.get(steps)!);
    expect(opened.filter((request) => /\/events(\/|$)|\/api\/jobs\/[^/]+\/events/.test(request))).toEqual([]);
  }
});
