import type { Request, Route } from '@playwright/test';
import { expect, test } from './fixtures/studio';
import { isPlan } from './fixtures/heldRequest';
import { leftSteps, openLeftSteps, seedLeftSteps, selectStep } from './fixtures/leftSteps';

// Catches a read made without its query's signal: the backend, which knows what a window shows by the reads it keeps
// open, then works for steps the window has left before the one it shows.
test('a window that moves through steps keeps open only the reads of the step it shows', { tag: '@slow' }, async ({ page, studio }) => {
  // The first run after a change to Feedbax's source computes the project's saved results.
  test.setTimeout(300_000);
  const project = await seedLeftSteps(studio, 'left-step-reads');
  const projectPath = `/api/projects/${encodeURIComponent(project)}`;
  const ofStep = (path: string) => path.startsWith(`${projectPath}/`) && !isPlan(projectPath)(path);
  const path = (request: Request) => new URL(request.url()).pathname;

  /** The step shown when each read not yet answered or aborted was asked. */
  const open = new Map<Request, string>();
  const asked = new Map<string, Set<string>>();
  let shown = 'opening';
  page.on('request', (request) => {
    if (!ofStep(path(request))) return;
    open.set(request, shown);
    asked.set(shown, (asked.get(shown) ?? new Set()).add(path(request).slice(projectPath.length)));
  });
  const ended = (request: Request) => { open.delete(request); };
  page.on('requestfinished', ended);
  page.on('requestfailed', ended);

  await openLeftSteps(page, project);
  await expect.poll(() => open.size).toBe(0);

  // From here the Service answers no read of a step, as when it is busy with others.
  const held: Route[] = [];
  let holding = true;
  await page.route((url) => ofStep(url.pathname), async (route) => {
    if (holding) held.push(route);
    else await route.fallback();
  });
  for (const step of leftSteps) {
    shown = step;
    await selectStep(page, step);
    await expect.poll(() => asked.get(step)?.size ?? 0, { message: `${step} is read` }).toBeGreaterThan(0);
  }
  await expect.poll(() => [...new Set(open.values())]).toEqual([shown]);
  // The reads of which several runs share one, and those of an Evaluate's outputs, are among them.
  expect([...asked.get(shown)!]).toEqual(expect.arrayContaining(['/run-details', '/result-keeping/planned-outputs', '/step-trials']));

  holding = false;
  await Promise.all(held.filter((route) => open.has(route.request())).map((route) => route.fallback()));
  await expect.poll(() => open.size).toBe(0);
  await expect(page.locator('[aria-busy="true"]')).toHaveCount(0);
});
