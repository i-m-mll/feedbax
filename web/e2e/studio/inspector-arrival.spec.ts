import type { APIRequestContext, Page } from '@playwright/test';
import { expect, test } from './fixtures/studio';
import { fixture, mapStep, runProjectFixture, seedManagedProject } from './fixtures/canonicalTrain';
import { isPlan } from './fixtures/heldRequest';
import { pick, reveal } from './fixtures/controls';
import { pythonSeeds } from './fixtures/seeds/registry';
import { testProjectName } from './fixtures/studioKeyboard';
import type { StudioProjectDocument, StudioSavedTrainRuns } from '../../src/generated/studioContracts';

test.use({ viewport: { width: 1440, height: 1600 } });

/** Holds every request whose path `matches`, listed in the order sent, until its release. */
async function holdReplies(page: Page, matches: (path: string) => boolean) {
  const held: { path: string; release: () => Promise<void> }[] = [];
  await page.route((url) => matches(url.pathname), async (route) => {
    let open!: () => void;
    const opened = new Promise<void>((resolve) => { open = resolve; });
    const path = new URL(route.request().url()).pathname;
    const answered = new Promise<void>((resolve) => {
      held.push({ path, release: () => { open(); return answered; } });
      void opened.then(() => route.continue()).then(() => route.request().response())
        .then((response) => response?.finished()).catch(() => undefined).then(() => resolve());
    });
    await answered;
  });
  return held;
}

/**
 * Records, in every frame, where the Inspector draws each element that is not the place of a part still loading, and
 * lists those drawn in a later place than before, and whether a frame drew nothing. An element is what a reader sees:
 * one that draws text, or a control.
 */
async function watchInspector(page: Page) {
  const watch = await page.evaluateHandle(() => {
    const seen = new Map<Element, number>();
    const result: { moved: string[]; blank: boolean; stop?: boolean } = { moved: [], blank: false };
    const frame = () => {
      if (result.stop) return;
      const drawn = [...document.querySelectorAll('.studio-window-side--inspector :is(h3, button, input, label, span, a)')]
        .filter((element) => element.checkVisibility() && !element.closest('[aria-busy="true"]')
          && element.getBoundingClientRect().height > 0);
      if (!drawn.length) result.blank = true;
      for (const element of drawn) {
        const { top } = element.getBoundingClientRect();
        const before = seen.get(element);
        if (before !== undefined && Math.abs(top - before) > 1) {
          result.moved.push(`${element.textContent || element.getAttribute('aria-label') || element.tagName}: ${before} to ${top}`);
        }
        seen.set(element, top);
      }
      requestAnimationFrame(frame);
    };
    frame();
    return result;
  });
  /** Ends the watch, giving what it found. */
  return () => watch.evaluate((result) => {
    result.stop = true;
    return { moved: result.moved, blank: result.blank };
  });
}

async function fromExample(request: APIRequestContext, example: string) {
  const created = await request.post('/api/projects', { data: { name: testProjectName(), example } });
  expect(created.status(), await created.text()).toBe(201);
  return (await created.json() as StudioProjectDocument).snapshot.project_id;
}

/** Chooses one of the Evaluate's conditions, so that its Trials field lists them. */
async function chooseCondition(page: Page, project: string) {
  const trials = page.getByRole('region', { name: 'Trials', exact: true });
  await pick(trials.getByRole('combobox'), 'Selected Conditions');
  const saving = page.waitForResponse((response) => response.request().method() === 'PATCH'
    && new URL(response.url()).pathname === `/api/projects/${project}`);
  await trials.getByRole('checkbox').first().check();
  expect((await saving).ok()).toBe(true);
  await expect(page.getByText('Edited', { exact: true })).toBeHidden();
}

interface Case {
  readonly name: string;
  readonly steps: readonly string[];
  readonly make: (request: APIRequestContext, home: string) => Promise<string>;
  readonly prepare?: typeof chooseCondition;
}

const cases: readonly Case[] = [
  { name: 'Train, Evaluate and Analyze', steps: ['train', 'kick-check', 'kick-analysis'],
    make: (request) => fromExample(request, 'point-mass-set-campaign') },
  { name: 'Synthesize', steps: ['synthesize-controller'], make: (request) => fromExample(request, 'point-mass-reaching') },
  { name: 'Report', steps: ['report'], make: async (_request, home) => JSON.parse(await runProjectFixture(
    'web.e2e.studio.fixtures.managed_report', 'seed_labels', home, 'inspector-arrival')) as string },
  { name: 'an Evaluate that samples its trials', steps: ['probe'],
    make: async (request) => (await seedManagedProject(request,
      await pythonSeeds('web.e2e.studio.fixtures.evaluate_authoring', 'own-sweep-files'))).snapshot.project_id },
  { name: 'an Evaluate of selected conditions', steps: ['kick-check'], prepare: chooseCondition,
    make: (request) => fromExample(request, 'point-mass-set-campaign') },
];

// Catches: an Inspector that draws a step's later fields, then moves them when an earlier part's read arrives; one
// that is blank while a read is pending; and a step kind whose fields arrive outside that order.
for (const { name, steps, make, prepare } of cases) {
  test(`what the Inspector draws of a step stays in place as its data arrives: ${name}`, async ({ page, request, studio }) => {
    const project = await make(request, studio.home);
    const projectPath = `/api/projects/${project}`;
    const inspector = page.getByRole('complementary', { name: 'Inspector', exact: true });
    const loading = inspector.locator('[aria-busy="true"]');

    for (const step of steps) {
      await page.goto(`/?project=${encodeURIComponent(project)}`);
      await mapStep(page, step).click();
      await page.getByRole('tab', { name: 'Runs', exact: true }).click();
      await reveal(page, 'Inspector');
      await expect(loading).toHaveCount(0);
      await prepare?.(page, project);

      // The reloaded page has read nothing: the plan, the catalog and the step's own reads are all still to come.
      const held = await holdReplies(page, (path) => path === '/api/projects/authoring/catalog'
        || isPlan(projectPath)(path) || path === `${projectPath}/step-trials`
        || path.startsWith(`${projectPath}/authoring/`));
      await page.reload();
      await expect(mapStep(page, step)).toHaveAttribute('aria-current', 'step');
      await expect(inspector.locator('h3')).toBeVisible();
      const watched = await watchInspector(page);
      await expect.poll(() => held.length).toBeGreaterThan(0);
      // Each reply is let go on its own, once any loading block its absence leaves is drawn.
      await expect(async () => {
        while (held.length) {
          await page.waitForFunction(() => !document.querySelector('.studio-window-side--inspector [aria-busy="true"]:empty'));
          await held.shift()!.release();
        }
        await expect(loading).toHaveCount(0, { timeout: 500 });
        expect(held).toEqual([]);
      }).toPass();
      expect.soft(await watched(), step).toEqual({ moved: [], blank: false });
      await page.unrouteAll({ behavior: 'ignoreErrors' });
    }
  });
}

const reason = 'Loss became NaN at update 3.';

/** Answers every full plan reply with the Train's runs failed for `reason`, once `release` is called after `hold`. */
async function failTrainRuns(page: Page, projectPath: string) {
  let open = Promise.resolve();
  let release = () => {};
  let sent = 0;
  await page.route((url) => url.pathname === `${projectPath}/train-runs`, async (route) => {
    if (route.request().method() !== 'GET') return route.fallback();
    const released = open;
    sent += 1;
    const plan = await (await route.fetch()).json() as StudioSavedTrainRuns;
    const failed = { status: 'failed' as const, reason };
    plan.rows = plan.rows.map((row) => ({ ...row, ...failed }));
    for (const row of plan.window_map?.rows ?? []) if (row.key.step === 'train') Object.assign(row, failed);
    await released;
    await route.fulfill({ json: plan });
  });
  return {
    hold() {
      sent = 0;
      open = new Promise<void>((resolve) => { release = resolve; });
    },
    release: () => release(),
    sent: () => sent,
  };
}

/** Opens the project with the Train's one run chosen in the Runs table, and its failure read. */
async function chooseFailedRun(page: Page, request: APIRequestContext) {
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('ordinary-files', '2'));
  const replies = await failTrainRuns(page, projectPath);
  const inspector = page.getByRole('complementary', { name: 'Inspector', exact: true });
  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'train').click();
  await page.getByRole('tab', { name: 'Runs', exact: true }).click();
  await reveal(page, 'Inspector');
  await page.getByRole('table', { name: 'Runs', exact: true }).getByRole('row').filter({ hasText: 'Failed' })
    .getByRole('button').first().click();
  await expect(inspector.getByText(reason)).toBeVisible();
  await expect(inspector.locator('[aria-busy="true"]')).toHaveCount(0);
  return { inspector, replies, batches: inspector.getByRole('textbox', { name: 'Batches', exact: true }) };
}

// Catches: a chosen run's fields drawn before its reasons, which push them down when they are read.
test('a chosen run\'s fields wait for its reasons, and nothing drawn moves', async ({ page, request }) => {
  const { inspector, replies, batches } = await chooseFailedRun(page, request);
  replies.hold();
  await page.reload();
  await expect(inspector.locator('[data-status-unread]').first()).toBeVisible();
  await expect.poll(replies.sent).toBeGreaterThan(0);
  const watched = await watchInspector(page);
  await expect(inspector.locator('h3')).toBeVisible();
  await expect(inspector.locator('[data-region-loading]:not(:empty)').first()).toBeVisible();
  await expect(batches).toBeHidden();
  replies.release();
  await expect(inspector.getByText(reason)).toBeVisible();
  await expect(batches).toBeVisible();
  expect(await watched()).toEqual({ moved: [], blank: false });
  await page.unrouteAll({ behavior: 'ignoreErrors' });
});

// Catches: an edit of a chosen run that hides, moves or remounts the field being edited while its new status is read,
// or that leaves the reason of the revision before it on screen.
test('a field of a chosen run stays in place with its draft while an edit\'s results are read', async ({ page, request }) => {
  const { inspector, replies, batches } = await chooseFailedRun(page, request);
  replies.hold();
  await batches.focus();
  const watched = await watchInspector(page);
  await batches.fill('5');
  await batches.press('Enter');
  await expect(inspector.locator('[data-status-unread]').first()).toBeVisible();
  await expect.poll(replies.sent).toBeGreaterThan(0);
  await batches.fill('7');
  await expect(inspector.getByText(reason)).toHaveCount(0);
  await expect(inspector.locator('[aria-busy="true"]:not([data-status-unread]) > div > div')).toBeVisible();
  await expect(batches).toBeFocused();
  await expect(batches).toHaveValue('7');
  expect(await watched()).toEqual({ moved: [], blank: false });
  replies.release();
  await expect(inspector.getByText(reason)).toBeVisible();
  await expect(batches).toBeFocused();
  await expect(batches).toHaveValue('7');
  await page.unrouteAll({ behavior: 'ignoreErrors' });
});
