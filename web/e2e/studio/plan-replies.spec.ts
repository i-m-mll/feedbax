import type { Page } from '@playwright/test';
import { expect, test } from './fixtures/studio';
import { mapCard, mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { reveal } from './fixtures/controls';
import { hold, holdPlan } from './fixtures/heldRequest';
import { palette } from './fixtures/studioKeyboard';

test.use({ viewport: { width: 1440, height: 900 } });

const module = 'web.e2e.studio.fixtures.populated';
const inspectorOf = (page: Page) => page.getByRole('complementary', { name: 'Inspector', exact: true });

/** The generated project, whose Evaluate, analyses and Report have saved results and whose Train has never run. */
async function populated(home: string, name: string) {
  const project: string = JSON.parse(await runProjectFixture(module, 'seed', home, name));
  return { project, projectPath: `/api/projects/${project}` };
}

// Catches: every status lost, or an edited step's old status shown as the new revision's, while its results are read;
// and a Run that acts before they are.
test('after an edit, unchanged runs keep their statuses, changed ones have none, and a Run waits', async ({ page, studio }) => {
  test.setTimeout(300_000);
  const { project, projectPath } = await populated(studio.home, 'plan-replies');
  await runProjectFixture(module, 'results', studio.home, 'plan-replies', '5');
  const runs: unknown[] = [];
  await page.route((url) => url.pathname === `${projectPath}/train-runs`, (route) => {
    if (route.request().method() !== 'POST') return route.fallback();
    runs.push(route.request().postDataJSON());
    return route.fulfill({ status: 202, json: { id: 'held', token: 'held', project_id: project, items: [] } });
  });
  await page.goto(`/?project=${encodeURIComponent(project)}`);
  await mapStep(page, 'train-0').click();
  await reveal(page, 'Inspector');
  const done = mapCard(page, 'evaluate-0').locator('[data-status-mark="succeeded"]');
  const unread = mapCard(page, 'train-0').locator('[data-status-unread]');
  await expect(done.first()).toBeVisible();
  await expect(unread).toHaveCount(0);
  const marks = await done.count();
  const batches = inspectorOf(page).getByRole('textbox', { name: 'Batches', exact: true });
  const results = await hold(page, `${projectPath}/train-runs`, (_, sent) => sent.method() === 'GET');
  await batches.fill('5');
  await batches.press('Enter');
  await results.sent;
  await expect(unread.first()).toBeVisible();
  await expect(mapCard(page, 'train-0').locator('[data-status-mark]')).toHaveCount(0);
  await expect(done).toHaveCount(marks);

  await page.keyboard.press('Meta+R');
  await page.evaluate(() => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  expect(runs).toEqual([]);
  results.release();
  await expect.poll(() => runs.length).toBe(1);
  await expect(unread).toHaveCount(0);
  await page.unrouteAll({ behavior: 'ignoreErrors' });
});

// Catches: results that cannot be read taking the map away, stated in several places or nowhere, or leaving Run
// available; and cards that change size when their statuses arrive.
test('a plan whose results fail to read keeps its map, and is one Problem of the project', async ({ page, studio }) => {
  const { project, projectPath } = await populated(studio.home, 'plan-replies-failed');
  let failing = true;
  await page.route((url) => url.pathname === `${projectPath}/train-runs`, (route) =>
    failing ? route.fulfill({ status: 422, json: { detail: 'unread' } }) : route.fallback());
  await page.goto(`/?project=${encodeURIComponent(project)}`);
  const problems = page.getByRole('button', { name: 'Problems 1', exact: true });
  await expect(problems).toBeVisible();
  await mapStep(page, 'train-0').click();
  await expect(page.locator('[data-map-card]')).toHaveCount(5);
  await expect(mapCard(page, 'train-0').locator('[data-status-unread]').first()).toBeVisible();
  await expect(page.locator('[data-map-card] [data-status-mark]')).toHaveCount(0);
  await expect(page.getByRole('button', { name: 'Run', exact: true }).first()).toBeDisabled();
  await expect(page.getByRole('alert')).toHaveCount(0);
  await problems.click();
  const panel = page.getByRole('dialog', { name: 'Problems', exact: true });
  await expect(panel.getByRole('listitem')).toHaveCount(1);
  const sizes = () => page.locator('[data-map-card]').evaluateAll((cards) =>
    cards.map((card) => [(card as HTMLElement).offsetWidth, (card as HTMLElement).offsetHeight]));
  const unreadSizes = await sizes();
  failing = false;
  await panel.getByRole('button', { name: 'Retry', exact: true }).click();
  await expect(mapCard(page, 'train-0').locator('[data-status-unread]')).toHaveCount(0);
  await expect(page.getByRole('button', { name: 'Problems 0', exact: true })).toBeVisible();
  expect(await sizes()).toEqual(unreadSizes);
});

// Catches: a clicked step whose Inspector waits for the plan to show what its author wrote.
test('a clicked step shows its authored fields while the plan is read', async ({ page, studio }) => {
  const { project, projectPath } = await populated(studio.home, 'plan-replies-held');
  const plan = await holdPlan(page, projectPath);
  await page.goto(`/?project=${encodeURIComponent(project)}`);
  await plan.sent;
  const inspector = inspectorOf(page);
  await mapStep(page, 'train-0').click();
  await reveal(page, 'Inspector');
  await expect(inspector.locator('h3')).toHaveText('Train 0');
  await expect(inspector.getByRole('textbox', { name: 'Batches', exact: true })).toBeEditable();
  await mapStep(page, 'evaluate-0').click();
  await expect(inspector.locator('h3')).toHaveText('Evaluate 0');
  await expect(inspector.getByRole('combobox', { name: 'Subject', exact: true })).toBeVisible();
  await expect(inspector.getByRole('textbox', { name: 'Seed', exact: true })).toHaveValue('0');
  plan.release();
  await expect(inspector.locator('[aria-busy="true"]')).toHaveCount(0);
  await expect(inspector.getByRole('textbox', { name: 'Seed', exact: true })).toHaveValue('0');
});

// Catches: a reopened project with no runs until its plan is read, or whose map, step list or marks move as the plan
// arrives, on full or compact cards; a command that acts on a status nobody checked; and a last-seen mark left once its run's status is read or cannot be.
test('a reopened project shows the runs it last had, and acts on none until they are checked', async ({ page, studio }) => {
  const { project, projectPath } = await populated(studio.home, 'plan-replies-reopened');
  await runProjectFixture(module, 'results', studio.home, 'plan-replies-reopened', '5');
  await page.goto(`/?project=${encodeURIComponent(project)}`);
  await mapStep(page, 'evaluate-0').click();
  const seen = page.locator('[data-status-seen]');
  const checked = mapCard(page, 'evaluate-0').locator('[data-status-mark="succeeded"]');
  await expect(checked.first()).toBeVisible();
  await expect.poll(() => page.evaluate((key) => localStorage.getItem(key), `feedbax.studio.last-seen.${project}`)).not.toBeNull();
  const marks = await checked.count();
  const steps = page.getByRole('navigation', { name: 'Steps', exact: true });
  if (!await steps.isVisible()) await palette(page, 'showSteps', 'Show Steps');
  const boxes = () => page.locator(['[data-map-card]', 'nav [role="treeitem"]', ...['[data-map-card]', 'nav'].flatMap((place) =>
    [`${place} [data-status-mark]`, `${place} [data-status-seen]`])].join(', '))
    .evaluateAll((elements) => elements.map((element) => {
      const { x, y, width, height } = element.getBoundingClientRect();
      return [x, y, width, height].map(Math.round);
    }));

  const plan = await holdPlan(page, projectPath);
  await page.reload();
  await plan.sent;
  await expect(mapCard(page, 'evaluate-0').locator('[data-status-seen="succeeded"]')).toHaveCount(marks);
  await expect(page.locator('[data-map-card] [data-status-mark]')).toHaveCount(0);
  const run = page.getByRole('button', { name: 'Run', exact: true }).first();
  await expect(run).toBeDisabled();
  // The cards are drawn once the map is placed.
  await expect(mapCard(page, 'evaluate-0')).toBeVisible();
  const before = await boxes();
  plan.release();
  await expect(checked).toHaveCount(marks);
  await expect(seen).toHaveCount(0);
  expect(await boxes()).toEqual(before);

  await page.setViewportSize({ width: 900, height: 700 });
  const compact = page.locator('[data-map-density="compact"]');
  await expect(compact.first()).toBeVisible();
  const opening = await holdPlan(page, projectPath);
  await page.reload();
  await opening.sent;
  await expect(compact.first()).toBeVisible();
  await expect(compact.locator('[data-status-seen]')).toHaveCount(await compact.count());
  await expect(steps.locator('[data-status-seen]')).toHaveCount(await steps.getByRole('treeitem').count());
  const compactBefore = await boxes();
  opening.release();
  await expect(compact.locator('[data-status-mark]').first()).toBeVisible();
  await expect(seen).toHaveCount(0);
  expect(await boxes()).toEqual(compactBefore);

  await page.route((url) => url.pathname === `${projectPath}/train-runs`, (route) =>
    route.fulfill({ status: 422, json: { detail: 'unread' } }));
  await page.reload();
  await expect(page.getByRole('button', { name: 'Problems 1', exact: true })).toBeVisible();
  await expect(mapCard(page, 'evaluate-0').locator('[data-status-unread]').first()).toBeVisible();
  await expect(seen).toHaveCount(0);
  await expect(run).toBeDisabled();
});

type Address = { variant: string; step_id: string };
type Keyed = { key?: { variant: string; step: string }; to_key?: { variant: string; step: string } };
type Structure = { revision: string; rows: Keyed[]; window_map: Record<string, unknown> & { steps: Address[] }; pending?: Address[] };

/** The part of `whole` that `holds` steps make, as their `plan_step` events carry it. */
function shareOf(whole: Structure, holds: (variant: string, step: string) => boolean): Structure {
  const keyed = (item: Keyed & Partial<Address> & { variant?: string | null; step?: string | null }) => {
    const key = item.to_key ?? item.key ?? (item.step_id !== undefined ? { variant: item.variant!, step: item.step_id }
      : item.variant != null && item.step != null ? { variant: item.variant, step: item.step } : undefined);
    return !!key && holds(key.variant, key.step);
  };
  const map = Object.fromEntries(Object.entries(whole.window_map).map(([name, value]) =>
    [name, Array.isArray(value) ? name === 'variants' || name === 'regroup_refused' ? [] : value.filter(keyed) : value]));
  return { revision: whole.revision, rows: whole.rows.filter(keyed), window_map: map as Structure['window_map'] };
}

/**
 * Answers the project's structure as a Service whose compile is held after `first` would: that step's share, with the
 * others pending. `release` sends each other step's event as the Service would on the event connection.
 */
async function holdCompileAfter(page: Page, project: string, projectPath: string, first: string) {
  let events: unknown[] = [];
  await page.route((url) => url.pathname === `${projectPath}/plan-structure`, async (route) => {
    const whole = await (await route.fetch()).json() as Structure;
    const compiled = (variant: string, step: string) => step === first;
    const pending = whole.window_map.steps.filter(({ step_id }) => step_id !== first);
    const reply = shareOf(whole, compiled);
    reply.window_map.variants = whole.window_map.variants as never;
    events = pending.map((step) => ({ project_id: project, step: { variant: step.variant, step_id: step.step_id },
      structure: shareOf(whole, (variant, id) => variant === step.variant && id === step.step_id) }));
    await route.fulfill({ json: { ...reply, pending: pending.map(({ variant, step_id }) => ({ variant, step_id })) } });
  });
  return {
    release: () => page.evaluate((sent) => {
      const channel = new BroadcastChannel('feedbax-studio-jobs');
      for (const compiled of sent) channel.postMessage({ type: 'plan-step', compiled });
      channel.close();
    }, events),
  };
}

// Catches: a step drawn only once every step has compiled; a compiled step's Inspector waiting for the others; other
// steps losing what they showed; and cards that move as the other steps arrive.
test('a step compiled first is drawn and inspected while the others keep what they showed', async ({ page, studio }) => {
  const { project, projectPath } = await populated(studio.home, 'plan-steps');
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

  const results = await hold(page, `${projectPath}/train-runs`, (_, request) => request.method() === 'GET');
  const compile = await holdCompileAfter(page, project, projectPath, 'train-0');
  await page.reload();
  await results.sent;
  await expect(mapCard(page, 'evaluate-0').locator('[data-status-seen="succeeded"]')).toHaveCount(marks);
  await expect(mapCard(page, 'evaluate-0')).toHaveAttribute('aria-busy', 'true');
  await expect(mapCard(page, 'train-0')).not.toHaveAttribute('aria-busy', 'true');
  await mapStep(page, 'train-0').click();
  await reveal(page, 'Inspector');
  const inspector = inspectorOf(page);
  await expect(inspector.locator('h3')).toHaveText('Train 0');
  await expect(inspector.getByRole('textbox', { name: 'Batches', exact: true })).toBeEditable();
  await expect(inspector.locator('[aria-busy="true"]')).toHaveCount(0);
  const before = await boxes();

  await compile.release();
  await expect(page.locator('[data-map-card][aria-busy="true"]')).toHaveCount(0);
  expect(await boxes()).toEqual(before);
  results.release();
  await expect(checked).toHaveCount(marks);
  expect(await boxes()).toEqual(before);
});
