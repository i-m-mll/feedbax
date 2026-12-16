import { expect, test } from './fixtures/studio';
import { mapCard, mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { reveal } from './fixtures/controls';
import { palette, windowInspector } from './fixtures/page';
import { holdSource } from './fixtures/stepConditions';
import { studioName } from '../../src/components/activity/studioVocabulary';

// Every Train fails at once on this backend, so a Run starts no training.
test.use({ studioBackend: 'conditions' });

const module = 'web.e2e.studio.fixtures.populated';

/** The generated project, whose Evaluate, analyses and Report have saved results and whose Train has never run. */
async function populated(home: string, name: string) {
  const project: string = JSON.parse(await runProjectFixture(module, 'seed', home, name));
  return { project, projectPath: `/api/projects/${project}` };
}

// Catches: every status lost, or an edited step's old status shown as the new revision's, while its results are read;
// and a Run that acts before they are.
test('after an edit, unchanged runs keep their statuses, changed ones have none, and a Run waits', { tag: '@jobs' }, async ({ page, studio }) => {
  test.setTimeout(300_000);
  const { project, projectPath } = await populated(studio.home, 'plan-replies');
  await runProjectFixture(module, 'results', studio.home, 'plan-replies', '5');
  const runs: unknown[] = [];
  page.on('request', (sent) => {
    if (sent.method() === 'POST' && new URL(sent.url()).pathname === `${projectPath}/train-runs`) runs.push(sent.postDataJSON());
  });
  await page.goto(`/?project=${encodeURIComponent(project)}`);
  await mapStep(page, 'train-0').click();
  await reveal(page, 'inspector');
  const done = mapCard(page, 'evaluate-0').locator('[data-status-mark="succeeded"]');
  const unread = mapCard(page, 'train-0').locator('[data-status-unread]');
  await expect(done.first()).toBeVisible();
  await expect(unread).toHaveCount(0);
  const marks = await done.count();
  const batches = windowInspector(page).getByRole('textbox', { name: studioName('batches'), exact: true });
  const checks = await holdSource(studio, 'check-gate');
  await batches.fill('5');
  await batches.press('Enter');
  await expect(unread.first()).toBeVisible();
  await expect(mapCard(page, 'train-0').locator('[data-status-mark]')).toHaveCount(0);
  await expect(done).toHaveCount(marks);

  await page.keyboard.press('Meta+R');
  await page.evaluate(() => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  expect(runs).toEqual([]);
  await checks();
  await expect.poll(() => runs.length).toBe(1);
  await expect(unread).toHaveCount(0);
});

// Catches: results that cannot be read taking the map away, stated in several places or nowhere, or leaving Run
// available; and cards that change size when their statuses arrive.
test('a plan whose results fail to read keeps its map, and is one Problem of the project', { tag: '@slow' }, async ({ page, studio }) => {
  const { project } = await populated(studio.home, 'plan-replies-failed');
  const fault = await holdSource(studio, 'check-fault');
  await page.goto(`/?project=${encodeURIComponent(project)}`);
  const problems = page.getByRole('button', { name: 'Problems 1', exact: true });
  await expect(problems).toBeVisible();
  await mapStep(page, 'train-0').click();
  await expect(page.locator('[data-map-card]')).toHaveCount(5);
  await expect(mapCard(page, 'train-0').locator('[data-status-unread]').first()).toBeVisible();
  await expect(page.locator('[data-map-card] [data-status-mark]')).toHaveCount(0);
  await expect(page.getByRole('button', { name: studioName('run'), exact: true }).first()).toBeDisabled();
  await expect(page.getByRole('alert')).toHaveCount(0);
  await problems.click();
  const panel = page.getByRole('dialog', { name: studioName('problems'), exact: true });
  await expect(panel.getByRole('listitem')).toHaveCount(1);
  const sizes = () => page.locator('[data-map-card]').evaluateAll((cards) =>
    cards.map((card) => [(card as HTMLElement).offsetWidth, (card as HTMLElement).offsetHeight]));
  const unreadSizes = await sizes();
  await fault();
  await panel.getByRole('button', { name: studioName('retry'), exact: true }).click();
  await expect(mapCard(page, 'train-0').locator('[data-status-unread]')).toHaveCount(0);
  await expect(page.getByRole('button', { name: 'Problems 0', exact: true })).toBeVisible();
  expect(await sizes()).toEqual(unreadSizes);
});

// Catches: a clicked step whose Inspector waits for the plan to show what its author wrote.
test('a clicked step shows its authored fields while the plan is read', { tag: '@slow' }, async ({ page, studio }) => {
  const { project } = await populated(studio.home, 'plan-replies-held');
  const compiles = await holdSource(studio, 'compile-gate');
  await page.goto(`/?project=${encodeURIComponent(project)}`);
  await expect(mapCard(page, 'train-0')).toHaveAttribute('aria-busy', 'true');
  const inspector = windowInspector(page);
  await mapStep(page, 'train-0').click();
  await reveal(page, 'inspector');
  await expect(inspector.locator('h3')).toHaveText('Train 0');
  await expect(inspector.getByRole('textbox', { name: studioName('batches'), exact: true })).toBeEditable();
  await mapStep(page, 'evaluate-0').click();
  await expect(inspector.locator('h3')).toHaveText('Evaluate 0');
  await expect(inspector.getByRole('combobox', { name: studioName('subject'), exact: true })).toBeVisible();
  await expect(inspector.getByRole('textbox', { name: studioName('seed'), exact: true })).toHaveValue('0');
  await compiles();
  await expect(inspector.locator('[aria-busy="true"]')).toHaveCount(0);
  await expect(inspector.getByRole('textbox', { name: studioName('seed'), exact: true })).toHaveValue('0');
});

// Catches: a reopened project with no runs until its plan is read, or whose map, step list or marks move as the plan
// arrives, on full or compact cards; a command that acts on a status nobody checked; and a last-seen mark left once its run's status is read or cannot be.
test('a reopened project shows the runs it last had, and acts on none until they are checked', { tag: '@slow' }, async ({ page, studio }) => {
  // Each of its three backend restarts takes about 10 s alone, and longer under load.
  test.setTimeout(300_000);
  const { project } = await populated(studio.home, 'plan-replies-reopened');
  await runProjectFixture(module, 'results', studio.home, 'plan-replies-reopened', '5');
  await page.goto(`/?project=${encodeURIComponent(project)}`);
  await mapStep(page, 'evaluate-0').click();
  const seen = page.locator('[data-status-seen]');
  const checked = mapCard(page, 'evaluate-0').locator('[data-status-mark="succeeded"]');
  await expect(checked.first()).toBeVisible();
  await expect.poll(() => page.evaluate((key) => localStorage.getItem(key), `feedbax.studio.last-seen.${project}`)).not.toBeNull();
  const marks = await checked.count();
  const steps = page.getByRole('navigation', { name: studioName('steps'), exact: true });
  if (!await steps.isVisible()) await palette(page, 'showSteps');
  const boxes = () => page.locator(['[data-map-card]', 'nav [role="treeitem"]', ...['[data-map-card]', 'nav'].flatMap((place) =>
    [`${place} [data-status-mark]`, `${place} [data-status-seen]`])].join(', '))
    .evaluateAll((elements) => elements.map((element) => {
      const { x, y, width, height } = element.getBoundingClientRect();
      return [x, y, width, height].map(Math.round);
    }));

  // A new backend process compiles from nothing, and the gate holds every step.
  const compiles = await holdSource(studio, 'compile-gate');
  await studio.stopBackend();
  await studio.startBackend();
  await page.reload();
  await expect(mapCard(page, 'evaluate-0').locator('[data-status-seen="succeeded"]')).toHaveCount(marks);
  await expect(page.locator('[data-map-card] [data-status-mark]')).toHaveCount(0);
  // A Run made before the statuses it reads are checked waits for them, and then finds every run Done.
  const submitted: string[] = [];
  page.on('request', (sent) => {
    if (sent.method() === 'POST' && new URL(sent.url()).pathname === `/api/projects/${project}/train-runs`) submitted.push(sent.url());
  });
  const run = page.getByRole('button', { name: studioName('run'), exact: true }).first();
  await expect(run).toBeEnabled();
  await run.click();
  // The cards are drawn once the map is placed.
  await expect(mapCard(page, 'evaluate-0')).toBeVisible();
  const before = await boxes();
  expect(submitted).toEqual([]);
  await compiles();
  await expect(checked).toHaveCount(marks);
  await expect(seen).toHaveCount(0);
  expect(await boxes()).toEqual(before);
  await expect(run).toBeDisabled();
  expect(submitted).toEqual([]);

  await page.setViewportSize({ width: 900, height: 700 });
  const compact = page.locator('[data-map-density="compact"]');
  await expect(compact.first()).toBeVisible();
  const opening = await holdSource(studio, 'compile-gate');
  await studio.stopBackend();
  await studio.startBackend();
  await page.reload();
  await expect(compact.first()).toBeVisible();
  await expect(compact.locator('[data-status-seen]')).toHaveCount(await compact.count());
  await expect(steps.locator('[data-status-seen]')).toHaveCount(await steps.getByRole('treeitem').count());
  const compactBefore = await boxes();
  await opening();
  await expect(compact.locator('[data-status-mark]').first()).toBeVisible();
  await expect(seen).toHaveCount(0);
  expect(await boxes()).toEqual(compactBefore);

  // A new backend process has checked nothing, and every check it starts meets an unavailable Host, which says nothing
  // about any run: the remembered statuses stay, drawn as seen, and the failure is one Problem.
  const fault = await holdSource(studio, 'check-fault');
  await studio.stopBackend();
  await studio.startBackend();
  await page.reload();
  const problems = page.getByRole('button', { name: 'Problems 1', exact: true });
  await expect(problems).toBeVisible();
  await expect(compact.first()).toBeVisible();
  const cards = await compact.count();
  const listed = await steps.getByRole('treeitem').count();
  await expect(compact.locator('[data-status-seen]')).toHaveCount(cards);
  await expect(steps.locator('[data-status-seen]')).toHaveCount(listed);
  await expect(page.locator('[data-map-card] [data-status-mark], nav [data-status-mark]')).toHaveCount(0);
  await expect(run).toBeDisabled();
  await fault();
  await problems.click();
  await page.getByRole('dialog', { name: studioName('problems'), exact: true }).getByRole('button', { name: studioName('retry'), exact: true }).click();
  await expect(seen).toHaveCount(0);
  await expect(compact.locator('[data-status-mark]')).toHaveCount(cards);
  await expect(steps.locator('[data-status-mark]')).toHaveCount(listed);
  await expect(page.getByRole('button', { name: 'Problems 0', exact: true })).toBeVisible();
});
