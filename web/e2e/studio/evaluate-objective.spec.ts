import { expect, test, jobTimeout } from './fixtures/studio';
import type { Page } from '@playwright/test';
import type { StudioJobSubmission, StudioProjectSnapshot } from '../../src/generated/studioContracts';
import { mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { pick, reveal, trialPicker } from './fixtures/controls';
import { storedStep, submittedFor } from './fixtures/stored';

test.use({ viewport: { width: 1440, height: 900 } });

const slot = (page: Page) => page.locator('[data-slot="primary"]');
const terms = (page: Page) => slot(page).getByRole('table', { name: 'Objective Terms', exact: true });
const tab = (page: Page, name: string) => page.getByRole('tablist', { name: 'Details' }).getByRole('tab', { name, exact: true });
const runsTable = (page: Page) => page.getByRole('table', { name: 'Runs', exact: true });
const column = (page: Page, name: string) => terms(page).getByRole('columnheader').allInnerTexts()
  .then((names) => names.indexOf(name));
/** Each term's Measure in an editable table, as its field holds it. */
const fieldMeasures = (page: Page) => terms(page).getByRole('textbox', { name: 'Measure', exact: true })
  .evaluateAll((inputs: HTMLInputElement[]) => inputs.map(({ value }) => value));
/** Each term's Measure in a read-only table, as its cell's text. */
const shownMeasures = async (page: Page) => {
  const column = await terms(page).getByRole('columnheader').allInnerTexts().then((names) => names.indexOf('Measure'));
  if (column < 0) return [];
  return terms(page).locator('tbody tr').filter({ has: page.getByRole('rowheader') })
    .evaluateAll((rows, at) => rows.map((row) => row.querySelectorAll('th, td')[at]?.textContent ?? ''), column);
};

/** Runs each of `steps` from its Runs tab, in order, and waits for its run to be Done. */
async function runSteps(page: Page, runs: string, steps: readonly string[]) {
  for (const step of steps) {
    await mapStep(page, step).click();
    await tab(page, 'Runs').click();
    const accepted = page.waitForResponse((response) => response.request().method() === 'POST' && new URL(response.url()).pathname === runs);
    await page.getByRole('button', { name: 'Run', exact: true }).click();
    const response = await accepted;
    expect(response.status(), await response.text()).toBe(202);
    expect([...new Set(submittedFor((await response.json() as StudioJobSubmission).items, step).map(({ disposition }) => disposition))])
      .toEqual(['admitted']);
    await expect(runsTable(page).getByText('Done', { exact: true }).first()).toBeVisible({ timeout: jobTimeout });
  }
}

// Catches an Evaluate of a checkpoint that shows no Objective or one other than its Train's, a field of the inherited
// Objective that the keyboard can reach, and a finished run whose terms have no Value or do not count the trials they cover.
test("an Evaluate of a checkpoint reads its Train's Objective, and after the run each term's Value and Covered",
  { tag: '@round' }, async ({ page, studio }) => {
    const projectId = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.canonical_evaluate', 'seed', studio.home, 'objective'));
    await page.goto(`/?project=${encodeURIComponent(projectId)}`);
    await mapStep(page, 'train').click();
    await tab(page, 'Objective').click();
    await expect.poll(() => fieldMeasures(page)).not.toEqual([]);
    const trained = await fieldMeasures(page);

    await mapStep(page, 'baseline').click();
    await tab(page, 'Objective').click();
    await expect.poll(() => shownMeasures(page)).toEqual(trained);
    const focused = await terms(page).locator('tbody tr').filter({ has: page.getByRole('rowheader') }).evaluateAll((rows) =>
      rows.flatMap((row) => [...row.querySelectorAll<HTMLElement>('*')]).filter((element) => {
        if (element.tabIndex < 0) return false;
        element.focus();
        return document.activeElement === element;
      }).map((element) => element.outerHTML.slice(0, 80)));
    expect(focused).toEqual([]);
    await expect(slot(page).getByRole('button', { name: 'Train', exact: true })).toBeVisible();

    const runs = `/api/projects/${projectId}/train-runs`;
    const plans = runsTable(page);
    await runSteps(page, runs, ['train', 'baseline']);
    await plans.getByRole('button', { name: /^\d+ Baseline$/ }).click();
    await tab(page, 'Objective').click();
    await expect(terms(page).getByRole('columnheader', { name: 'Covered', exact: true })).toBeVisible();
    const value = await column(page, 'Value');
    const covered = await column(page, 'Covered');
    expect(value).toBeGreaterThan(0);
    const [, run] = (await trialPicker(page).innerText()).match(/^trial 1 of (\d+)$/) ?? [];
    expect(run).toBeDefined();
    const rows = terms(page).locator('tbody tr').filter({ has: page.getByRole('rowheader') });
    await expect(rows).toHaveCount(trained.length);
    for (let index = 0; index < trained.length; index += 1) {
      const cells = rows.nth(index).locator('th, td');
      await expect(cells.nth(value)).toHaveText(/\d/);
      await expect(cells.nth(covered)).toHaveText(`${run} of ${run}`);
    }
    await slot(page).getByRole('button', { name: 'Train', exact: true }).click();
    await expect(mapStep(page, 'train')).toHaveAttribute('aria-pressed', 'true');
  });

// Catches an Evaluate of a checkpoint with no Objective field, a chosen Objective not stored or putting its Train out of
// date, the Train's Objective chosen back leaving a stated one (a new request, so the finished run stays out of date),
// and an Objective whose term does not resolve refused anywhere but on that term.
test('an Evaluate of a checkpoint states its own Objective, and states none again', { tag: '@round' }, async ({ page, request, studio }) => {
  const projectId = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.canonical_evaluate', 'seed-stated-objectives', studio.home, 'stated'));
  const path = `/api/projects/${projectId}`;
  const inspector = page.getByRole('complementary', { name: 'Inspector', exact: true });
  const objective = inspector.getByRole('combobox', { name: 'Objective', exact: true });
  async function choose(label: string) {
    const saving = page.waitForResponse((response) => response.request().method() === 'PATCH' && new URL(response.url()).pathname === path);
    await pick(objective, label);
    const response = await saving;
    expect(response.ok(), await response.text()).toBe(true);
    return storedStep(await response.json() as StudioProjectSnapshot, 'baseline')?.inputs?.objective;
  }
  const status = async (step: string) => {
    await mapStep(page, step).click();
    return runsTable(page).getByRole('row').nth(1);
  };
  await page.goto(`/?project=${encodeURIComponent(projectId)}`);
  await runSteps(page, `${path}/train-runs`, ['train', 'baseline']);
  await reveal(page, 'Inspector');
  await expect(objective).toHaveText('Objective');

  expect(await choose('Score')).toEqual({ kind: 'objective', source: { document: 'score' } });
  await expect((await status('baseline')).getByText('Out of date', { exact: true })).toBeVisible();
  await expect((await status('train')).getByText('Done', { exact: true })).toBeVisible();

  await mapStep(page, 'baseline').click();
  expect(await choose('Objective')).toBeUndefined();
  await expect((await status('baseline')).getByText('Done', { exact: true })).toBeVisible();

  await mapStep(page, 'baseline').click();
  expect(await choose('Unscored')).toEqual({ kind: 'objective', source: { document: 'unscored' } });
  await expect(objective).not.toHaveAttribute('aria-invalid', 'true');
  await tab(page, 'Objective').click();
  const effort = terms(page).locator('tbody tr').filter({ has: page.getByRole('rowheader') });
  await expect(effort).toHaveCount(1);
  await expect(effort.getByRole('textbox', { name: 'Measure', exact: true })).toHaveAttribute('aria-invalid', 'true');
});
