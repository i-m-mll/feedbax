import { expect, test, jobTimeout } from './fixtures/studio';
import type { Page } from '@playwright/test';
import type { OutputNotKept, StudioFigureMean, StudioJobSnapshot, StudioJobSubmission } from '../../src/generated/studioContracts';
import { mapStep, runProjectFixture } from './fixtures/canonicalTrain';
import { showTrials } from './fixtures/controls';
import { studioName } from '../../src/components/activity/studioVocabulary';
import { post, runStep, tab } from './fixtures/page';

const figures = (page: Page) => page.getByRole('tabpanel', { name: studioName('figures'), exact: true });

/** Waits until every job of `submission` has ended. */
async function settled(page: Page, submission: StudioJobSubmission) {
  const ids = new Set(submission.items.flatMap(({ job_id }) => job_id ? [job_id] : []));
  await expect.poll(async () => (await (await page.request.get('/api/jobs')).json() as StudioJobSnapshot).jobs
    .filter(({ job_id, status }) => ids.has(job_id) && ['succeeded', 'failed'].includes(status)).length,
  { timeout: jobTimeout }).toBe(ids.size);
}

/** Shows the Analyze step's figure under Mean, read again from a new page. */
async function showMeanFigure(page: Page) {
  await page.reload();
  await mapStep(page, 'analyze').click();
  await tab(page, 'figures').click();
  await figures(page).getByRole('button', { name: 'By trial', exact: true }).click();
  await showTrials(page, 'Mean');
}

// Catches a figure whose Mean is refused because an output it reads was released, which shows the refusal instead of
// Not kept with Recompute Result; a Recompute Result that does not run the figure again; and a Mean the window does not
// hold while it shows it. The refusal is the Service's answer once the Host has released the output; the window here
// holds the Evaluate's outputs from the start, so the first answer is given in its place.
test('a figure\'s Mean over outputs not kept shows Not kept, and Recompute Result draws it, held', { tag: '@jobs' }, async ({ page, studio }) => {
  const project: string = JSON.parse(await runProjectFixture('web.e2e.studio.fixtures.canonical_evaluate', 'seed-not-kept-mean-figure', studio.home, 'not-kept-figure'));
  const path = `/api/projects/${project}`;
  await page.goto(`/?project=${encodeURIComponent(project)}`);
  for (const step of ['train', 'baseline']) await runStep(page, path, step);
  const analyzed = post(page, `${path}/train-runs`);
  await runStep(page, path, 'analyze', { done: 0 });
  await settled(page, await (await analyzed).json() as StudioJobSubmission);
  const refusal: OutputNotKept = {
    code: 'output_not_kept', producer: `evaluate:${'0'.repeat(64)}`, outputs: ['states//v1/model/state/plant/effector~1velocity'],
  };
  await page.route(`**${path}/figures/mean`, (route) => route.fulfill({
    status: 422, contentType: 'application/json', body: JSON.stringify({ refusals: [refusal] }),
  }), { times: 1 });
  await showMeanFigure(page);
  await expect(figures(page).getByText(studioName('notKept'), { exact: true })).toBeVisible();

  const recomputed = post(page, `${path}/result-keeping/recompute`);
  await figures(page).getByRole('button', { name: new RegExp(`^${studioName('recomputeResult')}\\b`) }).click();
  const { submissions } = await (await recomputed).json() as { submissions: StudioJobSubmission[] };
  expect(submissions).toHaveLength(1);
  await settled(page, submissions[0]!);
  const holding = page.waitForResponse((response) => new URL(response.url()).pathname === `${path}/result-keeping/holds`,
    { timeout: jobTimeout });
  const drawn = page.waitForResponse((response) => new URL(response.url()).pathname === `${path}/figures/mean` && response.ok(),
    { timeout: jobTimeout });
  await showMeanFigure(page);
  const { figure, holds } = await (await drawn).json() as StudioFigureMean;
  const held = holds.filter((request) => request.startsWith('evaluate:'));
  expect(held).toHaveLength(1);
  expect((await holding).request().postDataJSON()).toMatchObject({ request_ids: expect.arrayContaining(held) });
  await expect(figures(page).locator('g.scatterlayer g.trace')).toHaveCount(figure.data.length);
  await expect(figures(page).getByText(studioName('notKept'), { exact: true })).toHaveCount(0);
});
