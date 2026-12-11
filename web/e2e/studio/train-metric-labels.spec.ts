import { expect, test } from './fixtures/studio';
import { fixture, mapStep, openResultsSlot, seedManagedProject } from './fixtures/canonicalTrain';
import { metricPlot } from './fixtures/metricPlot';
import { sequencePrices } from './fixtures/seeds/sharedTrainField';
import { trainPlan } from './fixtures/stored';
import { studioName, studioRunStatus } from '../../src/components/activity/studioVocabulary';
import { readSaved } from './fixtures/page';

async function trainToDone(request: Parameters<typeof seedManagedProject>[0], files: Parameters<typeof seedManagedProject>[1]) {
  const { snapshot, projectPath } = await seedManagedProject(request, files);
  const admission = await request.post(`${projectPath}/train-runs`, { data: {
    token: `metric-labels-${snapshot.project_id}`, revision: snapshot.revision,
    run_keys: [{ variant: 'default', step: 'train', row: 'default' }],
  } });
  expect(admission.status(), await admission.text()).toBe(202);
  return { snapshot, projectPath };
}

// Catches a Done Train whose Progress cell is empty, and charts drawn in the order the update returns its metrics
// (coverage before train loss) rather than the order its method declares.
test('a Done Train shows its completed updates and charts its declared metrics in declaration order', { tag: '@jobs' }, async ({ page, request }) => {
  const { snapshot } = await trainToDone(request, await fixture('ordinary-files', '3'));
  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'train').click();
  const table = page.getByRole('table', { name: studioName('runs') });
  const row = table.getByRole('row').filter({ has: page.getByText(studioRunStatus('succeeded'), { exact: true }) });
  await expect(row).toBeVisible({ timeout: 20_000 });
  await expect(row.getByRole('cell').last()).toHaveText('3');

  await table.getByRole('button').first().click();
  await openResultsSlot(page);
  const results = page.getByRole('tabpanel', { name: studioName('results'), exact: true });
  await expect(metricPlot(results, 'train_loss')).toBeVisible();
  const order = await results.locator('section[data-metric]').evaluateAll((plots) =>
    plots.map((plot) => JSON.parse(plot.getAttribute('data-metric')!)[0] as string));
  expect(order[0]).toBe('train_loss');
  expect(order.at(-1)).toBe('loss_term_coverage');
  expect(order.indexOf('loss_terms')).toBeLessThan(order.indexOf('grad_norm'));
});

// Catches a metric the method does not declare charted under its key, or dropped with nothing to say so.
test('a metric the method does not declare is a Problem on the method and has no chart', { tag: '@jobs' }, async ({ page, request }) => {
  const { snapshot, projectPath } = await trainToDone(request, await sequencePrices());
  await page.goto(`/?project=${encodeURIComponent(snapshot.project_id)}`);
  await mapStep(page, 'train').click();
  const table = page.getByRole('table', { name: studioName('runs') });
  await expect(table.getByText(studioRunStatus('succeeded'), { exact: true })).toBeVisible({ timeout: 20_000 });

  const { revision } = await readSaved(request, projectPath);
  const runs = await trainPlan(request, projectPath, revision);
  const undeclared = runs.window_map?.problems.filter(({ code }) => code === 'undeclared_metric') ?? [];
  expect(undeclared.map(({ step, place }) => [step, place?.part])).toEqual([['train', 'method']]);

  await table.getByRole('button').first().click();
  await openResultsSlot(page);
  const results = page.getByRole('tabpanel', { name: studioName('results'), exact: true });
  await expect(metricPlot(results, 'price')).toBeVisible();
  await expect(metricPlot(results, 'spread')).toHaveCount(0);
});
