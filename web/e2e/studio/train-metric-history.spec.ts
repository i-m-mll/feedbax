import { expect, test } from './fixtures/studio';
import { type Locator } from '@playwright/test';
import { fixture, mapStep, openResultsSlot, seedManagedProject } from './fixtures/canonicalTrain';
import { pointedIntervals, metricPlot } from './fixtures/metricPlot';
import { formatMetric } from '../../src/components/activity/studioPlot';
import type { StudioRunEvents, StudioJobSubmission, StudioTrainMetricHistory } from '../../src/generated/studioContracts';
import { studioName, studioRunStatus } from '../../src/components/activity/studioVocabulary';

/** The update under each vertex of a plotted curve, read from the x-axis labels the vertex sits over. */
function plottedUpdates(chart: Locator) {
  return chart.evaluate((svg) => {
    const ticks = Array.from(svg.querySelectorAll('text'), (text) => ({ x: Number(text.getAttribute('x')), label: text.textContent }));
    const curve = svg.querySelector('polyline');
    return Array.from({ length: curve?.points.numberOfItems ?? 0 }, (_, index) => {
      const { x } = curve!.points.getItem(index);
      return Number(ticks.find((tick) => Math.abs(tick.x - x) < 0.001)?.label);
    });
  });
}

test('a completed Train plots one point per update it retained', { tag: '@jobs' }, async ({ page, request }) => {
  const { snapshot, projectPath } = await seedManagedProject(request, await fixture('ordinary-files', '3'));
  const project = snapshot.project_id;
  const admission = await request.post(`${projectPath}/train-runs`, { data: {
    token: 'metric-history', revision: snapshot.revision,
    run_keys: [{ variant: 'default', step: 'train', row: 'default' }],
  } });
  expect(admission.status(), await admission.text()).toBe(202);
  const { items: [{ job_id: jobId }] } = await admission.json() as StudioJobSubmission;

  await page.goto(`/?project=${encodeURIComponent(project)}`);
  await mapStep(page, 'train').click();
  const table = page.getByRole('table', { name: studioName('runs') });
  await expect(table.getByText(studioRunStatus('succeeded'), { exact: true })).toBeVisible({ timeout: 20_000 });
  const retained = await request.get(`/api/jobs/${jobId}/training-metrics?project=${encodeURIComponent(project)}&intervals=256`);
  expect(retained.ok(), await retained.text()).toBe(true);
  const { ends, metrics } = await retained.json() as StudioTrainMetricHistory;
  expect(ends).toEqual([1, 2, 3]);
  const trainLoss = metrics.find(({ path }) => path.join('.') === 'train_loss')!;
  // Withhold the progress metrics, so whatever the chart plots is the Train's retained history.
  await page.route((url) => /^\/api\/jobs\/[^/]+\/events$/.test(url.pathname), async (route) => {
    const response = await route.fetch();
    const history = await response.json() as StudioRunEvents;
    const events = history.events.map((event) => {
      if (event.kind !== 'progress') return event;
      const { metrics: _metrics, metric_interval: _interval, ...data } = event.data;
      return { ...event, data };
    });
    await route.fulfill({ response, json: { ...history, events } });
  });
  await page.reload();
  await mapStep(page, 'train').click();

  await table.getByRole('button').first().click();
  await openResultsSlot(page);
  const results = page.getByRole('tabpanel', { name: studioName('results'), exact: true });
  const loss = metricPlot(results, 'train_loss').getByRole('img');
  await expect.poll(() => plottedUpdates(loss)).toEqual([1, 2, 3]);

  await results.getByRole('button', { name: studioName('currentResult'), exact: true }).click();
  const current = loss.locator(`[data-result-attempt="${jobId}"]`);
  await expect(current.locator(`path[data-attempt="${jobId}"]`)).toBeAttached();
  const pointed = await pointedIntervals(loss, current);
  expect(pointed.map(({ attempt, update, value }) => [attempt, update, value]))
    .toEqual(ends.map((end, index) => [jobId, end, trainLoss.mean[index]]));
  pointed.forEach(({ text }, index) => {
    const [min, max] = [trainLoss.min[index], trainLoss.max[index]].map((value) => formatMetric(value as number));
    expect(text).toContain(`Updates ${index + 1}–${ends[index]} (1 samples), ${min}–${max}`);
  });
  await expect.poll(() => plottedUpdates(loss)).toEqual([1, 2, 3]);
});
