// @vitest-environment jsdom
import { cleanup, fireEvent, render } from '@testing-library/react';
import { afterEach, expect, it } from 'vitest';
import type { StudioJobEvent, StudioTrainMetricHistory } from '@/generated/studioContracts';
import { MetricPlots, studioRunHistory } from './StudioTrainMetrics';

afterEach(cleanup);
// jsdom lays nothing out: a plot's user units are its client pixels.
const identity = { a: 1, b: 0, c: 0, d: 1, e: 0, f: 0 };
Object.defineProperty(SVGElement.prototype, 'getScreenCTM', { value: () => ({ ...identity, inverse: () => identity }) });

type Attempt = { job_id: string; continues: string | null };

function draw(job: Attempt, jobs: Attempt[], events: StudioJobEvent[], retained: Map<string, StudioTrainMetricHistory>, completed: number) {
  const { metrics } = studioRunHistory(job, jobs, events, retained);
  return render(<MetricPlots series={[{ stages: [{ label: 'Train', offset: 0, completed, metrics }] }]} />).container;
}

function retainedLoss(jobId: string, start: number, ends: number[]): StudioTrainMetricHistory {
  return {
    job_id: jobId, attempt_start: start, start_exclusive: start, ends,
    metrics: [{ path: ['loss'], label: 'Fixture loss', mean: ends.map((end) => end), min: ends.map((end) => end - 0.5), max: ends.map((end) => end + 0.5), final: ends.at(-1)! }],
  };
}

/** The pointed mark at each vertex of every mean line of a plot. */
function pointEach(plot: Element) {
  const area = plot.querySelector('rect[pointer-events="all"]')!;
  return [...plot.querySelectorAll('polyline')].flatMap((line) => line.getAttribute('points')!.split(' ').map((vertex) => {
    const [clientX, clientY] = vertex.split(',').map(Number);
    fireEvent.pointerOver(area, { clientX, clientY });
    fireEvent.pointerMove(area, { clientX, clientY });
    const mark = plot.querySelector('g[data-update]')!;
    return { attempt: mark.getAttribute('data-attempt'), update: Number(mark.getAttribute('data-update')), value: Number(mark.getAttribute('data-value')) };
  }));
}

it('draws a metric with as many elements from 240 intervals as from 3', () => {
  const job = { job_id: 'train', continues: null };
  const count = (intervals: number) => {
    const ends = Array.from({ length: intervals }, (_, index) => index + 1);
    const plot = draw(job, [job], [], new Map([['train', retainedLoss('train', 0, ends)]]), intervals);
    const elements = plot.querySelectorAll('svg *').length;
    cleanup();
    return elements;
  };
  expect(count(240)).toBe(count(3));
});

it('marks a retained attempt and the live attempt it resumes as separate paths, each pointed as itself', () => {
  const first = { job_id: 'first', continues: null };
  const latest = { job_id: 'latest', continues: first.job_id };
  const events: StudioJobEvent[] = [['first', 0, null], ['first', 2, 0], ['latest', 2, null]].map(([jobId, end, start], index) => ({
    cursor: index + 1, kind: 'progress', project_id: 'project', request_id: 'train', job_id: jobId as string,
    data: {
      completed: end as number, metrics: {},
      ...start !== null && { metric_interval: {
        start_exclusive: start, end_inclusive: end,
        series: [{ path: ['loss'], label: 'Fixture loss', reduction: { count: 2, mean: 9, min: 8, max: 10, last: 8 } }],
      } },
    },
  }));
  const plot = draw(latest, [first, latest], events, new Map([['latest', retainedLoss('latest', 2, [3, 4, 5])]]), 5);

  expect([...plot.querySelectorAll('path[data-attempt]')].map((path) => path.getAttribute('data-attempt')).sort()).toEqual(['first', 'latest']);
  expect(pointEach(plot)).toEqual([
    { attempt: 'first', update: 2, value: 9 },
    { attempt: 'latest', update: 3, value: 3 }, { attempt: 'latest', update: 4, value: 4 }, { attempt: 'latest', update: 5, value: 5 },
  ]);
});

it('plots metrics whose keys join to the same text as two metrics, retained and live alike', () => {
  const first = { job_id: 'first', continues: null };
  const latest = { job_id: 'latest', continues: first.job_id };
  const reduced = (value: number) => ({ count: 1, mean: value, min: value, max: value, last: value });
  const events: StudioJobEvent[] = [['first', 0], ['first', 1], ['latest', 1]].map(([jobId, end], index) => ({
    cursor: index + 1, kind: 'progress', project_id: 'project', request_id: 'train', job_id: jobId as string,
    data: {
      completed: end as number, metrics: {},
      ...end === 1 && jobId === 'first' && { metric_interval: { start_exclusive: 0, end_inclusive: 1, series: [
        { path: ['diagnostic', 'signal.with.dot'], label: 'Fixture dotted', reduction: reduced(1) },
        { path: ['diagnostic', 'signal', 'with', 'dot'], label: 'Fixture nested', reduction: reduced(2) },
      ] } },
    },
  }));
  const reading = (value: number) => ({ mean: [value], min: [value], max: [value], final: value });
  const retained: StudioTrainMetricHistory = {
    job_id: 'latest', attempt_start: 1, start_exclusive: 1, ends: [2],
    metrics: [
      { path: ['diagnostic', 'signal.with.dot'], label: 'Fixture dotted', ...reading(10) },
      { path: ['diagnostic', 'signal', 'with', 'dot'], label: 'Fixture nested', ...reading(20) },
    ],
  };
  const container = draw(latest, [first, latest], events, new Map([['latest', retained]]), 2);

  const plots = [...container.querySelectorAll('section')];
  expect(plots.map((plot) => pointEach(plot).map(({ value }) => value))).toEqual([[1, 10], [2, 20]]);
});

it('writes every value tick of a plot in one notation when its range spans orders of magnitude', () => {
  const job = { job_id: 'train', continues: null };
  const plot = draw(job, [job], [], new Map([['train', retainedLoss('train', 0, [2_288, 190_900])]]), 190_900);
  const ticks = [...plot.querySelectorAll('text[text-anchor="end"][dominant-baseline="middle"]')].map(({ textContent }) => textContent!);

  expect(ticks).toHaveLength(3);
  expect(new Set(ticks.map((tick) => /E/.test(tick)))).toEqual(new Set([true]));
});
