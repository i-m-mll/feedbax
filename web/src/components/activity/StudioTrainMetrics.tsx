import { useState, type CSSProperties, type PointerEvent } from 'react';
import { flushSync } from 'react-dom';
import { appTip } from '@window-shell/browser/tooltip';
import { z } from 'zod';
import type { StudioActivityJob, StudioJobEvent, StudioTrainMetricHistory, TrainMetricValue } from '@/generated/studioContracts';
import { useElementSize } from '@/hooks/useElementSize';
import type { ObjectiveTrack } from './heldOutObjective';
import { PlotTrack, formatMetric, trackMarkRadius } from './studioPlot';
import { studioAccessibleName, studioFormat, studioMetricSample, studioName, studioReason } from './studioVocabulary';
import { StudioName } from '@/help/StudioName';

type Attempt = Pick<StudioActivityJob, 'job_id' | 'continues'>;

/**
 * One number of a metric over an interval of updates: its mean, its range when reduced, and its value at the interval's
 * last update when that is known.
 */
export type MetricReading = {
  value: number;
  last?: number;
  interval?: { count: number; min: number; max: number };
};

/** A metric at one progress event, with one reading per element; a scalar metric has one element. */
export type MetricObservation = {
  end: number;
  jobId: string;
  start?: number;
  elements: (MetricReading | null)[];
};

/** Everything one metric reported, in the order the run reported it. A metric is its path of keys in the method's metric tree. */
export type MetricHistory = { path: readonly string[]; vector: boolean; points: MetricObservation[] };

/** An injective text for a metric path, to key histories and plots by. */
export function metricKey(path: readonly string[]) {
  return JSON.stringify(path);
}

/** A metric path as it is shown. Two paths may show alike; nothing looks a metric up by this text. */
export function metricName(path: readonly string[]) {
  return path.join('.');
}

export type MetricStage = {
  label: string;
  offset: number;
  completed: number;
  metrics: MetricHistory[];
};

export type MetricResultName = 'currentResult' | 'previousResult';

export type MetricSeries = {
  result?: { name: MetricResultName; jobId: string };
  stages: MetricStage[];
};

const reductionSchema = z.object({
  count: z.number().int().positive(),
  mean: z.number().finite(),
  min: z.number().finite(),
  max: z.number().finite(),
  last: z.number().finite(),
});
const intervalSchema = z.object({
  start_exclusive: z.number().int().nonnegative(),
  end_inclusive: z.number().int().positive(),
  metrics: z.record(z.unknown()),
});

type Reading = { path: readonly string[]; vector: boolean; elements: (MetricReading | null)[] };

function reducedReading(value: unknown): MetricReading | null {
  const reduction = reductionSchema.safeParse(value);
  if (!reduction.success) return null;
  const { mean, last, count, min, max } = reduction.data;
  return { value: mean, last, interval: { count, min, max } };
}

function rawReading(value: unknown): MetricReading | null {
  return typeof value === 'number' && Number.isFinite(value) ? { value, last: value } : null;
}

/** The leaves of a metric entry in order, a number for a scalar. */
function elementsOf(entry: TrainMetricValue): (number | null)[] {
  return Array.isArray(entry) ? entry.flatMap(elementsOf) : [entry];
}

/**
 * The observations of a retained history, one per interval, each metric named by its path as a progress event names
 * it. An element with no finite value in an interval is no reading; the last interval's readings carry the final value.
 */
export function retainedObservations({ start_exclusive, ends, metrics }: StudioTrainMetricHistory) {
  return ends.map((end, index) => {
    const start = index === 0 ? start_exclusive : ends[index - 1];
    const last = index === ends.length - 1;
    return {
      start, end,
      readings: metrics.map(({ path, mean, min, max, final }): Reading => {
        const [means, mins, maxes, finals] = [mean[index], min[index], max[index], final].map(elementsOf);
        return {
          path,
          vector: Array.isArray(final),
          elements: means.map((value, element) => {
            const [low, high, at] = [mins[element], maxes[element], finals[element]];
            if (value === null || low === null || high === null) return null;
            return {
              value, interval: { count: end - start, min: low, max: high },
              ...last && at !== null && { last: at },
            };
          }),
        };
      }),
    };
  });
}

/** The metrics of one event, a mapping's entries by their path, a list read as a vector of its numbers. */
function metricReadings(metrics: unknown, leaf: (value: unknown) => MetricReading | null, prefix: readonly string[] = []): Reading[] {
  if (!metrics || typeof metrics !== 'object' || Array.isArray(metrics)) return [];
  return Object.entries(metrics).flatMap(([key, value]): Reading[] => {
    const path = [...prefix, key];
    const scalar = leaf(value);
    if (scalar) return [{ path, vector: false, elements: [scalar] }];
    if (Array.isArray(value)) {
      const elements = (value as unknown[]).flat(Infinity).map(leaf);
      return elements.some(Boolean) ? [{ path, vector: true, elements }] : [];
    }
    return metricReadings(value, leaf, path);
  });
}

/**
 * The metrics, log and last frame of an attempt and the attempts it continues. An attempt with a `retained` history
 * plots that history, one point per interval, in place of its progress events; one mapped to `null` plots nothing.
 */
export function studioRunHistory(
  job: Attempt,
  jobs: readonly Attempt[],
  events: readonly StudioJobEvent[],
  retained: ReadonlyMap<string, StudioTrainMetricHistory | null> = new Map(),
) {
  const byId = new Map(jobs.map((attempt) => [attempt.job_id, attempt]));
  const startByAttempt = new Map<string, number>();
  for (const event of events) {
    if (event.kind !== 'progress' || typeof event.data.completed_updates !== 'number') continue;
    if (!startByAttempt.has(event.job_id)) {
      startByAttempt.set(event.job_id, event.data.completed_updates);
    }
  }
  const attemptCutoffs = new Map([[job.job_id, Infinity]]);
  const attemptStarts = new Map([[job.job_id, startByAttempt.get(job.job_id)]]);
  const lineageDepth = new Map([[job.job_id, 0]]);
  let cutoff = startByAttempt.get(job.job_id) ?? Infinity;
  let root = job;
  let previous = root.continues;
  while (previous && !attemptCutoffs.has(previous)) {
    attemptCutoffs.set(previous, cutoff);
    lineageDepth.set(previous, lineageDepth.size);
    attemptStarts.set(previous, startByAttempt.get(previous));
    cutoff = Math.min(cutoff, startByAttempt.get(previous) ?? Infinity);
    const predecessor = byId.get(previous);
    if (!predecessor) break;
    root = predecessor;
    previous = root.continues;
  }

  const histories = new Map<string, { path: readonly string[]; vector: boolean; points: Map<number, MetricObservation> }>();
  const log: string[] = [];
  let trajectory: StudioJobEvent | undefined;
  const depth = (id: string) => lineageDepth.get(id) ?? Infinity;
  const record = (end: number, jobId: string, start: number | undefined, readings: Reading[]) => {
    for (const { path, vector, elements } of readings) {
      const key = metricKey(path);
      const history = histories.get(key) ?? { path, vector, points: new Map() };
      histories.set(key, history);
      const existing = history.points.get(end);
      if (!existing || depth(jobId) <= depth(existing.jobId)) history.points.set(end, { end, jobId, start, elements });
    }
  };
  for (const event of events) {
    const cutoff = attemptCutoffs.get(event.job_id);
    if (cutoff === undefined) continue;
    if (event.kind === 'progress') {
      if (retained.has(event.job_id)) continue;
      const completed = event.data.completed_updates;
      if (typeof completed !== 'number' || completed === startByAttempt.get(event.job_id) || completed > cutoff) {
        continue;
      }
      const interval = intervalSchema.safeParse(event.data.metric_interval);
      if (interval.success && interval.data.end_inclusive === completed) {
        record(completed, event.job_id, interval.data.start_exclusive, metricReadings(interval.data.metrics, reducedReading));
      } else {
        record(completed, event.job_id, undefined, metricReadings(event.data.metrics, rawReading));
      }
    } else if (event.kind === 'log' && typeof event.data.line === 'string') {
      log.push(event.data.line);
    } else if (event.kind === 'frame' && (!trajectory || depth(event.job_id) <= depth(trajectory.job_id))) {
      trajectory = event;
    }
  }
  for (const [jobId, history] of retained) {
    const cutoff = attemptCutoffs.get(jobId);
    if (cutoff === undefined || history === null) continue;
    const first = attemptStarts.get(jobId) ?? 0;
    for (const { start, end, readings } of retainedObservations(history)) {
      if (first < end && end <= cutoff) record(end, jobId, start, readings);
    }
  }
  return {
    metrics: [...histories.values()].map(({ path, vector, points }): MetricHistory => ({
      path, vector, points: [...points.values()].sort((first, second) => first.end - second.end),
    })),
    stageStart: root.continues ? undefined : startByAttempt.get(root.job_id),
    attemptStarts,
    attemptCutoffs,
    log: log.join('\n'),
    trajectory,
  };
}

const elementLimit = 8;

type PlotStage = Omit<MetricStage, 'metrics'>;
type PlotSample = {
  update: number;
  end: number;
  start?: number;
  jobId: string;
  stage: PlotStage;
  reading: MetricReading;
  band?: { min: number; max: number; count: number };
};
type PlotLine = { element?: number; samples: PlotSample[] };

/** One plot per metric the series report, in the order they report them, and one of the held-out objectives. */
export function MetricPlots({ series, objectives = [] }: { series: MetricSeries[]; objectives?: ObjectiveTrack[] }) {
  const histories = new Map<string, { path: readonly string[]; vector: boolean }>();
  for (const { stages } of series) {
    for (const { metrics } of stages) {
      for (const { path, vector } of metrics) {
        const key = metricKey(path);
        histories.set(key, { path, vector: histories.get(key)?.vector || vector });
      }
    }
  }
  const [primary] = series;
  const chained = series.some(({ stages }) => stages.length > 1);
  const plots = [...histories];
  const stagesOf = (key: string | null) => series.map(({ result, stages }) => ({
    result: key === null ? undefined : result,
    stages: stages.map(({ metrics, ...stage }) => ({
      stage, points: key === null ? [] : metrics.find(({ path }) => metricKey(path) === key)?.points ?? [],
    })),
  }));
  return (
    <div className="min-w-0 space-y-3">
      {plots.map(([key, { path, vector }]) => (
        <MetricPlot key={key} metric={metricName(path)} vector={vector}
          objectives={[]} series={stagesOf(key)} />
      ))}
      {objectives.length > 0 && <MetricPlot
        vector={false} objectives={objectives} series={stagesOf(null)} />}
      {(plots.length > 0 || objectives.length > 0) && <div className="flex flex-wrap items-baseline justify-end gap-x-3 text-xs text-shell-muted">
        {chained && !primary?.result && (
          <ol aria-label={studioName('trainSteps')} className="mr-auto flex flex-wrap gap-x-3">
            {primary.stages.map(({ label, offset, completed }) => (
              <li key={offset}>
                {label}{completed > 0 && ` ${offset + 1}–${offset + completed}`}
              </li>
            ))}
          </ol>
        )}
        <span><StudioName id={chained ? 'cumulativeUpdates' : 'updates'} /></span>
      </div>}
    </div>
  );
}

function plotLines(samples: (Omit<PlotSample, 'reading' | 'band'> & { elements: (MetricReading | null)[] })[], vector: boolean): PlotLine[] {
  const count = samples.reduce((most, { elements }) => Math.max(most, elements.length), 0);
  if (vector && count > elementLimit) {
    return [{
      samples: samples.flatMap(({ elements, ...sample }) => {
        const present = elements.filter((element): element is MetricReading => element !== null);
        if (present.length === 0) return [];
        const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / values.length;
        const values = present.map(({ value }) => value);
        return [{
          ...sample,
          reading: { value: mean(values) },
          band: { min: Math.min(...values), max: Math.max(...values), count: elements.length },
        }];
      }),
    }];
  }
  return Array.from({ length: count }, (_, element) => ({
    element: vector ? element : undefined,
    samples: samples.flatMap(({ elements, ...sample }) => {
      const reading = elements[element];
      return reading ? [{ ...sample, reading }] : [];
    }),
  }));
}

function MetricPlot({ metric, vector, series, objectives }: {
  /** The metric plotted; none for the held-out objectives' plot. */
  metric?: string;
  vector: boolean;
  series: { result?: MetricSeries['result']; stages: { stage: PlotStage; points: MetricObservation[] }[] }[];
  objectives: ObjectiveTrack[];
}) {
  const { ref, width } = useElementSize<HTMLElement>();
  const primary = series[0];
  const chained = series.some(({ stages }) => stages.length > 1);
  const tracks = series.map(({ result, stages }) => {
    const lines = plotLines(stages.flatMap(({ stage, points }) => points.map(({ end, start, jobId, elements }) => ({
      end, start, jobId, elements, stage, update: stage.offset + end,
    }))), vector);
    return {
      result, lines,
      jobId: result?.jobId ?? lines[0]?.samples.at(-1)?.jobId,
      dashed: result?.name === 'previousResult' && series.length > 1,
      empty: lines.every(({ samples }) => samples.length === 0),
    };
  });
  const samples = tracks.flatMap(({ lines }) => lines.flatMap((line) => line.samples));
  const elements = vector ? [...new Set(tracks.flatMap(({ lines }) => lines.flatMap(({ element }) =>
    element === undefined ? [] : [element])))] : [];
  const banded = samples.find(({ band }) => band)?.band;
  const intervals = samples.some(({ reading }) => reading.interval);
  const heldOut = objectives.flatMap(({ segments }) => segments.flat());
  const hasPoints = samples.length > 0 || heldOut.length > 0;
  const latest = vector ? undefined : tracks[0]?.lines[0]?.samples.at(-1);
  const plotWidth = width || 320;
  const plotHeight = 148;
  const left = 58;
  const right = Math.max(left + 1, plotWidth - 16);
  const top = 12;
  const bottom = plotHeight - 26;
  const stageEnd = series.flatMap(({ stages }) => stages)
    .reduce((end, { stage: { offset, completed } }) => Math.max(end, offset + completed),
      samples.reduce((end, sample) => Math.max(end, sample.update), 0));
  const endUpdate = heldOut.reduce((end, { update }) => Math.max(end, update), stageEnd);
  const x = (update: number) => left + (right - left) * update / Math.max(1, endUpdate);
  const bounds = heldOut.reduce(([min, max], { value }) =>
    [Math.min(min, value), Math.max(max, value)], [Infinity, -Infinity]);
  const [minValue, maxValue] = samples.reduce(([min, max], { reading: { value, interval }, band }) => [
    Math.min(min, value, interval?.min ?? value, band?.min ?? value),
    Math.max(max, value, interval?.max ?? value, band?.max ?? value),
  ], bounds);
  const log = minValue > 0;
  const transform = log ? Math.log10 : (value: number) => value;
  const low = transform(minValue);
  const span = transform(maxValue) - low;
  const y = (value: number) => span > 0
    ? bottom - (bottom - top) * (transform(value) - low) / span
    : (top + bottom) / 2;
  const yTicks = !hasPoints ? [] : span > 0
    ? [minValue, log ? 10 ** (low + span / 2) : minValue + span / 2, maxValue] : [minValue];
  const xTicks = [...new Set([0, Math.round(endUpdate / 3), Math.round(endUpdate * 2 / 3), endUpdate])];
  const color = (element: number | undefined) => element === undefined
    ? { className: 'text-shell-foreground' } : { className: 'studio-hue', style: elementHue(element) };
  const describe = ({ update, end, start, reading: { interval, value }, stage }: PlotSample, element: number | undefined) => {
    const { count, min, max } = interval ?? { count: 1, min: value, max: value };
    const first = start ?? end - 1;
    return {
      metric: metric ?? '', element, start: stage.offset + first + 1, end: update, count,
      min: formatMetric(min), max: formatMetric(max),
      step: chained ? { label: stage.label, start: first + 1, end } : undefined,
    };
  };
  return (
    <section ref={ref} aria-label={metric === undefined ? studioName('heldOutObjective') : studioAccessibleName('metric', metric)} className="min-w-0 space-y-1">
      <div className="flex justify-between gap-2 text-xs font-medium">
        <h4>{metric ?? studioName('heldOutObjective')}</h4>
        {latest?.reading.last !== undefined && !primary?.result && (
          <span className="tabular-nums" aria-description={studioFormat('lastValueAtUpdate', { end: latest.update })}>
            {formatMetric(latest.reading.last)}
          </span>
        )}
      </div>
      <svg
        viewBox={`0 0 ${plotWidth} ${plotHeight}`}
        role="img"
        aria-label={metric === undefined ? studioName('heldOutObjective') : studioAccessibleName('metric', metric)}
        className="h-[148px] w-full rounded border border-shell-divider bg-shell-surface"
      >
        {banded ? <desc>{studioFormat('metricElementBand', { count: banded.count })}</desc>
          : intervals && <desc>{studioFormat('metricIntervalDescription')}</desc>}
        <g aria-hidden="true" className="fill-shell-muted text-xs tabular-nums">
          {yTicks.map((value) => (
            <g key={value}>
              <line x1={left} x2={right} y1={y(value)} y2={y(value)} className="stroke-shell-divider" />
              <text x={left - 6} y={y(value)} dominantBaseline="middle" textAnchor="end">{formatMetric(value)}</text>
            </g>
          ))}
          {hasPoints && <line x1={left} x2={right} y1={bottom} y2={bottom} className="stroke-shell-divider" />}
          {hasPoints && xTicks.map((update) => (
            <text key={update} x={x(update)} y={plotHeight - 8}
              textAnchor={update === endUpdate ? 'end' : update === 0 ? 'start' : 'middle'}>{update.toLocaleString()}</text>
          ))}
        </g>
        {hasPoints && [...new Set(series.flatMap(({ stages }) => stages.slice(1).map(({ stage: { offset } }) => offset)))].map((offset) => (
          <line key={offset} x1={x(offset)} x2={x(offset)} y1={top} y2={bottom}
            className="text-shell-divider" stroke="currentColor" strokeDasharray="3 3"
            vectorEffect="non-scaling-stroke" />
        ))}
        {tracks.map(({ result, jobId, dashed, lines }) => (
          <g key={result?.name ?? 'metric'} data-result-attempt={jobId}
            role={result && 'group'} aria-label={result && studioName(result.name)}>
            {lines.map(({ element, samples }) => (
              <g key={element ?? 'line'} data-element={element} {...color(element)}>
                {samples.some(({ band }) => band) && (
                  <polygon aria-hidden="true" fill="currentColor" className="opacity-20"
                    points={[...samples.map(({ update, band, reading }) => `${x(update)},${y(band?.max ?? reading.value)}`),
                      ...[...samples].reverse().map(({ update, band, reading }) => `${x(update)},${y(band?.min ?? reading.value)}`)].join(' ')} />
                )}
                {intervalPaths(samples.filter(({ reading }) => reading.interval || result || chained), x, y).map(([attempt, d]) => (
                  <path key={attempt} data-attempt={attempt} d={d} fill="none"
                    className="opacity-50" stroke="currentColor"
                    strokeDasharray={dashed ? '4 3' : undefined} vectorEffect="non-scaling-stroke" />
                ))}
                <PlotTrack points={samples.map(({ update, reading }) => [x(update), y(reading.value)])} dashed={dashed}
                  {...color(element)} />
              </g>
            ))}
          </g>
        ))}
        {samples.length > 0 && <PointedInterval area={{ left, right, top, bottom }}
          tracks={tracks} x={x} y={y} color={color} describe={describe} />}
        {objectives.map(({ id, label, segments }, index) => (
          <g key={id} role="group" aria-label={studioAccessibleName('objective', label)} className="studio-hue" style={objectiveHue(index)}>
            {segments.filter((segment) => segment.length > 1).map((segment) => (
              <polyline key={segment[0].id}
                points={segment.map(({ update, value }) => `${x(update)},${y(value)}`).join(' ')}
                fill="none" stroke="currentColor" strokeWidth={1.5} strokeDasharray="4 3"
                vectorEffect="non-scaling-stroke"
              />
            ))}
            {segments.flat().map(({ id, update, value, coverage }) => (
              <circle key={id} cx={x(update)} cy={y(value)} r={2.5} fill="currentColor">
                <title>{[
                  label, `${studioName('updates')} ${update}`, String(value),
                  coverage === undefined ? undefined : `${studioName('coverage')} ${coverage}`,
                ].filter(Boolean).join(' · ')}</title>
              </circle>
            ))}
          </g>
        ))}
      </svg>
      {(elements.length > 0 || objectives.length > 0 || primary?.result) && <div className="flex flex-wrap items-baseline gap-x-3 text-xs text-shell-muted">
        {elements.length > 0 && <ul aria-label={studioName('elements')} className="mr-auto flex flex-wrap gap-x-3">
          {elements.map((element) => (
            <li key={element} className="flex items-center gap-1">
              <span aria-hidden="true" className="studio-hue w-4 border-t-2 border-current" style={elementHue(element)} />
              {String(element)}
            </li>
          ))}
        </ul>}
        {objectives.length > 0 && <ul aria-label={studioName('objective')} className="mr-auto flex flex-wrap gap-x-3">
          {objectives.map(({ id, label }, index) => <li key={id} className="studio-hue" style={objectiveHue(index)}>{label}</li>)}
        </ul>}
        {primary?.result && <ul aria-label={metric === undefined ? studioName('heldOutObjective') : studioAccessibleName('metric', metric)} className="mr-auto flex flex-wrap gap-x-3">
          {tracks.map(({ result, dashed, empty }) => result && (
            <li key={result.name} className="flex items-center gap-1">
              <span aria-hidden="true" className={`w-4 border-t-2 ${dashed ? 'border-dashed' : ''}`} />
              <StudioName id={result.name} />{empty &&
                <span role="status">{studioReason('unavailable', metric ?? studioName('heldOutObjective'))}</span>}
            </li>
          ))}
        </ul>}
      </div>}
    </section>
  );
}

/** The min-to-max marks of one line's samples, one path per attempt. */
function intervalPaths(samples: PlotSample[], x: (update: number) => number, y: (value: number) => number) {
  const paths = new Map<string, string>();
  for (const { jobId, update, reading: { interval, value } } of samples) {
    paths.set(jobId, `${paths.get(jobId) ?? ''}M${x(update)},${y(interval?.min ?? value)}V${y(interval?.max ?? value)}`);
  }
  return [...paths];
}

type PlotTrackLines = { jobId?: string; lines: PlotLine[] };
type Pointed = { sample: PlotSample; element: number | undefined };

/**
 * The sample nearest the pointer over a plot, drawn as one mark and described by the app's tooltip: nearest update
 * first, then the line whose mean is nearest. The pointer is read over every drawn mark, so an extreme sample is pointed
 * anywhere on its mark.
 */
function PointedInterval({ area, tracks, x, y, color, describe }: {
  area: { left: number; right: number; top: number; bottom: number };
  tracks: PlotTrackLines[];
  x: (update: number) => number;
  y: (value: number) => number;
  color: (element: number | undefined) => { className: string; style?: CSSProperties };
  describe: (sample: PlotSample, element: number | undefined) => Parameters<typeof studioMetricSample>[0];
}) {
  const [pointed, setPointed] = useState<Pointed | null>(null);
  const point = (event: PointerEvent<SVGRectElement>) => {
    const { a, b, c, d, e, f } = event.currentTarget.ownerSVGElement!.getScreenCTM()!.inverse();
    const px = a * event.clientX + c * event.clientY + e;
    const py = b * event.clientX + d * event.clientY + f;
    let nearest: (Pointed & { dx: number; dy: number }) | null = null;
    for (const { lines } of tracks) {
      for (const { element, samples } of lines) {
        for (const sample of samples) {
          const dx = Math.abs(x(sample.update) - px);
          const dy = Math.abs(y(sample.reading.value) - py);
          if (!nearest || dx < nearest.dx || (dx === nearest.dx && dy < nearest.dy)) nearest = { sample, element, dx, dy };
        }
      }
    }
    setPointed(nearest && { sample: nearest.sample, element: nearest.element });
  };
  return (
    <>
      <rect x={area.left - trackMarkRadius} y={area.top - trackMarkRadius}
        width={area.right - area.left + 2 * trackMarkRadius} height={area.bottom - area.top + 2 * trackMarkRadius}
        fill="none" pointerEvents="all" {...appTip(pointed ? studioMetricSample(describe(pointed.sample, pointed.element)) : undefined)}
        onPointerOver={(event) => flushSync(() => point(event))} onPointerMove={point}
        onPointerLeave={() => setPointed(null)} />
      {pointed && <PointedMark pointed={pointed} x={x} y={y} color={color} />}
    </>
  );
}

function PointedMark({ pointed: { sample: { jobId, update, reading: { interval, value } }, element }, x, y, color }: {
  pointed: Pointed;
  x: (update: number) => number;
  y: (value: number) => number;
  color: (element: number | undefined) => { className: string; style?: CSSProperties };
}) {
  return (
    <g data-attempt={jobId} data-update={update} data-value={value} pointerEvents="none" {...color(element)}>
      <line x1={x(update)} x2={x(update)} y1={y(interval?.min ?? value)} y2={y(interval?.max ?? value)}
        stroke="currentColor" vectorEffect="non-scaling-stroke" />
      <circle cx={x(update)} cy={y(value)} r={2.5} fill="currentColor" />
    </g>
  );
}

function objectiveHue(index: number) {
  return { '--studio-hue': (305 + 137.508 * index) % 360 } as CSSProperties;
}

function elementHue(index: number) {
  return { '--studio-hue': (200 + 137.508 * index) % 360 } as CSSProperties;
}
