import { createContext } from 'react';
import type { EvaluationRow, ShownPlan } from './shownPlan';
import { studioUnit } from '@/components/activity/studioVocabulary';
import type { TimeUnit } from '@/components/timeline/timeText';
import type { FigureProduct } from '@/generated/studioContracts';

/** The recorded run whose trials the clock shows: the job of the Evaluate result they were read from. */
export interface ClockRun {
  readonly job_id: string;
}

/**
 * What a figure draws from the window's clock: the time and its setter; the epoch the time is measured from (null: the
 * trial's start); the Step the shown trial is on; the recorded run the clock shows trials of; the trial picked among
 * them and whether it is shown alone or among all; and how a trial is picked.
 */
export interface FigureClock {
  readonly time: number;
  readonly setTime: (time: number) => void;
  readonly epoch: string | null;
  readonly step: number | undefined;
  readonly run: ClockRun | undefined;
  readonly picked: { readonly trial: string; readonly kind: 'one' | 'all' } | undefined;
  readonly pickTrial: (trial: string) => void;
}

/** The jobs that made the data a figure was drawn from, as the Service states them beside the figure's result. */
export type DrawnFrom = readonly string[];

/** The window's clock as figures read it, and where a shown figure declares the jobs its data was drawn from. */
export const FigureClockContext = createContext<{
  readonly clock?: FigureClock;
  readonly declare?: (drawnFrom: DrawnFrom | undefined) => void;
}>({});

/**
 * The saved evaluation whose current or previous result a figure was drawn from, when it was drawn from exactly one;
 * aliases that project the same job are one evaluation.
 */
export function declaredEvaluation(projection: ShownPlan | undefined, drawnFrom: DrawnFrom | undefined) {
  if (!drawnFrom) return undefined;
  const declared = new Set(drawnFrom);
  const named = projection?.window_map?.evaluations?.filter(({ result, previous }) =>
    !!result && declared.has(result.job_id) || !!previous && declared.has(previous.job_id)) ?? [];
  const byJob = new Map(named.map((row) => [(row.result ?? row.previous)!.job_id, row]));
  return byJob.size === 1 ? named[0] : undefined;
}

/** The clock's run for a saved evaluation: the job of the result its trials are drawn from. */
export const clockRun = (evaluation: EvaluationRow | undefined): ClockRun | undefined => {
  const result = evaluation?.result ?? evaluation?.previous;
  return result ? { job_id: result.job_id } : undefined;
};

/** Whether the clock shows trials of a job the figure was drawn from, whose trials it may then mark. */
export const marksTrials = (drawnFrom: DrawnFrom, clock: FigureClock | undefined) =>
  !!clock?.run && drawnFrom.includes(clock.run.job_id);

/** A panel the playhead is drawn in: one whose x is the clock's time, measured from the clock's epoch. */
export interface TimePanel {
  readonly x: string;
  readonly y: string;
}

/** The panels of `figure` whose x is the recorded trial's time from `epoch` (null: the trial's start). */
export function timePanels(figure: FigureProduct, epoch: string | null): TimePanel[] {
  return Object.values(figure.layout.meta.panels).flatMap(({ x_axis, y_axis, z_axis, time }) =>
    !z_axis && time && (time.zero_epoch ?? null) === epoch ? [{ x: x_axis, y: y_axis }] : []);
}

/** Plotly's layout attribute for an axis a trace names: `x` is `xaxis`, `y2` is `yaxis2`. */
export const axisAttribute = (axis: string) => `${axis[0]}axis${axis.slice(1)}`;

type Fields = Record<string, unknown>;

const typedArrays = {
  f8: Float64Array, f4: Float32Array, i4: Int32Array, u4: Uint32Array, i2: Int16Array, u2: Uint16Array, i1: Int8Array, u1: Uint8Array,
} as const;

/** Values Plotly reads: a list, or a typed array written as its dtype and base64 bytes. */
function numbers(values: unknown): ArrayLike<unknown> | undefined {
  if (Array.isArray(values)) return values;
  if (!values || typeof values !== 'object' || !('bdata' in values) || !('dtype' in values)) return undefined;
  const { dtype, bdata } = values as { dtype: keyof typeof typedArrays; bdata: string };
  const bytes = Uint8Array.from(atob(bdata), (char) => char.charCodeAt(0));
  return new typedArrays[dtype](bytes.buffer);
}

const scaled = (values: unknown, per: number) => {
  const read = numbers(values);
  return read ? Array.from(read, (value) => typeof value === 'number' ? value / per : value) : values;
};

/**
 * `figure` with its time axes read in `unit` under the Step `step`: in steps, every value on a time axis (its traces'
 * x, its rules and spans, its range) is divided by the Step, and the axis's inferred title names steps. Without a Step,
 * or in seconds, it is the figure as the Service rendered it.
 */
export function figureInUnit(figure: FigureProduct, unit: TimeUnit, step: number | undefined): FigureProduct {
  if (unit !== 'steps' || !step) return figure;
  const panels = Object.values(figure.layout.meta.panels).filter(({ time, z_axis }) => time && !z_axis);
  if (!panels.length) return figure;
  const axes = new Set(panels.map(({ x_axis }) => x_axis));
  const layout: Fields = { ...figure.layout };
  for (const { x_axis, time_title } of panels) {
    const attribute = axisAttribute(x_axis);
    const axis = layout[attribute] as Fields | undefined;
    const title = axis?.title as Fields | undefined;
    layout[attribute] = {
      ...axis,
      ...axis?.range !== undefined && { range: scaled(axis.range, step) },
      ...time_title && { title: { ...title, text: `${time_title} (${studioUnit('steps')})` } },
    };
  }
  const shapes = layout.shapes as Fields[] | undefined;
  if (shapes) {
    layout.shapes = shapes.map((shape) => axes.has(shape.xref as string)
      ? { ...shape, x0: (shape.x0 as number) / step, x1: (shape.x1 as number) / step } : shape);
  }
  return {
    ...figure,
    data: figure.data.map((trace) => axes.has(String(trace.xaxis ?? 'x')) ? { ...trace, x: scaled(trace.x, step) } : trace),
    layout: layout as FigureProduct['layout'],
  };
}

/** The trial a trace draws, when it is one trial's trace. */
export function traceTrial(figure: FigureProduct, index: number): string | undefined {
  const trial = figure.data[index]?.meta.group.trial;
  return trial === undefined || trial === null ? undefined : String(trial);
}

/**
 * The traces as Plotly draws them: a trial is picked on the clock or by a click on its trace, so a per-trial trace has
 * no legend entry and no hover label, which for many trials would cover the plot. A per-trial trace whose legend entry
 * the Service shows stands for a category, such as a line dash, so its entry moves to an empty trace after the others,
 * which the clock never hides.
 */
export function plottedTraces(figure: FigureProduct) {
  const trials = figure.data.flatMap((trace, index) => traceTrial(figure, index) === undefined ? [] : [trace]);
  const entries = trials.filter((trace) => trace.showlegend === true).map((trace) => ({
    type: trace.type, mode: trace.mode, line: trace.line, name: trace.name, legendgroup: trace.legendgroup,
    xaxis: trace.xaxis, yaxis: trace.yaxis, scene: trace.scene, showlegend: true, hoverinfo: 'skip',
    ...Object.fromEntries(['x', 'y', 'z'].filter((axis) => axis in trace).map((axis) => [axis, [null]])),
    meta: { ...trace.meta, group: {} },
  }));
  return [
    ...figure.data.map((trace, index) =>
      traceTrial(figure, index) === undefined ? trace : { ...trace, showlegend: false, hoverinfo: 'none' }),
    ...entries,
  ];
}

/** Plotly's restyle of every per-trial trace: whether it is drawn, its line width and its opacity. */
export interface TrialRestyle {
  readonly traces: number[];
  readonly update: { visible: unknown[]; 'line.width': number[]; opacity: number[] };
}

const baseWidth = 2;

/**
 * How the per-trial traces are drawn for the clock: under One the picked trial alone, under All every trial thin and
 * the picked one heavier; as authored when the clock shows no trial of a job the figure was drawn from.
 */
export function trialRestyle(
  figure: FigureProduct, drawnFrom: DrawnFrom, clock: FigureClock | undefined,
): TrialRestyle | undefined {
  const traces = figure.data.flatMap((_, index) => traceTrial(figure, index) === undefined ? [] : [index]);
  if (!traces.length) return undefined;
  const marked = marksTrials(drawnFrom, clock) ? clock!.picked : undefined;
  const update: TrialRestyle['update'] = { visible: [], 'line.width': [], opacity: [] };
  for (const index of traces) {
    const trace = figure.data[index];
    const width = (trace.line as { width?: number } | undefined)?.width ?? baseWidth;
    const opacity = typeof trace.opacity === 'number' ? trace.opacity : 1;
    const picked = traceTrial(figure, index) === marked?.trial;
    update.visible.push(marked?.kind === 'one' ? picked : trace.visible ?? true);
    update['line.width'].push(marked?.kind === 'all' ? picked ? width * 1.75 : width * 0.5 : width);
    update.opacity.push(marked?.kind === 'all' && !picked ? opacity * 0.35 : opacity);
  }
  return { traces, update };
}
