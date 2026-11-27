import { createContext, useContext } from 'react';
import { studioUnit } from '@/components/activity/studioVocabulary';

/** The unit a read-only time is shown in: seconds, or steps of the Model's Step. */
export type TimeUnit = 'second' | 'steps';

/** The window's unit for every read-only time. */
export const TimeUnitContext = createContext<TimeUnit>('second');

export const useTimeUnit = () => useContext(TimeUnitContext);

export interface TimeTextOptions {
  /** The spacing of a column of times, such as ticks or a scrubber's frames: seconds show its decimals, kept when zero. */
  readonly grid?: number;
  /** The number alone, as on a tick after the first. */
  readonly bare?: boolean;
}

const decimals = (spacing: number) => Math.max(0, -Math.floor(Math.log10(spacing) + 1e-9));

function secondsText(seconds: number, step: number | undefined, grid: number | undefined) {
  if (grid) return seconds.toFixed(decimals(grid));
  return String(step ? Number(seconds.toFixed(decimals(step))) : Number(seconds.toPrecision(3)));
}

/**
 * `seconds` as `unit` reads it under the Model's `step`: `0.2 s`, or `20 st`. In seconds it shows the Step's decimals,
 * or three significant digits without a Step. A time has steps only under a Step, so without one it reads seconds.
 */
export function timeText(seconds: number, step: number | undefined, unit: TimeUnit, { grid, bare }: TimeTextOptions = {}) {
  const steps = unit === 'steps' && step !== undefined;
  const number = steps ? String(Math.round(seconds / step)) : secondsText(seconds, step, grid);
  return bare ? number : `${number} ${studioUnit(steps ? 'steps' : 'second')}`;
}
