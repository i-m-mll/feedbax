import { expect, it } from 'vitest';
import { defaultLongRunThreshold, type StudioSavedTrainRuns } from '@/generated/studioContracts';
import { removalCost } from './runRemoval';

/** A plan of one Analyze row whose result took `milliseconds`. */
function planOf(milliseconds: number) {
  const started = Date.UTC(2026, 0, 1);
  const provenance = {
    started_at: new Date(started).toISOString(), ended_at: new Date(started + milliseconds).toISOString(),
  };
  return {
    rows: [], window_map: { rows: [{ key: { variant: 'default', step: 'analyze', row: 'default' }, light: { result: { provenance } } }] },
  } as unknown as StudioSavedTrainRuns;
}

/** Catches removing and starting (`test_a_run_that_took_exactly_the_threshold_is_long`) judging one run differently. */
it('asks before removing the result of a run that took exactly the Long Run Threshold', () => {
  const costly = (milliseconds: number) => removalCost(planOf(milliseconds), () => true, defaultLongRunThreshold).costly;
  expect(costly(defaultLongRunThreshold * 1000)).toBe(true);
  expect(costly(defaultLongRunThreshold * 1000 - 1)).toBe(false);
});
