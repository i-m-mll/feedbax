import type { StudioSavedTrainKey } from '@/generated/studioContracts';

/** Stands for a run the saved revision's own plan has yet to name: that plan is still to be read, or the run's step to compile. */
export const pendingRun = 'pending';

/**
 * The run a view is of, as the saved revision's own plan names it: the run, no run, or `pendingRun`. Work keyed on the
 * run waits while it is pending, and a command that needs it is not enabled.
 */
export type NamedRun = StudioSavedTrainKey | undefined | typeof pendingRun;

/** The run `row` names, if the plan it was read from is the saved revision's (`current`) and its step has compiled there. */
export function namedRunOf(row: { key: StudioSavedTrainKey } | undefined, current: boolean, stepPending: boolean): NamedRun {
  return !current || stepPending ? pendingRun : row?.key;
}

/** `run` when it is known: a reader that treats a pending run as none says so by calling this. */
export function knownRun(run: NamedRun): StudioSavedTrainKey | undefined {
  return run === pendingRun ? undefined : run;
}
