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

/** The saved revision's run of a drawn run's key, once that revision's step is known: `runOnceKnown`. */
export type HeldRun = (drawn: StudioSavedTrainKey) => Promise<StudioSavedTrainKey | undefined>;

/** Runs a gesture once the saved revision's plan is drawn and `step` has compiled in it, as `SavedPlan.whenCurrent`. */
export type WhenStepKnown = (gesture: () => void, step: string) => void;

/**
 * The run an edit made on `drawn` applies to: once the saved revision's step is known, that revision's run with the
 * same key, or none when it has no such run, so nothing is applied to a neighbouring run. `runs` gives the runs the
 * saved revision's plan names for a step, read when the gesture runs.
 */
export function runOnceKnown(
  whenKnown: WhenStepKnown, runs: (step: string) => readonly StudioSavedTrainKey[], drawn: StudioSavedTrainKey,
): Promise<StudioSavedTrainKey | undefined> {
  return new Promise((resolve) => whenKnown(() => resolve(runs(drawn.step).find((run) =>
    run.variant === drawn.variant && run.step === drawn.step && run.row === drawn.row)), drawn.step));
}

/**
 * The run a control keyed on a run edits: the named run, or while it is pending the drawn one, whose edit waits for
 * `runOnceKnown`. A pending run leaves the control enabled.
 */
export function editedRun(named: NamedRun, drawn: StudioSavedTrainKey | undefined): StudioSavedTrainKey | undefined {
  return named === pendingRun ? drawn : named;
}
