import { describe, expect, it } from 'vitest';
import { editedRun, namedRunOf, pendingRun, runOnceKnown } from './namedRun';

const row = { key: { variant: 'default', step: 'train', row: 'default' } };

describe('namedRunOf', () => {
  it('is pending, not absent, while the shown plan is of another revision', () => {
    expect(namedRunOf(row, false, false)).toBe(pendingRun);
    expect(namedRunOf(undefined, false, false)).toBe(pendingRun);
  });
  it('is pending, not absent, while the step is pending in the saved revision\'s plan', () => {
    expect(namedRunOf(undefined, true, true)).toBe(pendingRun);
  });
  it('is the row\'s run, or none, once the step has compiled in the saved revision\'s plan', () => {
    expect(namedRunOf(row, true, false)).toEqual(row.key);
    expect(namedRunOf(undefined, true, false)).toBeUndefined();
  });
});

describe('an edit on a pending run', () => {
  const drawn = row.key;
  /** A plan whose step is pending until `arrive` is called with the runs the saved revision names. */
  function pendingPlan() {
    const held: (() => void)[] = [];
    let named: readonly (typeof drawn)[] | undefined;
    return {
      whenKnown: (gesture: () => void) => { if (named) gesture(); else held.push(gesture); },
      runs: () => named ?? [],
      arrive(runs: readonly (typeof drawn)[]) {
        named = runs;
        held.splice(0).forEach((gesture) => gesture());
      },
    };
  }

  it('leaves the control enabled on the drawn run', () => {
    expect(editedRun(pendingRun, drawn)).toEqual(drawn);
    expect(editedRun(pendingRun, undefined)).toBeUndefined();
  });
  it('is applied once, after the step arrives, to the run the saved revision names', async () => {
    const plan = pendingPlan();
    const applied: unknown[] = [];
    const edit = runOnceKnown(plan.whenKnown, plan.runs, drawn).then((run) => { applied.push(run); });
    await Promise.resolve();
    expect(applied).toEqual([]);
    plan.arrive([{ ...drawn, row: 'other' }, drawn]);
    await edit;
    expect(applied).toEqual([drawn]);
  });
  it('is applied to no run when the saved revision has none of its key', async () => {
    const plan = pendingPlan();
    const edit = runOnceKnown(plan.whenKnown, plan.runs, drawn);
    plan.arrive([{ ...drawn, row: 'other' }]);
    expect(await edit).toBeUndefined();
  });
});
