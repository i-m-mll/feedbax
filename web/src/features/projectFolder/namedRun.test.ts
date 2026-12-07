import { describe, expect, it } from 'vitest';
import { namedRunOf, pendingRun } from './namedRun';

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
