import { describe, expect, it } from 'vitest';
import type { StudioProjectWindowMapProblem } from '@/generated/studioContracts';
import { problemEntries, scopedProblems } from './StudioProblems';

const missing = (step: string, row: string): StudioProjectWindowMapProblem => ({
  code: 'missing_package', path: `payload.operations.${step}.operation`, detail: '',
  variant: 'default', step, row, place: null, package: 'rlrmp3',
});

const project: StudioProjectWindowMapProblem = {
  ...missing('hold', 'default'), code: 'package_unavailable', path: '', detail: 'Package rlrmp3 failed to import.',
  variant: null, step: null, row: null,
};

describe('problemEntries', () => {
  it('lists an unavailable package once for the project, with why, however many runs need it', () => {
    const entries = problemEntries([missing('hold', 'default'), missing('reach', 'default'), project, missing('reach', 'b')]);
    expect(entries).toEqual([{ problem: project, runs: 3 }]);
  });

  it("lists a step's package Problem as the project's when only that step is shown", () => {
    const shown = scopedProblems([project, missing('hold', 'default'), missing('reach', 'default')], ({ step }) => step === 'hold');
    expect(problemEntries(shown)).toEqual([{ problem: project, runs: 1 }]);
  });
});
