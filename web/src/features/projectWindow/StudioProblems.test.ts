import { describe, expect, it } from 'vitest';
import type { Refusal } from '@/generated/studioContracts';
import { studioRunReason } from '@/components/activity/studioVocabulary';
import { problemEntries, scopedProblems } from './StudioProblems';

const missing = (step: string, row: string): Refusal => ({
  code: 'missing_package', detail: '', package: 'rlrmp3',
  at: { variant: 'default', step, row, path: `payload.operations.${step}.operation` },
});

const project: Refusal = { code: 'package_unavailable', detail: 'Package rlrmp3 failed to import.', package: 'rlrmp3' };

describe('problemEntries', () => {
  it('lists an unavailable package once for the project, with why, however many runs need it', () => {
    const entries = problemEntries([missing('hold', 'default'), missing('reach', 'default'), project, missing('reach', 'b')]);
    expect(entries).toEqual([{ problem: project, runs: 3 }]);
  });

  it("lists a step's package Problem as the project's when only that step is shown", () => {
    const shown = scopedProblems([project, missing('hold', 'default'), missing('reach', 'default')], ({ at }) => at?.step === 'hold');
    expect(problemEntries(shown)).toEqual([{ problem: project, runs: 1 }]);
  });
});

describe("a run's Problem", () => {
  // Catches a row reading a sentence the record does not carry, as every Problem did when each arrived as `cannot_run`.
  it('says what its code states, from its parameters', () => {
    const notKept: Refusal = {
      code: 'input_not_kept', step: 'Hold', output: 'Speeds', at: { variant: 'default', step: 'train', row: 'r0', path: '/inputs/speeds' },
    };
    const reason = studioRunReason({ problems: [notKept] });
    expect(reason).toContain('Hold');
    expect(reason).toContain('Speeds');
    expect(reason).not.toContain('undefined');
  });
});

describe('a change without values', () => {
  // Catches the row reading a request path such as `inputs.target` where Studio names the input.
  it('is named by its place and shows no path', () => {
    const reason = studioRunReason({ change: { path: 'inputs.target', place: { part: 'input', role: 'target' } } });
    expect(reason).not.toContain('inputs.');
  });
});
