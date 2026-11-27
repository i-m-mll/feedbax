import { describe, expect, it } from 'vitest';
import { sequenceValue } from './StudioTrainAuthoringForm';

describe('a sequence typed in a Train settings field', () => {
  it('is stored as a list of numbers when it is a list, bracketed or not', () => {
    expect(sequenceValue('[0.5, 1, 2e-3]')).toEqual([0.5, 1, 0.002]);
    expect(sequenceValue(' 3,4 ')).toEqual([3, 4]);
  });

  it('is sent as its rule text, not split at its commas or expanded', () => {
    expect(sequenceValue(' geomspace(0.02, 1, 14) ')).toBe('geomspace(0.02, 1, 14)');
    expect(sequenceValue('[1, x]')).toBe('[1, x]');
  });
});
