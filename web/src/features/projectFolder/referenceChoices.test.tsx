import { expect, it } from 'vitest';
import { stepChoice } from './referenceChoices';

// Catches: an input picker offering two steps of one label in different groups under one shown name.
it('names steps of one label in different groups apart', () => {
  const fast = stepChoice({ id: 'fast', label: 'Responses', kind: 'evaluate', group: ['Study', 'Fast'] });
  const slow = stepChoice({ id: 'slow', label: 'Responses', kind: 'evaluate', group: ['Study', 'Slow'] });
  expect(fast.label).not.toBe(slow.label);
  expect(fast.id).not.toBe(slow.id);
});
