import { expect, it } from 'vitest';
import type { PlanStepView } from './planView';
import { dependencyOrder, distinguishingLabels } from './stepOrder';

const step = (id: string, label: string, sources: readonly string[] = [], group?: readonly string[]): PlanStepView => ({
  id, label, kind: 'evaluate', group, sweeps: [], runs: [], inputs: sources.map((sourceStepId) => ({ id: sourceStepId, sourceStepId })),
});

// Catches: the drawer listing a step above a step it reads, as label order does when the reader's name sorts first.
it('lists every step after each step it reads', () => {
  const steps = [step('a', 'Analysis', ['d', 'c']), step('c', 'Continuous'), step('d', 'Discrete'), step('r', 'Report', ['a', 'b']),
    step('b', 'Baseline', ['c'])];
  const order = dependencyOrder(steps, []).map(({ id }) => id);
  expect(order).toHaveLength(steps.length);
  for (const { id, inputs } of steps) {
    for (const { sourceStepId } of inputs) expect(order.indexOf(sourceStepId!)).toBeLessThan(order.indexOf(id));
  }
});

// Catches: two steps of one name under one heading reading the same in the drawer, a key telling them apart, or a
// detail repeating the group that the heading already names.
it('tells steps of one name in one group apart by what they read or what reads them', () => {
  const steps = [step('cp', 'Continuous'), step('dp', 'Discrete'), step('cs', 'Continuous'), step('ds', 'Discrete'),
    step('pulse', 'Lateral pulse', ['cp', 'dp']), step('speed', 'Peak speed', ['cs', 'ds']), step('reach', 'Reach', ['cs', 'ds']),
    step('g1', 'Grouped', [], ['Study', 'One']), step('g2', 'Grouped', [], ['Study', 'Two']), step('x1', 'Alone'), step('x2', 'Alone')];
  const distinct = distinguishingLabels(steps, []);
  const entries = steps.map(({ id, label, group }) => [...group ?? [], label, distinct.get(id)].join(' '));
  expect(new Set(entries).size).toBe(steps.length);
  expect(distinct.get('cp')).toBe('Lateral pulse');
  expect(distinct.has('g1') || distinct.has('g2')).toBe(false);
  expect(distinct.has('pulse')).toBe(false);
});
