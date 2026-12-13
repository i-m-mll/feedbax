import { describe, expect, it } from 'vitest';
import type { PlanStepView } from '@/features/pipeline/planView';
import { selectStep, selectSweepGroup, emptyPipelineSelection } from '@/features/pipeline/selection';
import type { StudioSetViewModel } from '@/generated/studioContracts';
import { entryOnModel, entryOnModels, entryValues, problemsByModel, runRows } from './setReads';

/** A bank with a plain entry whose key starts with a family's, and two families, one keyed inside the other. */
const entries = { nominal: {}, kick: { over: {} }, 'kick-x': {}, 'kick-y': { over: {} } };
const values = ['nominal', 'kick-x', 'kick-left', 'kick-right', 'kick-y-up', 'kick-y-down'];
const step = {
  id: 'check',
  sweeps: [{ id: 'bank', label: 'Bank', values: values.map((id) => ({ id, label: id, valueLabel: id })) }],
  runs: values.map((value) => ({ id: `run:${value}`, label: value, values: { bank: value }, results: [] })),
} as unknown as PlanStepView;

const rows = (ids: readonly string[]) =>
  runRows(step, { kind: 'rows', stepId: 'check', runIds: ids.map((value) => `run:${value}`) }, 'bank', entries);

describe('the rows a run selection marks in a Set used across runs', () => {
  it('puts the family a member run belongs to in scope, never a plain entry that shares its prefix', () => {
    expect(rows(['kick-left']).scope).toEqual({ entry: 'kick', member: 'kick-left' });
    expect(rows(['kick-x']).scope).toEqual({ entry: 'kick-x' });
    expect(rows(['kick-y-up']).scope).toEqual({ entry: 'kick-y', member: 'kick-y-up' });
  });

  it('puts the family in scope for runs of several of its members, and none for runs of several entries', () => {
    expect(rows(['kick-left', 'kick-right']).scope).toEqual({ entry: 'kick' });
    const mixed = rows(['nominal', 'kick-left']);
    expect(mixed.scope).toBeUndefined();
    expect([...mixed.entries].sort()).toEqual(['kick', 'nominal']);
  });

  it('marks no row for a step selected whole', () => {
    const whole = runRows(step, selectStep(emptyPipelineSelection, 'check').selection, 'bank', entries);
    expect(whole.entries.size).toBe(0);
    expect(whole.scope).toBeUndefined();
  });

  it('selects every run of a row, which gives that row back', () => {
    for (const entry of Object.keys(entries)) {
      const selected = selectSweepGroup('check', [{ sweepId: 'bank', valueIds: entryValues(step, 'bank', entries, entry) }]).selection;
      expect(runRows(step, selected, 'bank', entries).scope).toEqual({ entry });
    }
  });
});

/** A Set drawn on a step that reads a Model and a document based on it: the entry's Problems differ by Model. */
const drawn: readonly StudioSetViewModel[] = [
  { document: 'reach', label: 'Reach model', entries: [{ key: 'tuned', label: 'Tuned', problems: ['The family is empty.', 'No such part.'], changes: [] }] },
  { document: 'based', label: 'Based model', entries: [{ key: 'tuned', label: 'Tuned', problems: ['The family is empty.'], changes: [{ name: 'Gain', mark: 'changed' }] }] },
] as unknown as StudioSetViewModel[];

describe('a Set entry on each Model a step reads', () => {
  it('gives the entry as each Model has it, and the one on the shown Model for the Model view', () => {
    expect(entryOnModels(drawn, 'tuned').map(({ label }) => label)).toEqual(['Reach model', 'Based model']);
    expect(entryOnModel(drawn, 'tuned', 'based')?.changes).toHaveLength(1);
    expect(entryOnModel(drawn, 'tuned', 'reach')?.changes).toHaveLength(0);
    expect(entryOnModel(drawn.slice(1), 'tuned', 'reach')?.changes).toHaveLength(1);
  });

  it('states a Problem every Model gives once and another under the Model it is about', () => {
    expect(problemsByModel(entryOnModels(drawn, 'tuned'))).toEqual({
      every: ['The family is empty.'], models: [{ label: 'Reach model', problems: ['No such part.'] }],
    });
  });
});
