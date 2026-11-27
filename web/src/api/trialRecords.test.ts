import { readFileSync } from 'node:fs';
import { expect, it } from 'vitest';
import type { TrialRecord, TrialRecords } from '@/generated/studioContracts';
import { composeTrialRecords } from './jobs';

/** Records and their wire form, shared with the Service's suite, which maps the records to the same wire form. */
const { cases } = JSON.parse(readFileSync(new URL('../../../tests/fixtures/trial_replay_records.json', import.meta.url), 'utf8')) as {
  cases: { records: TrialRecord[]; wire: TrialRecords }[];
};

// Catches a reply whose shared leaves are lost, overridden or misplaced when Studio rebuilds each trial's record: a
// null, an empty object, a key only some trials have, an array that differs in one trial, a single trial.
it.each(cases.map((each, index) => [index, each] as const))('case %i composes to the records the Service sent', (_, { records, wire }) => {
  expect(composeTrialRecords(wire).trials).toEqual(records);
});

// Catches a Service that sends one path both shared and in a trial, which Studio would otherwise resolve by guessing.
it('refuses a path held both shared and by a trial', () => {
  const [{ wire }] = cases;
  const [first, ...rest] = wire.trials;
  const overlapping = { ...wire, trials: [{ ...first, inits: wire.shared.inits }, ...rest] };
  expect(() => composeTrialRecords(overlapping)).toThrow(/inits/);
});

// Catches records that copy the shared values, which multiplies a reply's memory by its trial count.
it('references the shared arrays from every record', () => {
  const { wire } = cases.find(({ records }) => records.length > 1)!;
  const [first, second] = composeTrialRecords(wire).trials;
  expect(first.timeline).toBe(second.timeline);
});
