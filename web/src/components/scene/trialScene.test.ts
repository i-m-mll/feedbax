import { describe, expect, it } from 'vitest';
import type { ModelAddress, TrialMean, TrialRecord } from '@/generated/studioContracts';
import { addressKey } from '@/features/projectFolder/model/modelGraph';
import { meanInitialPose, mechanismGroups, recordedTracks } from './trialScene';

/** A hand moving one unit in x per state frame, through a fixed epoch, an Until epoch ended at `outcome`, and Rest. */
const record = (outcome: 2 | 3): TrialRecord => ({
  id: 'trial:0', inits: {}, inputs: {}, present: {}, variables: {}, variable_defined: {},
  timeline: [
    { epoch: 'hold', start: 0, end: 2, outcome: 1 },
    { epoch: 'reach', start: 2, end: 5, outcome },
    { epoch: 'rest', start: 5, end: 8, outcome: 1 },
  ],
  states: { hand: { frame: 'world', units: 'm', samples: Array.from({ length: 9 }, (_, frame) => [frame, 0]) } },
});

describe('recordedTracks', () => {
  // Catches a mark one frame off the step where the epoch ended, a limit drawn as a condition, a mark on an epoch that
  // ended at its length, a mark on a trial beside the picked one, and a mark ahead of the playhead under Trails.
  it('marks where each Until epoch of the picked trial ended, and how', () => {
    expect(recordedTracks(record(2), 0, false, true)[0].ended).toEqual([{ point: [5, 0], toward: [6, 0], by: 'condition' }]);
    expect(recordedTracks(record(3), 0, false, true)[0].ended).toEqual([{ point: [5, 0], toward: [6, 0], by: 'limit' }]);
    expect(recordedTracks(record(2), 0, false, false)[0].ended).toEqual([]);
    expect(recordedTracks(record(2), 4, true, true)[0].ended).toEqual([]);
    expect(recordedTracks(record(2), 5, true, true)[0].ended).toEqual([{ point: [5, 0], toward: [6, 0], by: 'condition' }]);
  });
});

describe('meanInitialPose', () => {
  const trial = (id: string, qpos: number[] | undefined): TrialRecord => ({
    id, inits: { 'arm/skeleton/qpos': [7, 7] }, inputs: {}, present: {}, variables: {}, variable_defined: {}, timeline: [],
    ...qpos && { configurations: { 'arm/skeleton/qpos': [qpos, [99, 99]] } },
  });
  const mean = (trials: string[]) => ({
    selection: {}, shelf: { times: [], epochs: [], signals: {}, terms: {} },
    conditions: [{ values: {}, span: null, time: [], states: {}, epochs: [],
      trials: Object.fromEntries(trials.map((id) => [id, { origin: 0 }])) }],
  }) as unknown as TrialMean;
  // Catches a Mean under-layer drawn from one trial's start, from a later frame, from trials outside the conditions
  // shown, or from the Task's inits for a state no trial retained.
  it('averages the reset samples the shown trials retained, and holds nothing for a state none retained', () => {
    const records = [trial('a', [0, 1]), trial('b', [1, 3]), trial('hidden', [9, 9])];
    expect(meanInitialPose(mean(['a', 'b']), records)).toEqual({ 'arm/skeleton/qpos': [0.5, 2] });
    expect(meanInitialPose(mean(['a', 'b']), [trial('a', undefined), trial('b', undefined)])).toEqual({});
  });
});

describe('mechanismGroups', () => {
  const component = (id: string, composites: string[] = []): ModelAddress => ({ composites, element: { kind: 'component', id } });
  const drawn = component('hand');
  const undrawn = component('arm', ['limb']);
  // Catches an element with no geometry left out of the drawer, its diagnostic put on another element's row (the first
  // drawn mechanism's, as before), and a drawn element given a diagnostic it does not have.
  it('lists every element, and only the undrawn one carries its diagnostic', () => {
    const groups = mechanismGroups({
      document_id: 'model',
      elements: [
        { address: drawn, name: 'Hand' },
        { address: undrawn, name: 'Arm', diagnostic: { kind: 'state_not_retained', message: 'Needs Arm angles' } },
      ],
      frame: { geometry: { [addressKey(drawn)]: { kind: 'point', point: drawn, position: [1, 2] } } },
    }, (diagnostic) => diagnostic.kind === 'state_not_retained' ? diagnostic.message : undefined);
    expect(groups.map(({ name, elements, problem }) => ({ name, drawn: elements.length > 0, problem }))).toEqual([
      { name: 'Hand', drawn: true, problem: undefined },
      { name: 'Arm', drawn: false, problem: 'Needs Arm angles' },
    ]);
  });
});
