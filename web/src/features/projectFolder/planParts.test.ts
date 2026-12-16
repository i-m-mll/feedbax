import { expect, it } from 'vitest';
import type { StudioPlanStepPart, StudioPlanStructure } from '@/generated/studioContracts';
import { compiledStep, joinedReply, PlanParts, withStepCompiled } from './planParts';

const revision = '1'.padStart(64, '0');
const read = { variant: 'base', step: 'train', row: 'r' };

/** What the backend states of step `eval`: `rows`, each run with the request it makes, its two edges, and its Problem. */
function share(stated: Partial<StudioPlanStepPart> & { part: number }, rows: Readonly<Record<string, string>>, own: {
  label?: string; edges?: boolean; pending?: boolean;
} = {}): StudioPlanStructure {
  const keys = Object.keys(rows).map((row) => ({ variant: 'base', step: 'eval', row }));
  return {
    revision, rows: [], order: [{ variant: 'base', step_id: 'eval' }],
    ...own.pending ? { pending: [{ variant: 'base', step_id: 'eval' }] } : { parts: [{ variant: 'base', step_id: 'eval', ...stated }] },
    window_map: {
      variants: [],
      steps: own.label === undefined ? [] : [{ variant: 'base', step_id: 'eval', label: own.label, kind: 'evaluate', inputs: [], document_ids: {} }],
      rows: keys.map((key) => ({ key, name: key.row, label: null, coordinates: {} })),
      edges: own.edges === false ? [] : keys.flatMap((key) => [{ from_key: read, to_key: key }, { from_key: { ...read, row: 's' }, to_key: key }]),
      requests: keys.map((key) => ({ key, request_id: rows[key.row] })),
      problems: keys.map(({ row }) => ({ code: 'check_failed' as const, at: { variant: 'base', step: 'eval', row } })),
    },
  };
}

/** A window's structure of `first`, and then of what each of `events` states of the step. */
function after(first: StudioPlanStructure, ...events: StudioPlanStructure[]) {
  const parts = new PlanParts<StudioPlanStructure>();
  parts.read(first, new Map());
  const held = events.map((structure) => {
    const step = compiledStep(parts, { project_id: 'reach', step: { variant: 'base', step_id: 'eval' }, structure });
    return step && withStepCompiled(parts.read(share({ part: 1 }, {}, { pending: true }), new Map()), step);
  });
  return held.map((structure) => structure && joinedReply(structure).window_map);
}

const whole = (rows: Readonly<Record<string, string>>, label = 'Eval') =>
  joinedReply(new PlanParts<StudioPlanStructure>().read(share({ part: 9 }, rows, { label }), new Map())).window_map;

// Catches: a window that, sent only what differs, keeps a run that ended or changed, loses one that did not, or puts
// them in another order than a window that is sent everything.
it('completes a step it is sent the differing runs of to what it would be sent whole', () => {
  const first = share({ part: 1 }, { a: 'A', b: 'B', c: 'C' }, { label: 'Eval' });
  const changed = share({ part: 2, since: 1 }, { b: 'B2' });
  const added = share({ part: 3, since: 2, rows: ['d', 'c', 'b'] }, { d: 'D' });
  const renamed = share({ part: 4, since: 3 }, {}, { label: 'Renamed' });
  const sameEdges = share({ part: 5, since: 4, same_edges: ['c'] }, { c: 'C2' }, { edges: false });
  expect(after(first, changed, added, renamed, sameEdges)).toEqual([
    whole({ a: 'A', b: 'B2', c: 'C' }), whole({ d: 'D', c: 'C', b: 'B2' }), whole({ d: 'D', c: 'C', b: 'B2' }, 'Renamed'),
    whole({ d: 'D', c: 'C2', b: 'B2' }, 'Renamed'),
  ]);
});

// Catches: a run that did not change drawn again, as it is when its row is another object.
it('keeps the objects of the runs it is not sent, and of a step stated unchanged', () => {
  const first = share({ part: 1 }, { a: 'A', b: 'B' }, { label: 'Eval' });
  const [same, one] = after(first, share({ part: 1, since: 1 }, {}), share({ part: 2, since: 1 }, { b: 'B2' }));
  expect(one!.rows[0]).toBe(same!.rows[0]);
  expect(one!.rows[1]).not.toBe(same!.rows[1]);
  expect(one!.steps[0]).toBe(same!.steps[0]);
});

it('takes nothing of a step whose event completes a part it does not hold', () => {
  expect(after(share({ part: 1 }, { a: 'A' }, { label: 'Eval' }), share({ part: 4, since: 3 }, {}))).toEqual([undefined]);
});
