import { expect, it } from 'vitest';
import type { Project } from '@/generated/studioContracts';
import { planOf, sharesOf, type ShownShare } from './planShares';
import { stepAddressId } from './planSteps';
import { PlanViews, projectWindowPlan } from './projectWindowPlan';
import { planWithKeptResults, type ShownPlan } from './shownPlan';

const steps = ['train', 'other', 'evaluate'] as const;
const key = (step: string, row = 'a') => ({ variant: 'base', step, row });
const project: Project = { steps: Object.fromEntries(steps.map((step) =>
  [step, { kind: step === 'evaluate' ? 'evaluate' : 'train', label: step, base: { inline: {} } }])) };
const names = { base: { documents: {}, steps: Object.fromEntries(steps.map((step) => [step, step])) } };

/** Two Trains and an Evaluate of two runs, the first waiting on `train`'s run, with each step's status or unread. */
function plan(revision: string, status?: 'not_run' | 'succeeded'): ShownPlan {
  return { revision, rows: [], window_map: {
    variants: [{ id: 'base', label: 'Base' }],
    steps: steps.map((step_id) => ({ variant: 'base', step_id, label: step_id, kind: step_id === 'evaluate' ? 'evaluate' : 'train', document_ids: {},
      inputs: step_id === 'evaluate' ? [{ id: 'subject', source_step_id: 'train', subset: null }] : [], status_counts: {} })),
    rows: [key('train'), key('other'), key('evaluate'), key('evaluate', 'b')].map((run) =>
      ({ key: run, name: run.row, label: null, coordinates: {}, ...status && { status, on_run: 'submit' as const } })) as NonNullable<ShownPlan['window_map']>['rows'],
    edges: [{ from_key: key('train'), to_key: key('evaluate') }],
    problems: [{ code: 'blocked_input', detail: '', at: { variant: 'base', step: 'evaluate', row: 'a' }, blocked_by: key('train') }],
    requests: [key('train'), key('other'), key('evaluate'), key('evaluate', 'b')].map((run) => ({ key: run, request_id: run.step + run.row })),
  } };
}

const changed = (from: ShownPlan, step: string, change: (share: ShownShare) => ShownShare) => {
  const { header, steps: shares } = sharesOf(from);
  const id = stepAddressId('base', step);
  return planOf(from.revision, { header, steps: new Map(shares).set(id, change(shares.get(id)!)) });
};

// Catches: a step drawn from its own share alone, which keeps the name another step's run had before an edit.
it('draws a step again when a run it names is renamed, and keeps the view of every step that reads nothing of it', () => {
  const views = new PlanViews();
  const draw = (shown: ShownPlan) => new Map(projectWindowPlan(project, names, shown, 'base', views).steps.map((step) => [step.id, step]));
  const first = plan('1', 'not_run');
  const before = draw(first);
  const after = draw(changed(first, 'train', (share) =>
    ({ ...share, map: { ...share.map, rows: share.map.rows.map((row) => ({ ...row, name: 'renamed' })) } })));
  const [waiting, free] = after.get('evaluate')!.runs;
  expect(waiting.blockedBy?.label).toContain('renamed');
  expect(before.get('evaluate')!.runs[0].blockedBy?.label).not.toContain('renamed');
  expect(free).toBe(before.get('evaluate')!.runs[1]);
  expect(after.get('other')).toBe(before.get('other'));
});

// Catches: while an edit is checked, every run drawn again from a copy of the results it had.
it('keeps the results a step had as they were until an edit changes it or a step it reads', () => {
  const [structure, runs] = [plan('1'), plan('1', 'succeeded')];
  const kept = (next: ShownPlan) => sharesOf(planWithKeptResults(next, { runs, structure })).steps;
  const id = (step: string) => stepAddressId('base', step);
  const same = planOf('2', sharesOf(structure));
  for (const step of steps) expect(kept(same).get(id(step))).toBe(sharesOf(runs).steps.get(id(step)));
  const other = changed(same, 'train', (share) => ({ ...share, map: { ...share.map, requests: [{ key: key('train'), request_id: 'another' }] } }));
  const after = kept(other);
  expect(after.get(id('other'))).toBe(sharesOf(runs).steps.get(id('other')));
  expect(after.get(id('train'))!.map.rows[0].status).toBeUndefined();
  expect(after.get(id('evaluate'))!.map.rows.map(({ status }) => status)).toEqual(['succeeded', 'succeeded']);
});

// Catches: a step an Undo removed, still held from the revision before, drawn with names that no longer hold it.
it('draws only the steps the saved revision names', () => {
  const removed = { base: { documents: {}, steps: { train: 'train', evaluate: 'evaluate' } } };
  const drawn = projectWindowPlan(project, removed, plan('1', 'not_run'), 'base').steps.map(({ id }) => id);
  expect(drawn).toEqual(['train', 'evaluate']);
});
