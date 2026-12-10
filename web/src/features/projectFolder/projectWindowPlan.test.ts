import { expect, it } from 'vitest';
import type { Project, StudioProjectWindowMapRow, StudioSavedTrainRuns } from '@/generated/studioContracts';
import { layoutPipelineMap } from '@/components/pipeline/pipelineMapLayout';
import { mapInputRows } from '@/components/pipeline/mapInputRows';
import type { PlanStepView } from '@/features/pipeline/planView';
import { projectWindowPlan, savedRunId, withAuthoredSteps } from './projectWindowPlan';
import { withEvaluationDetails } from './shownPlan';

it('counts a step\'s chosen runs only, so a step whose chosen runs all succeeded reads as done', () => {
  const row = (name: string, status: StudioProjectWindowMapRow['status']): StudioProjectWindowMapRow => ({
    key: { variant: 'base', step: 'evaluate', row: name }, name, label: name, status, on_run: 'settled', coordinates: {},
  });
  const project: Project = { steps: { evaluate: { kind: 'evaluate', label: 'Evaluate', base: { inline: {} } } } };
  const saved: StudioSavedTrainRuns = {
    revision: '0'.repeat(64), host_answered: true, rows: [],
    window_map: {
      variants: [{ id: 'base', label: 'Base' }],
      steps: [{ variant: 'base', step_id: 'evaluate', label: 'Evaluate', kind: 'evaluate', document_ids: {}, inputs: [],
        status_counts: { succeeded: 2, not_chosen: 1 } }],
      rows: [row('a', 'succeeded'), row('b', 'not_chosen'), row('c', 'succeeded')],
      edges: [],
      problems: [],
    },
  };
  const names = { documents: {}, steps: { evaluate: 'Evaluate' }, elements: {} };
  const [step] = projectWindowPlan(project, { base: names }, saved, 'base').steps;
  expect(step.runs.map(({ state }) => state)).toEqual(['succeeded', 'not_chosen', 'succeeded']);
  expect(step.statusCounts).toEqual({ succeeded: 2 });
});

// Catches: an Evaluate's run reading the wrong result, or its attempt's times in the wrong unit.
it('records an Evaluate run\'s size and attempt times from its standing, and its trials and replicates once its detail is read', () => {
  const key = { variant: 'base', step: 'evaluate', row: 'default' };
  const project: Project = { steps: { evaluate: { kind: 'evaluate', label: 'Evaluate', base: { inline: {} } } } };
  const trials = 3;
  const saved: StudioSavedTrainRuns = {
    revision: '0'.repeat(64), host_answered: true, rows: [],
    window_map: {
      variants: [{ id: 'base', label: 'Base' }],
      steps: [{ variant: 'base', step_id: 'evaluate', label: 'Evaluate', kind: 'evaluate', document_ids: {}, inputs: [],
        status_counts: { succeeded: 1 } }],
      rows: [{ key, name: 'default', label: 'default', status: 'succeeded', on_run: 'settled', coordinates: {} }],
      edges: [], problems: [],
      evaluations: [{ key, request_id: 'r', status: 'succeeded', reason: null, can_run: true, trials, result: {
        job_id: 'j', receipt: { manifest_id: 'm', manifest_sha256: 'a'.repeat(64) }, size_bytes: 2048,
        provenance: { feedbax_commit: 'c', feedbax_dirty: false, lock_sha256: null, platform: 'darwin',
          started_at: '2026-11-27T10:00:00Z', ended_at: '2026-11-27T10:01:30Z' },
      } }],
    },
  };
  const names = { documents: {}, steps: { evaluate: 'Evaluate' }, elements: {} };
  const standing = projectWindowPlan(project, { base: names }, saved, 'base').steps[0].runs[0];
  expect(standing.record).toMatchObject({ trials: undefined, replicates: undefined, sizeBytes: 2048 });
  const detailed = withEvaluationDetails(saved, new Map([[savedRunId(key), { key, result: { trials, replicates: 4, checkpoint_source: null } }]]));
  const [run] = projectWindowPlan(project, { base: names }, detailed, 'base').steps[0].runs;
  expect(run.record).toEqual({ trials: 3, replicates: 4, sizeBytes: 2048,
    span: { startMs: Date.UTC(2026, 10, 27, 10), endMs: Date.UTC(2026, 10, 27, 10, 1, 30) } });
});

// Catches: a removed wire still drawn from its old runs, and an edit that redraws a wire it did not change, which the
// plan read from a variant rather than the file.
it('draws the connections an edit changed from the files, and every other one from the last plan', () => {
  const project = (compared: string[]): Project => ({ steps: {
    ...Object.fromEntries(['a', 'b'].map((id) => [id, { kind: 'train', label: id, base: { inline: {} } }])),
    compare: { kind: 'evaluate', label: 'Compare', base: { inline: {} },
      inputs: { subject: compared.map((step) => ({ step, checkpoint: 'last' })) } },
    vary: { kind: 'evaluate', label: 'Vary', base: { inline: {} }, inputs: { subject: { step: 'a', checkpoint: 'last' } } },
  } });
  const step = (id: string, kind: PlanStepView['kind'], inputs: PlanStepView['inputs']): PlanStepView =>
    ({ id, label: id, kind, inputs, sweeps: [], runs: [] });
  const plan = {
    steps: [
      step('a', 'train', []), step('b', 'train', []),
      step('compare', 'evaluate', ['a', 'b'].map((sourceStepId, index) => {
        const id = `subject.${index}`;
        return { id, sourceStepId };
      })),
      step('vary', 'evaluate', [{ id: 'subject', sourceStepId: 'b' }]),
    ],
    edges: [['a', 'compare'], ['b', 'compare'], ['b', 'vary']].map(([from, to]) =>
      ({ from: { stepId: from, runId: from }, to: { stepId: to, runId: to } })),
  };
  const wires = (compared: string[]) =>
    layoutPipelineMap(withAuthoredSteps(plan, project(['a', 'b']), { project: project(compared) }))
      .edges.map(({ from, to }) => `${from} to ${to}`).sort();
  expect(wires(['a', 'b'])).toEqual(['a to compare', 'b to compare', 'b to vary']);
  expect(wires(['a'])).toEqual(['a to compare', 'b to vary']);
});

// Catches: a card drawing one row per input, naming a row by an input's or an axis's key, or an input's edge ending
// away from its row; a step listed before a step it reads.
it('gives a reader one row per source step and subset, named by labels, and lists it after what it reads', () => {
  const pick = (id: string, label: string) => ({ terms: { clauses: [{ ensemble: [{ id, label }] }] }, count: 1, total: 2, document: null });
  const inputs = [['discrete-a', 'discrete', 'Discrete reaches'], ['discrete-b', 'discrete', 'Discrete reaches'],
    ['continuous-a', 'continuous', 'Continuous reaches'], ['continuous-b', 'continuous', 'Continuous reaches']]
    .map(([id, value, label]) => ({ id, source_step_id: 'pca', subset: pick(value, label) }));
  const project: Project = { steps: {
    pca: { kind: 'analyze', label: 'Hidden-state PCA', base: { inline: {} } },
    report: { kind: 'report', label: 'Conditioning', base: { inline: {} } },
  } };
  const step = (step_id: string, kind: 'analyze' | 'report', stepInputs: typeof inputs) =>
    ({ variant: 'base', step_id, label: step_id, kind, document_ids: {}, inputs: stepInputs, status_counts: {} });
  const saved: StudioSavedTrainRuns = {
    revision: '0'.repeat(64), host_answered: true, rows: [],
    window_map: {
      variants: [{ id: 'base', label: 'Base' }],
      steps: [step('report', 'report', inputs), step('pca', 'analyze', [])],
      rows: [], edges: [], problems: [],
    },
  };
  const names = { documents: {}, steps: { pca: 'Hidden-state PCA', report: 'Conditioning' }, elements: {} };
  const { steps } = projectWindowPlan(project, { base: names }, saved, 'base');
  expect(steps.map(({ id }) => id)).toEqual(['pca', 'report']);
  expect(mapInputRows(steps[1]).map(({ sourceLabel, subset }) => [sourceLabel, ...subset.terms])).toEqual([
    ['Hidden-state PCA', 'Discrete reaches'], ['Hidden-state PCA', 'Continuous reaches'],
  ]);
  const rows = mapInputRows(steps[1]).map(({ id }) => id);
  expect(layoutPipelineMap({ steps, edges: [] }).edges.map(({ row }) => rows.indexOf(row!))).toEqual([0, 0, 1, 1]);
});
