import { expect, it } from 'vitest';
import type { Project, StudioProjectWindowMapRow, StudioSavedTrainRuns } from '@/generated/studioContracts';
import { layoutPipelineMap } from '@/components/pipeline/pipelineMapLayout';
import type { PlanStepView } from '@/features/pipeline/planView';
import { projectWindowPlan, withAuthoredSteps } from './projectWindowPlan';

it('counts a step\'s chosen runs only, so a step whose chosen runs all succeeded reads as done', () => {
  const row = (name: string, status: StudioProjectWindowMapRow['status']): StudioProjectWindowMapRow => ({
    key: { variant: 'base', step: 'evaluate', row: name }, name, label: name, status, on_run: 'settled', coordinates: {},
  });
  const project: Project = { steps: { evaluate: { kind: 'evaluate', label: 'Evaluate', base: { inline: {} } } } };
  const saved: StudioSavedTrainRuns = {
    revision: '0'.repeat(64), host_answered: true, rows: [],
    window_map: {
      variants: [{ id: 'base', label: 'Base' }],
      steps: [{ variant: 'base', step_id: 'evaluate', label: 'Evaluate', kind: 'evaluate', group: null, document_ids: {}, inputs: [],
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
it('records an Evaluate run\'s trials, replicates and attempt times from its result', () => {
  const key = { variant: 'base', step: 'evaluate', row: 'default' };
  const project: Project = { steps: { evaluate: { kind: 'evaluate', label: 'Evaluate', base: { inline: {} } } } };
  const trials = 3;
  const saved: StudioSavedTrainRuns = {
    revision: '0'.repeat(64), host_answered: true, rows: [],
    window_map: {
      variants: [{ id: 'base', label: 'Base' }],
      steps: [{ variant: 'base', step_id: 'evaluate', label: 'Evaluate', kind: 'evaluate', group: null, document_ids: {}, inputs: [],
        status_counts: { succeeded: 1 } }],
      rows: [{ key, name: 'default', label: 'default', status: 'succeeded', on_run: 'settled', coordinates: {} }],
      edges: [], problems: [],
      evaluations: [{ key, request_id: 'r', status: 'succeeded', reason: null, can_run: true, trials, result: {
        job_id: 'j', trials, replicates: 4, receipt: { manifest_id: 'm', manifest_sha256: 'a'.repeat(64) },
        checkpoint_source: null, size_bytes: 2048,
        provenance: { feedbax_commit: 'c', feedbax_dirty: false, lock_sha256: null, platform: 'darwin',
          started_at: '2026-11-27T10:00:00Z', ended_at: '2026-11-27T10:01:30Z' },
      } }],
    },
  };
  const names = { documents: {}, steps: { evaluate: 'Evaluate' }, elements: {} };
  const [run] = projectWindowPlan(project, { base: names }, saved, 'base').steps[0].runs;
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
        return { id, label: id, sourceStepId };
      })),
      step('vary', 'evaluate', [{ id: 'subject', label: 'subject', sourceStepId: 'b' }]),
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
