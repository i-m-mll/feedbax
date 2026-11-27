import { expect, it } from 'vitest';
import type { PlanRunView, PlanStepView, PlanView } from '@/features/pipeline/planView';
import { runBlockReason, runExpansion, runReadiness } from './runReadiness';

type Kind = PlanStepView['kind'];
type Written = [Kind, PlanRunView['onRun'], PlanRunView['status'], Partial<PlanRunView>?];

/** A chain of one-run steps, each reading the one before it, named by the test. */
function chain(...steps: readonly [string, ...Written][]): PlanView {
  return {
    steps: steps.map(([id, kind, onRun, state, extra]) => ({
      id, label: `${id} step`, kind, sweeps: [], inputs: [], statusCounts: {},
      runs: [{ id: `${id}-run`, label: id, values: {}, status: state, state, results: [], onRun, ...extra }],
    })),
    edges: steps.slice(1).map(([id], index) => ({
      from: { stepId: steps[index][0], runId: `${steps[index][0]}-run` },
      to: { stepId: id, runId: `${id}-run` },
    })),
  };
}

const machineLabel = (id: string | undefined) => id === undefined ? 'This Mac' : `Machine ${id}`;

function readiness(plan: PlanView, targets: readonly string[], rented?: string) {
  const planned = runExpansion(plan, targets.map((id) => ({ stepId: id, runId: `${id}-run` })));
  const read = runReadiness({ planned, rented, quoted: false, machineLabel });
  return {
    start: read.start.map(({ step }) => step.id),
    confirm: read.confirm.map(({ step }) => step.id),
    block: read.block,
    reason: read.block && runBlockReason(read.block),
  };
}

// Catches: Run left enabled on a Train that is already running, and a running target read as Done.
it('blocks Run on a running target and reads its status', () => {
  const running = readiness(chain(['train', 'train', 'live', 'running']), ['train']);
  expect(running.start).toEqual([]);
  expect(running.block).toMatchObject({ kind: 'settled', run: { id: 'train-run' } });
  const done = readiness(chain(['train', 'train', 'settled', 'succeeded']), ['train']);
  expect(done.block).toMatchObject({ kind: 'settled' });
  expect(done.reason).not.toEqual(running.reason);
});

// Catches: Run looking only at its targets, so a stale upstream run is skipped or started after what reads it.
it('starts what is out of date upstream of the target, producers first', () => {
  const plan = chain(['train', 'train', 'settled', 'succeeded'], ['evaluate', 'evaluate', 'submit', 'stale'],
    ['analyze', 'analyze', 'submit', 'stale']);
  expect(readiness(plan, ['analyze'])).toMatchObject({ start: ['evaluate', 'analyze'], confirm: [], block: undefined });
});

// Catches: a Train started without the question, the question asked of a Train the user pressed Run on, or asked
// again on a rented machine whose quote is the confirmation.
it('asks before starting an upstream Train only', () => {
  const plan = chain(['train', 'train', 'submit', 'not_run'], ['evaluate', 'evaluate', 'submit', 'not_run']);
  expect(readiness(plan, ['evaluate'])).toMatchObject({ start: ['train', 'evaluate'], confirm: ['train'], block: undefined });
  expect(readiness(plan, ['train']).confirm).toEqual([]);
  expect(readiness(plan, ['evaluate'], 'cloud').confirm).toEqual([]);
});

// Catches: Run enabled when a run two steps upstream cannot run, or a reason that does not say which step it is.
it('blocks Run on a Problem upstream with the step and its reason', () => {
  const plan = chain(['train', 'train', 'cannot', 'cannot_run', { reason: 'Its Model has no Effector.' }],
    ['evaluate', 'evaluate', 'submit', 'waiting'], ['analyze', 'analyze', 'submit', 'waiting']);
  const { block, reason } = readiness(plan, ['analyze']);
  expect(block).toMatchObject({ kind: 'cannot', run: { id: 'train-run' } });
  expect(reason).toContain('Its Model has no Effector.');
  expect(reason).toContain('train step');
});

// Catches: a run on This Mac submitted behind a run live on a rented machine, which it can never wait for.
it('blocks Run while an upstream run is live on another machine', () => {
  const plan = chain(['train', 'train', 'live', 'running', { liveTarget: 'cloud' }], ['evaluate', 'evaluate', 'submit', 'not_run']);
  const local = readiness(plan, ['evaluate']);
  expect(local.block).toMatchObject({ kind: 'elsewhere' });
  expect(local.reason).toContain('train step');
  expect(local.reason).toContain('Machine cloud');
  expect(readiness(plan, ['evaluate'], 'cloud')).toMatchObject({ start: ['evaluate'], block: undefined });
});

// Catches: a quote awaiting approval or an unready machine hidden behind the runs' own states.
it('puts a waiting quote, then an unready machine, first', () => {
  const planned = runExpansion(chain(['train', 'train', 'cannot', 'cannot_run']), [{ stepId: 'train', runId: 'train-run' }]);
  expect(runReadiness({ planned, quoted: true, unreadyMachine: 'Cloud', machineLabel }).block).toEqual({ kind: 'approval' });
  expect(runReadiness({ planned, quoted: false, unreadyMachine: 'Cloud', machineLabel }).block).toEqual({ kind: 'machine', machine: 'Cloud' });
});
