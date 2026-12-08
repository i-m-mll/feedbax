import { expect, it } from 'vitest';
import type { PlanRunView, PlanStepView, PlanView } from '@/features/pipeline/planView';
import { runBlockReason, runExpansion, runHold, runReadiness } from './runReadiness';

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

const machineLabel = (id: string) => `Machine ${id}`;

/** Chains side by side, unrelated to each other. */
const apart = (...plans: readonly PlanView[]): PlanView =>
  ({ steps: plans.flatMap(({ steps }) => steps), edges: plans.flatMap(({ edges }) => edges) });

function readiness(plan: PlanView, targets: readonly string[], rented?: string) {
  const planned = runExpansion(plan, targets.map((id) => ({ stepId: id, runId: `${id}-run` })));
  const read = runReadiness({ planned, rented, quoted: false, machineLabel });
  return {
    leftOut: read.leftOut.map(({ step }) => step.id),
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

// Catches: Run on an Evaluate of a chosen checkpoint asking to start its stopped Train, which would replace that
// checkpoint, instead of starting the Evaluate.
it('starts a target behind a settled edge without its stopped Train', () => {
  const plan = chain(['train', 'train', 'submit', 'stopped'], ['evaluate', 'evaluate', 'submit', 'not_run']);
  const checkpoint = { ...plan, edges: plan.edges.map((edge) => ({ ...edge, settled: true as const })) };
  expect(readiness(checkpoint, ['evaluate'])).toMatchObject({ start: ['evaluate'], confirm: [], block: undefined });
});

// Catches: a Train started without the question, the question asked of a Train the user pressed Run on, or asked
// again on a rented machine whose quote is the confirmation.
it('asks before starting an upstream Train only', () => {
  const plan = chain(['train', 'train', 'submit', 'not_run'], ['evaluate', 'evaluate', 'submit', 'not_run']);
  expect(readiness(plan, ['evaluate'])).toMatchObject({ start: ['train', 'evaluate'], confirm: ['train'], block: undefined });
  expect(readiness(plan, ['train']).confirm).toEqual([]);
  expect(readiness(plan, ['evaluate'], 'cloud').confirm).toEqual([]);
});

const broken = () => chain(['train', 'train', 'cannot', 'cannot_run', { reason: 'Its Model has no Effector.' }],
  ['evaluate', 'evaluate', 'submit', 'waiting'], ['analyze', 'analyze', 'submit', 'waiting']);
const sound = () => chain(['other', 'train', 'submit', 'not_run'], ['check', 'evaluate', 'submit', 'not_run']);

// Catches: Run enabled when a run two steps upstream of its only target cannot run, or a reason that does not say
// which step it is.
it('blocks Run on a Problem upstream of its only target with the step and its reason', () => {
  const { block, reason, start } = readiness(broken(), ['analyze']);
  expect(start).toEqual([]);
  expect(block).toMatchObject({ kind: 'cannot', run: { id: 'train-run' } });
  expect(reason).toContain('Its Model has no Effector.');
  expect(reason).toContain('train step');
});

// Catches: one broken step stopping an unrelated target, or the broken target's Train asked about or started.
it('runs an unrelated target beside one held by a Problem upstream', () => {
  expect(readiness(apart(broken(), sound()), ['analyze', 'check'])).toMatchObject({
    leftOut: ['train', 'evaluate', 'analyze'], start: ['other', 'check'], confirm: ['other'], block: undefined,
  });
});

// Catches: a run on This Mac submitted behind a run live on a rented machine, which it can never wait for.
it('leaves out what is downstream of a run live on another machine', () => {
  const plan = chain(['train', 'train', 'live', 'running', { liveTarget: 'cloud' }], ['evaluate', 'evaluate', 'submit', 'not_run'],
    ['analyze', 'analyze', 'submit', 'not_run']);
  const local = readiness(plan, ['analyze']);
  expect(local).toMatchObject({ leftOut: ['train', 'evaluate', 'analyze'], start: [], block: { kind: 'elsewhere' } });
  expect(local.reason).toContain('train step');
  expect(local.reason).toContain('Machine cloud');
  expect(readiness(apart(plan, sound()), ['analyze', 'check'])).toMatchObject({ start: ['other', 'check'], block: undefined });
  // A rented Run on the same kind of machine opens its own session, which cannot join the live one.
  expect(readiness(plan, ['analyze'], 'cloud')).toMatchObject({ leftOut: ['train', 'evaluate', 'analyze'], start: [] });
});

// Catches: a rented Run queuing a row behind a run on This Mac, whose Host is not the rented session's.
it('leaves out a run live on This Mac under a rented Run, and joins it under a local one', () => {
  const plan = chain(['train', 'train', 'live', 'running'], ['evaluate', 'evaluate', 'submit', 'not_run']);
  const rented = readiness(plan, ['evaluate'], 'cloud');
  expect(rented).toMatchObject({ leftOut: ['train', 'evaluate'], start: [], block: { kind: 'elsewhere' } });
  expect(rented.reason).toContain('train step');
  expect(rented.reason).not.toContain('Machine');
  expect(readiness(plan, ['evaluate'])).toMatchObject({ leftOut: [], start: ['evaluate'], block: undefined });
});

// Catches: a quote awaiting approval or an unready machine hidden behind the runs' own states.
it('puts a waiting quote, then an unready machine, first', () => {
  const planned = runExpansion(chain(['train', 'train', 'cannot', 'cannot_run']), [{ stepId: 'train', runId: 'train-run' }]);
  expect(runReadiness({ planned, quoted: true, unreadyMachine: 'Cloud', machineLabel }).block).toEqual({ kind: 'approval' });
  expect(runReadiness({ planned, quoted: false, unreadyMachine: 'Cloud', machineLabel }).block).toEqual({ kind: 'machine', machine: 'Cloud' });
});

// Catches a Run dropped while the statuses it reads are still to be checked, one made at once before they are, and one
// kept waiting for a check that failed.
it('holds a Run until every status it reads is checked, and drops it when a check fails', () => {
  expect(runHold(['checked', 'pending'])).toBe('wait');
  expect(runHold(['checked', 'checked'])).toBeUndefined();
  expect(runHold(['pending', 'failed'])).toBe('never');
});
