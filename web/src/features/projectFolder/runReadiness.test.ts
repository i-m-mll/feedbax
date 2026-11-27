import { expect, it } from 'vitest';
import type { PlanRunView } from '@/features/pipeline/planView';
import { runBlock, runBlockReason } from './runReadiness';

const run = (id: string, state: PlanRunView['status'], reason?: string): PlanRunView =>
  ({ id, label: id, values: {}, status: state, state, results: [], reason });

// Catches: a Run held back by one run that cannot run reporting the others' Done instead of that run's reason.
it('explains a disabled Run by a run that cannot run, before runs in progress or done', () => {
  const targets = [run('done', 'succeeded'), run('queued', 'queued'), run('held', 'cannot_run', 'Its input has no checkpoint.')];
  const block = runBlock({ targets, runnable: 0, quoted: false });
  expect(block).toEqual({ kind: 'run', run: targets[2] });
  expect(runBlockReason(block!)).toContain('Its input has no checkpoint.');
  expect(runBlock({ targets: targets.slice(0, 2), runnable: 0, quoted: false })).toEqual({ kind: 'run', run: targets[1] });
});

// Catches: a Run that can submit something shown disabled, or a quote awaiting approval hidden behind the runs' states.
it('gives no reason while something can run, and puts a waiting quote first', () => {
  const targets = [run('held', 'cannot_run', 'Held.'), run('ready', 'not_run')];
  expect(runBlock({ targets, runnable: 1, quoted: false })).toBeUndefined();
  expect(runBlock({ targets, runnable: 0, quoted: true, unreadyMachine: 'Cloud' })).toEqual({ kind: 'approval' });
  expect(runBlock({ targets, runnable: 1, quoted: false, unreadyMachine: 'Cloud' })).toEqual({ kind: 'machine', machine: 'Cloud' });
});
