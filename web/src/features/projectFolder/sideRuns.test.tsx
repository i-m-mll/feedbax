// @vitest-environment jsdom

import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, expect, it } from 'vitest';
import { studioName, studioRunStatus } from '@/components/activity/studioVocabulary';
import type { PlanStepView } from '@/features/pipeline/planView';
import type { PatchValue, StudioActivityJob, StudioSideRun } from '@/generated/studioContracts';
import { SideRunsSection, sideRunCommands, sideRunLines, type SideRunLine } from './sideRuns';

afterEach(cleanup);

const hex = (digit: string) => digit.repeat(64);
const runId = (row: string) => JSON.stringify(['default', 'train', row]);
const step = {
  id: 'train', label: 'Train', kind: 'train', sweeps: [], inputs: [], statusCounts: {},
  runs: [{ id: runId('fast'), label: 'Fast', values: {}, results: [] }],
} as unknown as PlanStepView;

function sideRun(id: string, row: string, patches: Record<string, PatchValue>, note?: string): StudioSideRun {
  return {
    id: hex(id), step: 'train', row, patches, ...note && { note }, request_id: `train:${hex('f')}`, revision: hex('e'),
    run_key: JSON.stringify(['~', 'train', `~${hex(id)}`]), status: 'succeeded',
  };
}

const describe = (patches: Readonly<Record<string, PatchValue>>) =>
  Object.entries(patches).map(([path, patch]) => `${path.split('.').at(-1)} ${'value' in patch ? String(patch.value) : ''}`);

const running = (run: StudioSideRun): StudioActivityJob => ({
  job_id: 'job-1', project_id: 'project', request_id: run.request_id, kind: 'train', run_key: run.run_key, stage_id: 's',
  scenario_id: 's', label: 'Train', coordinates: {}, status: 'running', submitted_at_ms: 1, ended_at_ms: null,
  allowed_actions: ['checkpoint', 'force'],
});

const noted = sideRun('a', 'fast', { 'training_config.n_batches': { value: 3 } }, 'three batches');
const changed = sideRun('b', 'fast', { 'training_config.batch_size': { value: 8 } });
const orphan = sideRun('c', 'slow', { 'training_config.batch_size': { value: 4 } });

function lines(jobs: StudioActivityJob[] = []) {
  return sideRunLines({ sideRuns: [noted, changed, orphan], step, jobs, describe });
}

// Catches: a line drawn by its record id rather than its note or changes, a removed run's line naming nothing, and the
// listed status shown in place of the live attempt the window follows.
it('draws each side run by its note or changes, its run, and the status of the attempt the window follows', () => {
  const chosen: SideRunLine[] = [];
  render(<SideRunsSection lines={lines([running(changed)])} onChoose={(line) => chosen.push(line)} />);
  const list = screen.getByRole('list', { name: studioName('sideRuns') });
  const items = within(list).getAllByRole('button');
  expect(items.map((item) => item.textContent)).toEqual([
    expect.stringContaining('three batches'), expect.stringContaining('batch_size 8'), expect.stringContaining('batch_size 4'),
  ]);
  expect(list.textContent).not.toContain(hex('a'));
  expect(items[0].textContent).toContain('Fast');
  expect(items[2].textContent).toContain(studioName('removedRun'));
  expect(items[1].textContent).toContain(studioRunStatus('running'));
  expect(items[0].textContent).toContain(studioRunStatus('succeeded'));
  fireEvent.click(items[1]);
  expect(chosen.map(({ sideRun: { id } }) => id)).toEqual([changed.id]);
});

it('draws no section for a step without side runs', () => {
  render(<SideRunsSection lines={[]} onChoose={() => {}} />);
  expect(screen.queryByRole('list', { name: studioName('sideRuns') })).toBeNull();
});

// Catches: Run with Changes offered on several runs or on a kind no side run is made of, Promote of a side run whose
// run is gone, and Dismiss while its attempt is live.
it('enables Run with Changes on one run of a Train, Promote while its run exists, and Dismiss once it is not live', () => {
  const [ofNoted, ofChanged, ofOrphan] = lines([running(changed)]);
  const commands = (chosen: SideRunLine | undefined, { run = step.runs[0], target = step, applies = true }: {
    run?: PlanStepView['runs'][number] | null; target?: PlanStepView; applies?: boolean;
  } = {}) => sideRunCommands({
    step: target, run: run ?? undefined, chosen, applies, open: () => {}, promote: () => {}, dismiss: () => {},
  });
  expect(commands(undefined).runWithChanges?.enabled).toBe(true);
  expect(commands(undefined, { run: null }).runWithChanges?.enabled).toBe(false);
  expect(commands(undefined, { applies: false }).runWithChanges?.enabled).toBe(false);
  expect(commands(undefined, { target: { ...step, kind: 'analyze' } }).runWithChanges).toBeUndefined();
  expect(commands(undefined, { target: { ...step, kind: 'evaluate' } }).runWithChanges).toBeUndefined();
  expect(commands(undefined).promoteSideRun).toBeUndefined();

  expect(commands(ofNoted).promoteSideRun).toMatchObject({ enabled: true });
  expect(commands(ofOrphan).promoteSideRun).toMatchObject({ enabled: false, reason: studioName('removedRun') });
  expect(commands(ofNoted).dismissSideRun).toMatchObject({ enabled: true });
  expect(commands(ofChanged).dismissSideRun?.enabled).toBe(false);
  expect(commands(ofChanged).dismissSideRun?.reason).toBeTruthy();
});

// Catches: while the latest attempt is still to come, commands that act on an older attempt the window holds, and one
// that waits for an attempt that will not come.
it('reads a side run by its listed attempt while that is still to come, and by the window\'s once it has it', () => {
  const listed: StudioSideRun = { ...noted, status: 'stopped', job_id: 'job-2', allowed_actions: ['resume'] };
  const older: StudioActivityJob = { ...running(noted), status: 'failed', allowed_actions: [] };
  const line = (jobs: StudioActivityJob[], earlier: number) =>
    sideRunLines({ sideRuns: [listed], step, jobs, earlier, describe })[0];
  expect(line([older], 3)).toMatchObject({ awaited: true, status: 'stopped', latest: { job_id: 'job-2', allowed_actions: ['resume'] } });
  expect(line([older, { ...older, job_id: 'job-2', status: 'stopped', submitted_at_ms: 2, allowed_actions: ['resume'] }], 1))
    .toMatchObject({ awaited: false, latest: { job_id: 'job-2' } });
  expect(line([], 0)).toMatchObject({ awaited: false, latest: { job_id: 'job-2' } });
  // Its read failed: it waits for nothing, though others are still to come.
  const unread = { project_id: 'project', job_id: 'job-2', label: 'Train', reason: 'OSError()' };
  expect(sideRunLines({ sideRuns: [listed], step, jobs: [older], unreadable: [unread], earlier: 3, describe })[0])
    .toMatchObject({ awaited: false, unreadable: true, status: 'stopped', latest: { job_id: 'job-2' } });
  // A rerun the window follows is later than the attempt last listed.
  expect(line([{ ...running(noted), job_id: 'job-3' }], 3)).toMatchObject({ awaited: false, status: 'running', latest: { job_id: 'job-3' } });
});
