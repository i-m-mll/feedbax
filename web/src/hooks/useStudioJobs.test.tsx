// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { act, cleanup, render, screen, waitFor } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import type { StudioActivityJob, StudioJobEvent, StudioJobSnapshot } from '@/generated/studioContracts';
import type { StudioJobCommand, StudioJobMessage, StudioJobPort } from '@/jobs/studioJobConnection';
import { StudioJobsProvider, useStudioJobActions, useStudioJobs } from './useStudioJobs';

const port = vi.hoisted(() => ({ sent: [] as unknown[], current: null as StudioJobPort | null }));
vi.mock('@/jobs/studioJobStream', () => ({
  openJobPort: (): StudioJobPort => {
    const opened: StudioJobPort = {
      onmessage: null, postMessage: (command: StudioJobCommand) => { port.sent.push(command); }, close: () => {},
    };
    port.current = opened;
    return opened;
  },
}));
const at = (position: number) => ({ instance: 'backend', position });
const job = (status: StudioActivityJob['status']) => ({
  job_id: 'train-1', project_id: 'training', request_id: 'fit', kind: 'train', run_key: 'run', stage_id: 'train',
  scenario_id: 'default', label: 'Train', coordinates: {}, status, submitted_at_ms: 1, ended_at_ms: null,
  allowed_actions: [],
}) as StudioActivityJob;
const snapshot: StudioJobSnapshot = {
  jobs: [job('running')], unreadable: [], cursor: at(5), sessions: [{ id: 'local', state: 'open' }],
};
const { more, dismissed } = vi.hoisted(() => ({ more: vi.fn(), dismissed: vi.fn() }));
vi.mock('@/api/jobs', () => ({
  fetchStudioJobs: async () => snapshot,
  fetchMoreStudioJobs: more,
  dismissAllStudioJobs: dismissed,
  stopStudioJobs: vi.fn(),
  warmStudioWorkers: async () => undefined,
}));
afterEach(cleanup);

function Status() {
  return <p>{useStudioJobs().data?.jobs.map(({ status }) => status).join() ?? 'none'}</p>;
}

it('reports its read\'s cursor and ignores the frames at or before it', async () => {
  render(<QueryClientProvider client={new QueryClient()}>
    <StudioJobsProvider projectId="training"><Status /></StudioJobsProvider>
  </QueryClientProvider>);
  const deliver = (data: StudioJobMessage) => act(() => port.current!.onmessage?.({ data }));
  const event = (status: StudioActivityJob['status']): StudioJobEvent => ({
    cursor: 1, job_id: 'train-1', project_id: 'training', request_id: 'fit', kind: 'activity', data: {},
    activity: job(status),
  });
  deliver({ type: 'attached' });
  // A frame the stream sent before this window's read, which the read already holds a later state of.
  deliver({ type: 'event', event: event('queued'), frame: at(4) });
  await waitFor(() => expect(port.sent).toContainEqual({ type: 'read', cursor: at(5) }));
  expect(screen.getByText('running')).toBeTruthy();
  deliver({ type: 'event', event: event('queued'), frame: at(5) });
  expect(screen.getByText('running')).toBeTruthy();
  deliver({ type: 'event', event: event('succeeded'), frame: at(6) });
  await waitFor(() => expect(screen.getByText('succeeded')).toBeTruthy());
});

// Catches: older runs that take the place of a later change or are added twice, a read that does not continue where
// the last one ended or goes on once none remain, an announcement of runs that ended long ago, and Dismiss All Runs
// that leaves a run listed or more to read.
it('reads older runs where the last read ended, keeps what it holds, and Dismiss All Runs leaves none', async () => {
  snapshot.after = { ended_at_ms: 3, position: 30 };
  const ended = (job_id: string) => ({ ...job('succeeded'), job_id, ended_at_ms: 2 });
  more.mockResolvedValueOnce({ jobs: [ended('old-2'), ended('train-1')], unreadable: [], after: { ended_at_ms: 2, position: 20 } })
    .mockResolvedValueOnce({ jobs: [ended('old-1')], unreadable: [] });
  dismissed.mockResolvedValueOnce({ job_ids: ['old-1', 'old-2'] });
  let actions: ReturnType<typeof useStudioJobActions> | undefined;
  function Shown() {
    const { data } = useStudioJobs();
    actions = useStudioJobActions();
    return <p data-testid="shown">{data && `${data.jobs.map(({ job_id, status, seen }) => `${job_id} ${status}${seen ? ' seen' : ''}`).join()} ${data.after?.position ?? '-'}`}</p>;
  }
  render(<QueryClientProvider client={new QueryClient()}>
    <StudioJobsProvider projectId="training"><Shown /></StudioJobsProvider>
  </QueryClientProvider>);
  act(() => port.current!.onmessage?.({ data: { type: 'attached' } }));
  await waitFor(() => expect(screen.getByTestId('shown').textContent).toBe('train-1 running 30'));
  await act(async () => { await Promise.all([actions!.more(), actions!.more()]); });
  expect(more).toHaveBeenCalledOnce();
  expect(more.mock.calls[0][0]).toEqual({ ended_at_ms: 3, position: 30 });
  await waitFor(() => expect(screen.getByTestId('shown').textContent).toBe('old-2 succeeded,train-1 running 20'));
  await act(async () => { await actions!.more(); });
  expect(more.mock.calls[1][0]).toEqual({ ended_at_ms: 2, position: 20 });
  await waitFor(() => expect(screen.getByTestId('shown').textContent).toBe('old-1 succeeded,old-2 succeeded,train-1 running -'));
  await act(async () => { await actions!.more(); });
  expect(more).toHaveBeenCalledTimes(2);
  expect(screen.getByRole('log').textContent).toBe('');
  snapshot.after = { ended_at_ms: 3, position: 30 };
  await act(async () => { await actions!.dismissAll(); });
  await waitFor(() => expect(screen.getByTestId('shown').textContent).toBe('old-1 succeeded seen,old-2 succeeded seen,train-1 running -'));
  expect(port.sent).toContainEqual({ type: 'seen', jobIds: ['old-1', 'old-2'] });
  delete snapshot.after;
});

// Catches: a Dismiss All Runs made elsewhere that leaves a listed run unseen, marks one still running or one of
// another project than the one dismissed, or leaves older runs to read once every project's are seen.
it('marks seen the ended runs a Dismiss All Runs covers, and no other', async () => {
  const held = snapshot.jobs;
  const line = (job_id: string, project_id: string, ended: boolean) =>
    ({ ...job(ended ? 'failed' : 'running'), job_id, project_id, ended_at_ms: ended ? 2 : null });
  snapshot.jobs = [line('a', 'training', true), line('b', 'other', true), line('c', 'training', false)];
  snapshot.after = { ended_at_ms: 2, position: 10 };
  function Shown() {
    const { data } = useStudioJobs();
    return <p data-testid="shown">{data && `${data.jobs.filter(({ seen }) => seen).map(({ job_id }) => job_id).join()} ${data.after?.position ?? '-'}`}</p>;
  }
  render(<QueryClientProvider client={new QueryClient()}>
    <StudioJobsProvider projectId="training"><Shown /></StudioJobsProvider>
  </QueryClientProvider>);
  const deliver = (data: StudioJobMessage) => act(() => port.current!.onmessage?.({ data }));
  const dismissedAll = (cursor: number, data: StudioJobEvent['data']): StudioJobEvent => ({
    cursor, job_id: 'a', project_id: 'training', request_id: 'fit', kind: 'seen_all', data,
  });
  deliver({ type: 'attached' });
  await waitFor(() => expect(screen.getByTestId('shown').textContent).toBe(' 10'));
  deliver({ type: 'event', event: dismissedAll(6, { project: 'training' }), frame: at(6) });
  await waitFor(() => expect(screen.getByTestId('shown').textContent).toBe('a 10'));
  deliver({ type: 'event', event: dismissedAll(7, {}), frame: at(7) });
  await waitFor(() => expect(screen.getByTestId('shown').textContent).toBe('a,b -'));
  snapshot.jobs = held;
  delete snapshot.after;
});
