// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { act, cleanup, render, screen, waitFor } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import type { StudioActivityJob, StudioJobEvent, StudioJobSnapshot } from '@/generated/studioContracts';
import type { StudioJobCommand, StudioJobMessage, StudioJobPort } from '@/jobs/studioJobConnection';
import { StudioJobsProvider, useStudioJobs } from './useStudioJobs';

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
vi.mock('@/api/jobs', () => ({
  fetchStudioJobs: async () => snapshot,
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

// Catches: earlier jobs that take the place of a later change or are added twice, a count that stays up once they have
// arrived, and an announcement of runs that ended long ago.
it('adds the earlier jobs its read counted, keeps what it holds, and announces none of them', async () => {
  snapshot.earlier = 2;
  function Shown() {
    const { data } = useStudioJobs();
    return <>
      <p data-testid="shown">{data && `${data.jobs.map(({ job_id, status }) => `${job_id} ${status}`).join()} +${data.earlier ?? 0}`}</p>
      <p data-testid="unreadable">{data?.unreadable.map(({ job_id }) => job_id).join()}</p>
    </>;
  }
  render(<QueryClientProvider client={new QueryClient()}>
    <StudioJobsProvider projectId="training"><Shown /></StudioJobsProvider>
  </QueryClientProvider>);
  const deliver = (data: StudioJobMessage) => act(() => port.current!.onmessage?.({ data }));
  const ended = (job_id: string) => ({ ...job('succeeded'), job_id, seen: true, ended_at_ms: 2 });
  const read = (earlier: number, ...ids: string[]) => ({ jobs: ids.map(ended), unreadable: [], earlier });
  deliver({ type: 'attached' });
  // It arrives while the window's read is in flight, and is applied once that returns.
  deliver({ type: 'earlier-jobs', read: read(1, 'old-2'), frame: at(6) });
  await waitFor(() => expect(screen.getByTestId('shown').textContent).toBe('old-2 succeeded,train-1 running +1'));
  deliver({ type: 'earlier-jobs', read: read(1, 'old-2'), frame: at(6) });
  deliver({ type: 'earlier-jobs', read: read(0, 'old-1', 'train-1'), frame: at(7) });
  await waitFor(() => expect(screen.getByTestId('shown').textContent).toBe('old-1 succeeded,old-2 succeeded,train-1 running +0'));
  expect(screen.getByRole('log').textContent).toBe('');

  const unread = { project_id: 'training', job_id: 'old-0', label: 'Train', reason: 'OSError()' };
  deliver({ type: 'earlier-jobs', read: { ...read(0), unreadable: [unread] }, frame: at(8) });
  await waitFor(() => expect(screen.getByTestId('unreadable').textContent).toBe('old-0'));
  // Another window's read had it read again.
  deliver({ type: 'earlier-jobs', read: read(0, 'old-0'), frame: at(9) });
  await waitFor(() => expect(screen.getByTestId('unreadable').textContent).toBe(''));
});
