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
