// @vitest-environment jsdom
import { act, renderHook, waitFor } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import type { StudioJobLog } from '@/generated/studioContracts';
import { useStudioJobLog } from './useStudioJobs';

const reads = vi.hoisted(() => ({ asked: [] as unknown[], answers: [] as StudioJobLog[] }));
vi.mock('@/api/jobs', () => ({
  fetchStudioJobLog: async (_job: string, range: unknown) => {
    reads.asked.push(range);
    const answer = reads.answers.shift();
    // A follow read with nothing scripted waits for good, as one waits for the job to print.
    return answer ?? new Promise<never>(() => {});
  },
}));
afterEach(() => {
  reads.asked = [];
  reads.answers = [];
});

it('shows the part that follows a log cut between reads in place of what it held', async () => {
  reads.answers = [{ text: 'old\n', start: 0, end: 4 }, { text: 'new\n', start: 9000, end: 9004 }];
  const { result } = renderHook(() => useStudioJobLog('job', true));
  await waitFor(() => expect(result.current.log).toEqual({ text: 'new\n', start: 9000, end: 9004 }));
});

it('asks for earlier lines no more once a read of them is empty', async () => {
  reads.answers = [{ text: 'kept\n', start: 70000, end: 70005 }];
  const { result } = renderHook(() => useStudioJobLog('job', false));
  await waitFor(() => expect(result.current.log?.start).toBe(70000));
  reads.answers = [{ text: '', start: 70000, end: 70000 }];
  await act(() => result.current.earlier());
  await act(() => result.current.earlier());
  expect(reads.asked).toHaveLength(2);
  expect(result.current.log).toEqual({ text: 'kept\n', start: 70000, end: 70005 });
});
