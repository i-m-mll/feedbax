// @vitest-environment jsdom

import { act, renderHook, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider, useQuery } from '@tanstack/react-query';
import type { ReactNode } from 'react';
import { expect, it, vi } from 'vitest';
import type { ProjectEditController } from './projectEditController';
import { stepRead, useKeptStepReads } from './stepReads';

// Catches: a source change, which reconnects the window, leaving the shown step's editor as first read; and an editor
// read twice as the window first connects.
it('reads the shown step again when the window reconnects, and only then', async () => {
  const client = new QueryClient();
  const wrapper = ({ children }: { children: ReactNode }) =>
    <QueryClientProvider client={client}>{children}</QueryClientProvider>;
  let source = 'before';
  const read = vi.fn(async () => source);
  const { result, rerender } = renderHook(({ connected }) => {
    useKeptStepReads('revision', connected);
    return useQuery({ queryKey: ['step'], ...stepRead({} as ProjectEditController, 'revision', read) }).data;
  }, { wrapper, initialProps: { connected: false } });
  await waitFor(() => expect(result.current).toBe('before'));
  await act(async () => rerender({ connected: true }));
  expect(read).toHaveBeenCalledTimes(1);

  source = 'after';
  await act(async () => rerender({ connected: false }));
  expect(read).toHaveBeenCalledTimes(1);
  rerender({ connected: true });
  await waitFor(() => expect(result.current).toBe('after'));
  expect(read).toHaveBeenCalledTimes(2);
});
