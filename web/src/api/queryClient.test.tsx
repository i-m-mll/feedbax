// @vitest-environment jsdom
import { QueryClientProvider, useQuery } from '@tanstack/react-query';
import { renderHook, waitFor } from '@testing-library/react';
import type { ReactNode } from 'react';
import { expect, it } from 'vitest';
import { createStudioQueryClient } from './queryClient';

// Catches a hidden view's read keeping its connection because the view stays mounted, and one never read again when shown.
it('aborts a read once no view shows it, and reads it when one does again', async () => {
  const client = createStudioQueryClient();
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>;
  const reads: { signal: AbortSignal; answer(value: string): void }[] = [];
  const { result, rerender } = renderHook(({ first, second }) => {
    const read = { queryKey: ['shown'], queryFn: ({ signal }: { signal: AbortSignal }) =>
      new Promise<string>((answer) => { reads.push({ signal, answer }); }) };
    useQuery({ ...read, enabled: first });
    return useQuery({ ...read, enabled: second }).data;
  }, { wrapper, initialProps: { first: true, second: true } });
  rerender({ first: false, second: true });
  expect(reads.map(({ signal }) => signal.aborted)).toEqual([false]);
  rerender({ first: false, second: false });
  expect(reads.map(({ signal }) => signal.aborted)).toEqual([true]);
  rerender({ first: false, second: true });
  expect(reads.map(({ signal }) => signal.aborted)).toEqual([true, false]);
  reads[1].answer('read');
  await waitFor(() => expect(result.current).toBe('read'));
});
