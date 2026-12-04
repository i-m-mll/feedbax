import { QueryClient, QueryObserver } from '@tanstack/react-query';
import { describe, expect, it } from 'vitest';
import { projectionPending } from './ModelView';

/** A projection read of `revision` as the view observes it, keeping the read before it while it waits. */
function observed(queries: QueryClient, revision: string, enabled: boolean) {
  return new QueryObserver(queries, {
    queryKey: ['model-projection', revision],
    queryFn: () => ({ revision }),
    enabled,
    placeholderData: (previous: unknown) => previous,
  });
}

describe('projectionPending', () => {
  it('counts a read held for its revision\'s plan as pending, with or without an earlier read shown', async () => {
    const queries = new QueryClient({ defaultOptions: { queries: { networkMode: 'always' } } });
    const first = observed(queries, 'r1', false);
    expect(projectionPending(first.getCurrentResult())).toBe(true);

    const settled = observed(queries, 'r1', true);
    const unsubscribe = settled.subscribe(() => {});
    await queries.fetchQuery({ queryKey: ['model-projection', 'r1'], queryFn: () => ({ revision: 'r1' }) });
    expect(projectionPending(settled.getCurrentResult())).toBe(false);

    settled.setOptions({ queryKey: ['model-projection', 'r2'], queryFn: () => ({ revision: 'r2' }), enabled: false,
      placeholderData: (previous: unknown) => previous });
    const held = settled.getCurrentResult();
    expect(held.data).toEqual({ revision: 'r1' });
    expect(held.isFetching).toBe(false);
    expect(projectionPending(held)).toBe(true);
    unsubscribe();
  });
});
