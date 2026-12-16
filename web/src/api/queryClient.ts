import { onlineManager, QueryClient } from '@tanstack/react-query';
import { getConnection, subscribeConnection } from './connection';
import { isUnanswered } from './request';

// Queries pause while the service is unreachable and resume when the connection returns,
// so a region keeps its last content, or its loading state, through an outage.
onlineManager.setEventListener((setOnline) => {
  const update = () => setOnline(getConnection().kind !== 'unreachable');
  update();
  return subscribeConnection(update);
});

export function createStudioQueryClient() {
  const queries = new QueryClient({
    defaultOptions: {
      queries: {
        retry: (_count, error) => isUnanswered(error),
        retryDelay: 500,
      },
      mutations: { networkMode: 'always', retry: false },
    },
  });
  // A query aborts its read when its last observer leaves. One that stays with its query disabled shows the read no more.
  queries.getQueryCache().subscribe((event) => {
    if (event.type !== 'observerOptionsUpdated') return;
    const { query } = event;
    if (query.state.fetchStatus !== 'idle' && !query.isActive()) void query.cancel({ revert: true });
  });
  return queries;
}

/** The data most recently read by a query under `prefix` that `matches`, drawn while a newer revision's read is pending. */
export function newestRead<T>(
  queries: QueryClient, prefix: readonly unknown[], matches: (key: readonly unknown[]) => boolean = () => true,
): T | undefined {
  let newest: { at: number; data: T } | undefined;
  for (const query of queries.getQueryCache().findAll({ queryKey: prefix })) {
    const { data, dataUpdatedAt } = query.state;
    if (data !== undefined && matches(query.queryKey) && (!newest || dataUpdatedAt > newest.at)) newest = { at: dataUpdatedAt, data: data as T };
  }
  return newest?.data;
}
