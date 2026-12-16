import { onlineManager, QueryClient } from '@tanstack/react-query';
import { getConnection, subscribeConnection } from './connection';
import { isUnanswered } from './request';

export function createStudioQueryClient() {
  // Queries pause while the service is unreachable and resume when the connection returns,
  // so a region keeps its last content, or its loading state, through an outage.
  onlineManager.setEventListener((setOnline) => {
    const update = () => setOnline(getConnection().kind !== 'unreachable');
    update();
    return subscribeConnection(update);
  });
  return new QueryClient({
    defaultOptions: {
      queries: {
        retry: (_count, error) => isUnanswered(error),
        retryDelay: 500,
      },
      mutations: { networkMode: 'always', retry: false },
    },
  });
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
