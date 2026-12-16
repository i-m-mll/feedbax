import { useQuery, useQueryClient } from '@tanstack/react-query';
import { newestRead } from '@/api/queryClient';
import { shownError } from '@/api/shownErrors';
import type { FieldOption, ServedOptions } from './fieldModel';

/** The queries that hold a served list, by the revision each was read at. */
export const servedKey = (key: readonly unknown[]) => ['field-options', ...key] as const;

/** A served list: its options once read, none while it is read, or why it could not be. */
export type ServedList =
  | { readonly kind: 'read'; readonly options: readonly FieldOption[] }
  | { readonly kind: 'reading' }
  | { readonly kind: 'failed'; readonly reason: string };

/**
 * The whole of a served list, read once it is `wanted`. While the list of a new revision is read, the one last read of
 * the same place stands for it.
 */
export function useServedOptions(served: ServedOptions, wanted: boolean): ServedList {
  const queries = useQueryClient();
  const query = useQuery<readonly FieldOption[]>({
    queryKey: [...servedKey(served.key), served.revision],
    queryFn: ({ signal }) => served.read(signal),
    enabled: wanted,
    placeholderData: () => newestRead<readonly FieldOption[]>(queries, servedKey(served.key)),
    staleTime: Infinity,
  });
  if (query.data) return { kind: 'read', options: query.data };
  if (query.error && !query.isFetching) return { kind: 'failed', reason: shownError(query.error) };
  return { kind: 'reading' };
}
