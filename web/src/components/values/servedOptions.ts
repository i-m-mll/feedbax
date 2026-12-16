import { useQuery, useQueryClient } from '@tanstack/react-query';
import { useCallback, useEffect, useRef, useState } from 'react';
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
 * The whole of a served list, read when its picker opens, and `listOpen`, which the picker tells of it. While the list
 * of a new revision is read, the one last read of the same place stands for it.
 */
export function useServedOptions(served: ServedOptions) {
  const queries = useQueryClient();
  const open = useRef(false);
  // The revision the list was asked at. Opening a list already read changes nothing, so its options are not drawn again.
  const [asked, setAsked] = useState<string>();
  const { revision } = served;
  const query = useQuery<readonly FieldOption[]>({
    queryKey: [...servedKey(served.key), revision],
    queryFn: ({ signal }) => served.read(signal),
    enabled: asked === revision,
    placeholderData: () => newestRead<readonly FieldOption[]>(queries, servedKey(served.key)),
    staleTime: Infinity,
  });
  useEffect(() => { if (open.current) setAsked(revision); }, [revision]);
  const list: ServedList = query.data ? { kind: 'read', options: query.data }
    : query.error && !query.isFetching ? { kind: 'failed', reason: shownError(query.error) } : { kind: 'reading' };
  const { refetch } = query;
  const failed = list.kind === 'failed';
  const listOpen = useCallback((next: boolean) => {
    open.current = next;
    if (next && failed) void refetch();
    if (next) setAsked(revision);
  }, [failed, refetch, revision]);
  return { list, listOpen };
}
