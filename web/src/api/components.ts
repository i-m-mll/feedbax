import { call } from './request';

/** The registered component types, read once per five minutes by every view that names their ports. */
export const componentsQuery = {
  queryKey: ['components'],
  queryFn: async ({ signal }: { signal: AbortSignal }) => (await call('listComponents', {}, { signal })).data.components,
  staleTime: 300_000,
} as const;
