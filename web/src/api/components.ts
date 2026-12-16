import { parseContract } from '@/generated/studioContracts';
import { asApiRequestError, requestJson } from './request';

export async function fetchComponents(signal: AbortSignal) {
  const path = '/api/components';
  try {
    const response = parseContract('ComponentListResponse', await requestJson(path, { signal }));
    return response.data.components;
  } catch (error) {
    throw asApiRequestError(error, path);
  }
}

/** The registered component types, read once per five minutes by every view that names their ports. */
export const componentsQuery = {
  queryKey: ['components'],
  queryFn: ({ signal }: { signal: AbortSignal }) => fetchComponents(signal),
  staleTime: 300_000,
} as const;
