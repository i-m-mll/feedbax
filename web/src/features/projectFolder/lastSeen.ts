import { useEffect, useMemo, useRef } from 'react';
import { shellHost } from '@window-shell/browser/titlebar';
import { queryOptions, useQuery } from '@tanstack/react-query';
import { windowStore } from '@/features/projectWindow/windowStore';
import {
  StudioLastSeenSchema, type StudioLastSeen, type StudioPlanStructure, type StudioSavedTrainRuns,
} from '@/generated/studioContracts';
import { shownStatuses } from './projectWindowPlan';
import { seenStatus } from './shownPlan';

const lastSeenStore = (projectId: string) => windowStore(shellHost() === 'native', 'lastSeen', projectId);

/** What a window on this computer last showed of the project; null when there is none, or another version wrote it. */
export const lastSeenQuery = (projectId: string) => queryOptions({
  queryKey: ['last-seen', projectId],
  queryFn: async ({ signal }) => {
    const { data } = StudioLastSeenSchema.safeParse(await lastSeenStore(projectId).read(signal));
    return data ?? null;
  },
  retry: false,
  staleTime: Infinity,
});

/** How long what the window shows must stay the same before it is recorded. */
export const recordAfterMs = 2_000;

/**
 * The project's record as it was when the window opened. While the window shows a revision's structure and full reply,
 * records them 2 s after what it would record last changed. Without the Host, a run whose attempts only the Host knows
 * reads as another status, so no status is recorded.
 */
export function useLastSeen(
  projectId: string, structure: StudioPlanStructure | undefined, full: StudioSavedTrainRuns | undefined,
): StudioLastSeen | undefined {
  const { data } = useQuery(lastSeenQuery(projectId));
  const shown = useMemo(() => {
    if (!structure || !full) return undefined;
    const record: Omit<StudioLastSeen, 'seen_at'> = {
      structure: { ...structure, window_map: { ...structure.window_map, problems: [] } },
      runs: !full.host_answered ? [] : shownStatuses(full).flatMap(({ key, state }) => {
        const seen = seenStatus(state);
        return seen ? [{ key, status: seen }] : [];
      }),
    };
    return { record, body: JSON.stringify(record) };
  }, [structure, full]);
  const latest = useRef(shown);
  latest.current = shown;
  const body = shown?.body;
  const written = useRef<string>(undefined);
  useEffect(() => {
    if (body === undefined || body === written.current) return;
    const timer = window.setTimeout(() => {
      const record: StudioLastSeen = { seen_at: new Date().toISOString(), ...latest.current!.record };
      lastSeenStore(projectId).write(JSON.stringify(record)).then(() => { written.current = body; })
        .catch((error: unknown) => console.error('What the window showed could not be recorded', error));
    }, recordAfterMs);
    return () => window.clearTimeout(timer);
  }, [projectId, body]);
  return data ?? undefined;
}
