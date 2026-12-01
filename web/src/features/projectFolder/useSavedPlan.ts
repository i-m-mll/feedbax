import { useCallback, useEffect, useMemo, useRef, useSyncExternalStore } from 'react';
import { keepPreviousData, useQuery, useQueryClient } from '@tanstack/react-query';
import { fetchPlanStructure, fetchSavedTrainRuns } from '@/api/jobs';
import { useFollowingQuery } from '@/hooks/useFollowingQuery';
import type { Project, StudioSavedTrainRuns } from '@/generated/studioContracts';
import type { ProjectEditController } from './projectEditController';
import type { VariantNames } from './memberLabels';
import { planWithKeptResults, type ShownPlan } from './shownPlan';

const planKey = (project: string, revision: string) => ['saved-train-runs', project, revision] as const;

/**
 * The plan of a project window, read as two replies: the structure, then the full reply with every result.
 *
 * What is drawn reads `shown`, with `project`, the project it was compiled from, and `names`, the labels that
 * revision's variants give its members. While a newer revision is planned all three stay as they were, and they switch
 * together when its structure or its full reply arrives, whichever is first. With only the structure, a run has the
 * results of the last full reply while its requests are the same, and otherwise none.
 * What a gesture does waits for the shown revision's structure: `whenCurrent` runs it once that is drawn. `read()`
 * gives the full reply of the latest saved revision once it has been read.
 */
export interface SavedPlan {
  readonly shown: ShownPlan | undefined;
  readonly project: Project;
  readonly names: VariantNames;
  /** Whether `shown` is the plan of the shown revision, with or without its results. */
  readonly current: boolean;
  /** Whether `shown` is the shown revision's full reply. */
  readonly complete: boolean;
  /** Whether the full reply of any revision is held, so commands that need results can apply. */
  readonly opened: boolean;
  /** Whether the shown revision's plan is still to be read, so a gesture waits: until it is current or has failed. */
  readonly waiting: boolean;
  /** Why the shown revision has no plan. */
  readonly error: Error | null;
  /** Why the shown revision's results could not be read, when its structure could. */
  readonly resultsError: Error | null;
  read(): Promise<StudioSavedTrainRuns>;
  /**
   * Runs `gesture` now if the shown plan is current, else after the render that draws the current plan, in the order
   * made. A gesture runs then against the state of that render, so it reads it through refs, not its closure.
   */
  whenCurrent(gesture: () => void): void;
  /** Runs `change` now unless gestures wait for the plan, else after them, so they act on what they were made on. */
  inTurn(change: () => void): void;
  refetch(): Promise<unknown>;
}

export function useSavedPlan(editor: ProjectEditController): SavedPlan {
  const { saved, planVersion } = useSyncExternalStore(editor.subscribe, editor.getSnapshot);
  const queries = useQueryClient();
  const query = useFollowingQuery({
    queryKey: planKey(saved.project_id, saved.revision),
    queryFn: ({ signal }) => fetchSavedTrainRuns(saved.project_id, saved.revision, signal),
    placeholderData: keepPreviousData,
    gcTime: 0,
  }, String(planVersion));
  const { project_id: projectId, revision, project, variant_names: names } = saved;
  const structure = useQuery({
    queryKey: ['saved-plan-structure', projectId, revision],
    queryFn: ({ signal }) => fetchPlanStructure(projectId, revision, signal),
    staleTime: Infinity,
    gcTime: 0,
  });
  const full = query.error ? undefined : query.data;
  const planned = structure.data;
  const complete = full?.revision === revision;
  const now = useMemo(() => complete ? full : planned && planWithKeptResults(planned, full), [complete, full, planned]);
  const drawn = useRef<{ shown: ShownPlan; project: Project; names: VariantNames }>(undefined);
  if (now) drawn.current = { shown: now, project, names };
  const error = now || structure.isPending ? null : query.error;
  const earlier = now || error ? undefined : drawn.current;
  const pair = useMemo(() => earlier ?? { project, names, shown: now }, [earlier, project, names, now]);
  const readCurrent = useCallback(() => {
    const { project_id: project, revision } = editor.getSnapshot().saved;
    return queries.fetchQuery({
      queryKey: planKey(project, revision),
      queryFn: ({ signal }) => fetchSavedTrainRuns(project, revision, signal),
      staleTime: Infinity,
    });
  }, [editor, queries]);
  const current = !!now;
  const held = useRef<(() => void)[]>([]);
  const isCurrent = useRef(current);
  isCurrent.current = current;
  const whenCurrent = useCallback((gesture: () => void) => {
    if (isCurrent.current && !held.current.length) gesture();
    else held.current.push(gesture);
  }, []);
  const inTurn = useCallback((change: () => void) => {
    if (held.current.length) held.current.push(change);
    else change();
  }, []);
  useEffect(() => {
    if (!current) return;
    const gestures = held.current;
    held.current = [];
    gestures.forEach((gesture) => gesture());
  });
  const { refetch: refetchFull } = query;
  const { refetch: refetchStructure, isError: unplanned } = structure;
  const refetch = useCallback(
    () => Promise.all([refetchFull(), unplanned && refetchStructure()]), [refetchFull, refetchStructure, unplanned],
  );
  return {
    ...pair, current, complete, opened: !!full, error, resultsError: now ? query.error : null, read: readCurrent, whenCurrent, inTurn, refetch,
    waiting: !current && !error,
  };
}
