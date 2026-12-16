import { useSyncExternalStore } from 'react';
import type { ShownPlan } from './shownPlan';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { fetchStepTrials } from '@/api/jobs';
import { newestRead } from '@/api/queryClient';
import type { StudioStepTrials } from '@/generated/studioContracts';
import type { ProjectEditController } from './projectEditController';
import { stepRead } from './stepReads';

/** The step whose trials are read, and the run whose recorded trials are, as a run's key names them. */
export interface TrialsStep {
  readonly variant: string;
  readonly step: string;
  readonly row?: string;
}

/**
 * The trials `of`'s step states, which the plan only counts, and those its run recorded. They are read again when that
 * run has a new result, which arrives without a new revision; until then the last ones read stay drawn.
 */
export function useStepTrials(editor: ProjectEditController, shown: ShownPlan | undefined, current: boolean,
  of: TrialsStep | undefined) {
  const { project_id: project, revision } = useSyncExternalStore(editor.subscribe, editor.getSnapshot).saved;
  const queries = useQueryClient();
  const recorded = of?.row === undefined ? undefined : shown?.window_map?.evaluations?.find(({ key }) =>
    key.step === of.step && key.variant === of.variant && key.row === of.row);
  const result = (recorded?.result ?? recorded?.previous)?.job_id;
  const step = ['step-trials', project, of?.variant, of?.step, of?.row];
  return useQuery({
    queryKey: [...step, revision, result],
    ...stepRead(editor, revision, (signal) => fetchStepTrials(project, revision, of!, signal)),
    enabled: current && !!of,
    placeholderData: () => of && newestRead<StudioStepTrials>(queries, step),
  });
}

export type StepTrials = ReturnType<typeof useStepTrials>;
