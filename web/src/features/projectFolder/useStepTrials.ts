import { useSyncExternalStore } from 'react';
import type { ShownPlan } from './shownPlan';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { fetchStepTrials } from '@/api/jobs';
import { newestRead } from '@/api/queryClient';
import type { StudioStepTrials } from '@/generated/studioContracts';
import type { ProjectEditController } from './projectEditController';
import { stepRead } from './stepReads';

/** The step whose trials are read, as a run's key names it. */
export interface TrialsStep {
  readonly variant: string;
  readonly step: string;
}

/**
 * The trials of `of`'s runs, which the plan only counts. They are read again when the step has a new result, which
 * arrives without a new revision; until then the last ones read stay drawn.
 */
export function useStepTrials(editor: ProjectEditController, shown: ShownPlan | undefined, current: boolean,
  of: TrialsStep | undefined) {
  const { project_id: project, revision } = useSyncExternalStore(editor.subscribe, editor.getSnapshot).saved;
  const queries = useQueryClient();
  const results = shown?.window_map?.evaluations?.flatMap(({ key, result, previous }) =>
    key.step === of?.step && key.variant === of.variant ? [result?.job_id, previous?.job_id] : []);
  const step = ['step-trials', project, of?.variant, of?.step];
  return useQuery({
    queryKey: [...step, revision, results],
    ...stepRead(editor, revision, (signal) => fetchStepTrials(project, revision, of!.variant, of!.step, signal)),
    enabled: current && !!of,
    placeholderData: () => of && newestRead<StudioStepTrials>(queries, step),
  });
}

export type StepTrials = ReturnType<typeof useStepTrials>;
