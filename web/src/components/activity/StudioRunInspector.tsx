import { useMemo } from 'react';
import {
  TrainingTrajectoryPayloadSchema,
  type StudioActivityJob,
  type StudioJobEvent,
} from '@/generated/studioContracts';
import {
  liveTrainingEffectorTrack,
  liveTrainingTargetTrack,
  normalizeTrainingTrajectoryPayload,
} from '@/features/scenario/liveTraining';
import { workspaceReplayPolyline } from '@/features/scenario/workspaceReplay';
import { useStudioJobActions, useStudioJobs, useStudioRunEvents, useTrainMetricHistories } from '@/hooks/useStudioJobs';
import { RegionSkeleton, StudioRegion, StudioRegionBoundary, studioRegionIssue, type StudioRegionState } from './StudioRegion';
import { StudioCollectionProgress, StudioRunProgress, StudioRunReason, StudioRunStatus } from './StudioRunStatus';
import { studioName, studioReason } from './studioVocabulary';
import { MetricPlots, attemptChain, studioRunHistory } from './StudioTrainMetrics';
import { PlotTrack, plotHeight, plotWidth, projectSeries } from './studioPlot';
import { ScrollFade } from '@/components/ui/ScrollFade';
import { StudioName } from '@/help/StudioName';

const emptyJobs: readonly StudioActivityJob[] = [];

function RunScene({ event, retry }: { event?: StudioJobEvent; retry: () => void }) {
  const parsed = useMemo(() => event ? TrainingTrajectoryPayloadSchema.safeParse(event.data.trajectory) : null, [event]);
  const tracks = useMemo(() => {
    if (!parsed?.success) return [];
    const frame = normalizeTrainingTrajectoryPayload(parsed.data);
    return projectSeries([
      workspaceReplayPolyline(liveTrainingEffectorTrack(frame)),
      workspaceReplayPolyline(liveTrainingTargetTrack(frame)),
    ], true);
  }, [parsed]);
  const [effector = [], goal = []] = tracks;
  return (
    <section aria-label={studioName('scene')} className="min-w-0 space-y-1">
      <h4 className="text-xs font-medium"><StudioName id="scene" /></h4>
      {parsed?.success === false ? (
        <StudioRegion
          state={{
            kind: 'failed',
            issue: { reason: studioReason('unavailable', studioName('scene')), detail: parsed.error.message },
            retry,
          }}
          skeleton={null}
          empty={null}
        >{null}</StudioRegion>
      ) : (
        <>
          <svg
            viewBox={`0 0 ${plotWidth} ${plotHeight}`}
            role="img"
            aria-label={studioName('scene')}
            className="h-28 w-full rounded border border-shell-divider bg-shell-surface"
          >
            <PlotTrack points={goal} dashed />
            <PlotTrack points={effector} />
          </svg>
          <div className="flex flex-wrap gap-2 text-xs">
            {effector.length > 0 && <span className="text-shell-foreground"><StudioName id="effector" /></span>}
            {goal.length > 0 && <span className="decoration-dashed underline"><StudioName id="goal" /></span>}
          </div>
        </>
      )}
    </section>
  );
}

function RunInspector({ job }: { job: StudioActivityJob }) {
  const jobs = useStudioJobs().data?.jobs ?? emptyJobs;
  const history = useStudioRunEvents(job.project_id, useMemo(() => attemptChain(job, jobs), [job, jobs]));
  const events = history.events;
  const actions = useStudioJobActions();
  const metricHistories = useTrainMetricHistories(job.project_id,
    job.kind === 'train' && job.status === 'succeeded' ? [job.job_id] : []);
  const data = useMemo(() => studioRunHistory(job, jobs, events, metricHistories.retained),
    [job, jobs, events, metricHistories.retained]);
  const retry = () => { void actions.refresh(); };
  const state: StudioRegionState = history.error
    ? { kind: 'failed', issue: studioRegionIssue('inspector', history.error), retry: history.retry }
    : metricHistories.error
    ? { kind: 'failed', issue: studioRegionIssue('metric', metricHistories.error), retry: metricHistories.retry }
    : history.isPending
      ? { kind: 'loading' }
      : events.length > 0
        ? { kind: 'result', missing: [] }
        : { kind: 'empty' };
  const fields = (
    <>
      <div className="grid gap-3 sm:grid-cols-2">
        <MetricPlots series={[{ stages: [{ label: job.label, offset: 0, completed: 0, metrics: data.metrics }] }]} />
        <RunScene event={data.trajectory} retry={retry} />
      </div>
      <section aria-label={studioName('log')} className="min-w-0 space-y-1">
        <h4 className="text-xs font-medium"><StudioName id="log" /></h4>
        <ScrollFade className="min-h-9 max-h-32 rounded border border-shell-divider bg-shell-surface p-2">
          <pre className="select-text whitespace-pre-wrap break-words text-xs text-shell-muted">{job.log_tail?.join('\n') ?? data.log}</pre>
        </ScrollFade>
      </section>
    </>
  );
  return (
    <section aria-label={studioName('inspector')} className="space-y-3 rounded-md border border-shell-divider bg-shell-subtle p-3">
      <header className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0">
          <h3 className="break-words font-medium">{job.label}</h3>
          <StudioRunReason job={job} />
        </div>
        <StudioRunStatus status={job.status} />
      </header>
      {job.status === 'running' && <StudioRunProgress progress={job.progress} runningSinceMs={job.running_since_ms} />}
      {job.status === 'collecting' && <StudioCollectionProgress progress={job.collection_progress} />}
      <StudioRegion
        state={state}
        skeleton={<RegionSkeleton className="h-36" />}
        empty={fields}
      >
        {fields}
      </StudioRegion>
    </section>
  );
}

export function StudioRunInspector({ job }: { job: StudioActivityJob }) {
  return (
    <StudioRegionBoundary name="inspector">
      <RunInspector job={job} />
    </StudioRegionBoundary>
  );
}
