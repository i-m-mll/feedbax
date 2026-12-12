import { useEffect, useState, type HTMLAttributes } from 'react';
import { SeenStatusMark, StatusMark, UnreadStatus, type SeenRun } from '@/components/ui/StatusMark';
import type { JobProgress, StoreTransferProgress, StudioActivityJob } from '@/generated/studioContracts';
import {
  studioBytes,
  studioDateTime,
  studioDuration,
  studioLastSeen,
  studioName,
  studioFormat,
  studioGuardReason,
  studioReason,
  studioRunPhase,
  studioRunStatus,
  type StudioResultState,
} from './studioVocabulary';
import { StudioName } from '@/help/StudioName';

const liveStatuses = new Set<StudioActivityJob['status']>([
  'queued',
  'awaiting_authorization',
  'starting',
  'running',
  'stopping',
  'collecting',
]);

/** Whether a run has yet to end. */
export function isLive(job: StudioActivityJob) {
  return liveStatuses.has(job.status);
}

const integer = new Intl.NumberFormat(undefined, { maximumFractionDigits: 0 });

/** The place of a status's word while it is unread; the zero-width space holds its line. */
export function UnreadStatusWord() {
  return <span className="inline-flex items-center">{'\u200b'}<UnreadStatus className="h-3 w-14" /></span>;
}

/** A run's status, or its place while the status is unread, whose mark draws what the run was last seen with. */
export function StudioRunStatus({ status, seen, ...props }: {
  status: StudioResultState | undefined;
  seen?: SeenRun;
} & HTMLAttributes<HTMLSpanElement>) {
  return (
    <span className="inline-flex items-center gap-1.5 whitespace-nowrap text-sm text-shell-muted" {...props}>
      {status ? <><StatusMark status={status} />{studioRunStatus(status)}</> : <>
        {seen ? <SeenStatusMark status={seen.status} label={studioLastSeen(seen)} /> : <UnreadStatus />}
        <UnreadStatusWord />
      </>}
    </span>
  );
}

export function StudioRunReason({ job }: { job: StudioActivityJob }) {
  const guard = job.outcome?.error?.guard;
  const reason = guard ? studioGuardReason(guard) : job.reason ?? (job.status === 'starting' ? studioRunPhase(job.phase) : null);
  return (
    <>
      {reason && <p className="text-xs text-shell-muted">{studioReason('observed', reason)}</p>}
      {job.result_removed_at_ms != null && <p className="text-xs text-shell-muted">{studioDateTime(job.result_removed_at_ms)}</p>}
      {job.can_resume && <p className="text-xs text-shell-muted">{studioReason('canResume', studioName('run'))}</p>}
    </>
  );
}

export function StudioCollectionProgress({ progress }: { progress?: StoreTransferProgress | null }) {
  return <div className="space-y-1">
    <progress aria-label={studioRunStatus('collecting')} value={progress?.verified_bytes} max={progress?.total_bytes} />
    {progress && <div className="text-xs text-shell-muted">
      <StudioName id="verifiedBytes" /> {studioFormat('ofCount', {
        count: studioBytes(progress.verified_bytes), total: studioBytes(progress.total_bytes),
      })}
    </div>}
  </div>;
}

/** A finished run's progress: the updates it completed. */
export function StudioRunCompleted({ progress }: { progress: JobProgress }) {
  return <span className="text-xs tabular-nums text-shell-muted">{integer.format(progress.completed)}</span>;
}

/** Seconds since `sinceMs`, counted each second while it is given. */
function useSecondsSince(sinceMs: number | null | undefined) {
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    if (sinceMs == null) return;
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [sinceMs]);
  return sinceMs == null ? null : Math.max(0, Math.floor((now - sinceMs) / 1000));
}

/**
 * A run's progress: a bar at the share of its work done, its count and the time left once estimated; or, with no
 * share known, an indeterminate bar and the time since it started running. A run no longer `live` shows no times.
 */
export function StudioRunProgress({ progress, runningSinceMs, live = true }: {
  progress?: JobProgress | null;
  runningSinceMs?: number | null;
  live?: boolean;
}) {
  const running = useSecondsSince(live && !progress ? runningSinceMs : null);
  const remaining = live ? progress?.remaining_seconds : null;
  return (
    <div className="min-w-24 space-y-1">
      <progress
        aria-label={studioName('progress')}
        className="studio-running-progress block h-1.5 w-full accent-shell-status-running"
        value={progress ? progress.fraction : undefined}
        max={progress ? 1 : undefined}
      />
      <div className="flex flex-wrap gap-x-2 text-xs tabular-nums text-shell-muted">
        {progress && progress.total > 0 && <span>{integer.format(progress.completed)} / {integer.format(progress.total)}</span>}
        {remaining != null && (
          <span aria-label={studioName('remaining')}>{studioDuration(Math.ceil(remaining))}</span>
        )}
        {running != null && <span aria-label={studioName('duration')}>{studioDuration(running)}</span>}
      </div>
    </div>
  );
}
