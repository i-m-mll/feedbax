import type { HTMLAttributes } from 'react';
import { SeenStatusMark, StatusMark, UnreadStatus, type SeenRun } from '@/components/ui/StatusMark';
import type { StoreTransferProgress, StudioActivityJob } from '@/generated/studioContracts';
import {
  studioBytes,
  studioDuration,
  studioLastSeen,
  studioName,
  studioFormat,
  studioReason,
  studioRunPhase,
  studioRunStatus,
  type StudioResultState,
} from './studioVocabulary';
import { StudioName } from '@/help/StudioName';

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
  const reason = job.reason ?? (job.status === 'starting' ? studioRunPhase(job.phase) : null);
  return (
    <>
      {reason && <p className="text-xs text-shell-muted">{studioReason('observed', reason)}</p>}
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
export function StudioRunCompleted({ progress }: { progress: NonNullable<StudioActivityJob['progress']> }) {
  return <span className="text-xs tabular-nums text-shell-muted">{integer.format(progress.completed_updates)}</span>;
}

export function StudioRunProgress({
  progress,
  etaSeconds,
}: {
  progress: NonNullable<StudioActivityJob['progress']>;
  etaSeconds?: number | null;
}) {
  const { completed_updates: completed, total_updates: total } = progress;
  return (
    <div className="min-w-24 space-y-1">
      <progress
        aria-label={studioName('progress')}
        className="studio-running-progress block h-1.5 w-full accent-shell-status-running"
        value={total > 0 ? completed : undefined}
        max={total > 0 ? total : undefined}
      />
      <div className="flex flex-wrap gap-x-2 text-xs tabular-nums text-shell-muted">
        <span>{integer.format(completed)} / {integer.format(total)}</span>
        {etaSeconds != null && Number.isFinite(etaSeconds) && (
          <span aria-label={studioName('remaining')}>
            {studioDuration(Math.ceil(etaSeconds))}
          </span>
        )}
      </div>
    </div>
  );
}
