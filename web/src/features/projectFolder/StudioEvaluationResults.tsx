import { Fragment, type ReactNode } from 'react';
import { UpdateRuleSchema, type StudioSavedEvaluationRow } from '@/generated/studioContracts';
import { Button } from '@/components/ui/Button';
import { Table, TableCell, TableHeaderCell, TableRowHeader } from '@/components/ui/Table';
import { studioCheckpointStatus, studioEvaluationPlacement, studioFormat, studioFormatParts, studioName, studioReason, studioReplayLabel } from '@/components/activity/studioVocabulary';
import { StudioName } from '@/help/StudioName';

const percent = new Intl.NumberFormat(undefined, { style: 'percent', maximumFractionDigits: 1 });

export function StudioEvaluationAttemptDetails({ evaluation, stepName, onShowStep }: {
  evaluation: StudioSavedEvaluationRow;
  /** The name of the step with key `step`. */
  stepName: (step: string) => string;
  /** Select the Train step the evaluation waits for. */
  onShowStep?: (step: string) => void;
}) {
  const attempt = evaluation.checkpoint_attempt;
  const placement = attempt?.placement.location ?? evaluation.result?.placement;
  const pending = attempt?.pending;
  const subject = evaluation.checkpoint_series?.subject;
  let detail: ReactNode = evaluation.reason;
  if (pending && subject) {
    const step = onShowStep
      ? <Button variant="bare" size="content" className="hover:underline" onClick={() => onShowStep(subject.step)}>{stepName(subject.step)}</Button>
      : stepName(subject.step);
    const { next_update: update, recovery_update: recovery } = pending;
    const parts = pending.state === 'resumable'
      ? recovery == null ? studioFormatParts('waitingForTrainResume', { step })
        : update == null ? studioFormatParts('waitingForCheckpointRecovery', { step, recovery })
          : studioFormatParts('waitingForCheckpointResume', { step, recovery, update })
      : update == null ? studioFormatParts('waitingForCheckpoints', { step })
        : studioFormatParts('waitingForCheckpoint', { step, update });
    detail = parts.map((part, index) => <Fragment key={index}>{part}</Fragment>);
  }
  let budgetNotice: string | undefined;
  if (attempt?.placement.reason === 'over_budget' && attempt.placement.predicted_update_fraction != null) {
    const fraction = percent.format(attempt.placement.predicted_update_fraction);
    const rule = UpdateRuleSchema.safeParse(evaluation.checkpoint_rule);
    const cadence = rule.success && rule.data.length === 1 ? rule.data[0] : undefined;
    budgetNotice = cadence && 'every' in cadence
      ? studioFormat('checkpointCadenceBudget', {
        cadence: studioFormat('checkpointCadence', { count: cadence.every }), fraction,
      })
      : studioFormat('checkpointBudget', { fraction });
  }
  return <>
    {placement && <dl className="flex gap-2">
      <dt className="font-medium"><StudioName id="timing" /></dt>
      <dd>{studioEvaluationPlacement(placement)}</dd>
    </dl>}
    {detail && <p className="text-shell-muted">{detail}</p>}
    {budgetNotice && <p className="text-shell-muted">{budgetNotice}</p>}
  </>;
}

export function StudioEvaluationResults({ evaluation, stepName, onReplay }: {
  evaluation: StudioSavedEvaluationRow;
  stepName: (step: string) => string;
  onReplay(update: number): void;
}) {
  const series = evaluation.checkpoint_series;
  if (!series) return null;
  const { checkpoint_attempt: attempt } = evaluation;
  const result = attempt && attempt.job_id !== evaluation.result?.job_id ? null : evaluation.result;
  const sources = new Set(result?.checkpoint_sources?.map(({ completed_updates }) => completed_updates));
  const gaps = new Map(result?.checkpoint_gaps?.map(({ update, reason }) => [update, reason]));
  const points = new Map(attempt?.points?.map(({ completed_updates, status }) => [completed_updates, status]));
  return <div className="space-y-2 text-sm">
    <StudioEvaluationAttemptDetails evaluation={evaluation} stepName={stepName} />
    <Table aria-label={studioName('checkpointResults')} held={1}
      columns={[{ least: '6rem', greatest: '16rem' }, { least: '8rem' }]}>
      <thead>
        <tr>
          <TableHeaderCell scope="col"><StudioName id="update" /></TableHeaderCell>
          <TableHeaderCell scope="col"><StudioName id="result" /></TableHeaderCell>
        </tr>
      </thead>
      <tbody>{series.requested.map((update) => <tr key={update}>
        <TableRowHeader className="font-normal tabular-nums">{update}</TableRowHeader>
        <TableCell>
          {sources.has(update) ? <Button variant="ghost" className="-ml-control-inline"
            aria-label={studioReplayLabel(update)}
            onClick={() => onReplay(update)}><StudioName id="replay" /></Button>
            : gaps.get(update) === 'checkpoint_unavailable' ? studioReason('unavailable', studioName('checkpoint'))
              : studioCheckpointStatus(points.get(update) ?? 'requested')}
        </TableCell>
      </tr>)}</tbody>
    </Table>
  </div>;
}
